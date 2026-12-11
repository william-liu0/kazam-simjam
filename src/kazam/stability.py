"""Can the roof arm tip the mower? A static check, because the simulator cannot show it.

In Isaac the body rides on three virtual joints (x, y, yaw), so it cannot roll over
whatever the arm does. This module answers the question on paper instead, and looks
for the worst case: the arm stretched out in any direction, level or raised, holding
its rated payload, on a slope falling in any direction, while braking or pulling away.

Method (the same one crane load charts use):
  * every mass presses on the ground along tilted gravity; a slope of angle s moves
    each mass's ground point downhill by height * tan(s), and braking at b g moves it
    forward by height * b (pulling away moves it back);
  * the machine stays on its wheels while the combined ground point (the zero-moment
    point) is inside the support polygon of the four tyre contacts;
  * margin = distance from that point to the nearest polygon edge (negative: tipped);
  * safety factor about an edge = restoring moment / overturning moment, taking each
    mass by which side of the edge its ground point falls on.

Not modelled: tyre and suspension give, soft ground, bumps, sliding, dynamic swing of
the arm. The safety factor of 2 that the test asks for is the allowance for those.

Metres, kilograms, base_link axes (x forward, y left, z up, origin on the ground under
the rear axle).
"""

import math
from typing import Dict, List, Sequence, Tuple

from .scene import ARM_MOUNT

# The car-sized body, from scripts/gen_mower.py's mass budget.
VEHICLE = {
    "mass_kg": 1210.0,
    "com": (0.743, 0.0, 0.504),
    # tyre contact points: rear left, front-left caster, front-right caster, rear right (counter-clockwise from above)
    "contacts": [(0.0, 0.8), (0.0, -0.8), (2.24, -0.635), (2.24, 0.635)],
}
# UR20: 64 kg, 1.75 m reach, 20 kg rated payload. Held level, its own mass sits about 45 % of the way out.
ARM = {"mass_kg": 64.0, "reach_m": 1.75, "payload_kg": 20.0, "com_fraction": 0.45, "shoulder_up_m": 0.24}


def _edges(contacts: Sequence[Tuple[float, float]]):
    n = len(contacts)
    return [(contacts[i], contacts[(i + 1) % n]) for i in range(n)]


def _signed_dist(p, a, b) -> float:
    """Distance from p to the line a->b, positive on the left of a->b."""
    ax, ay = a
    bx, by = b
    L = math.hypot(bx - ax, by - ay)
    return ((bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax)) / L


def _inside_sign(contacts) -> float:
    cx = sum(c[0] for c in contacts) / len(contacts)
    cy = sum(c[1] for c in contacts) / len(contacts)
    a, b = contacts[0], contacts[1]
    return 1.0 if _signed_dist((cx, cy), a, b) >= 0 else -1.0


def masses(azimuth_deg: float, vehicle_mass_kg: float, arm_mass_kg: float, payload_kg: float,
           reach_m: float = ARM["reach_m"], pitch_deg: float = 0.0) -> List[Tuple[float, float, float, float]]:
    """(mass, x, y, z) of the body, the arm and its payload with the arm straight, pointing toward
    `azimuth_deg` and raised `pitch_deg` above level. On a slope a raised arm can be worse than a level one,
    because height moves a mass's ground point downhill."""
    c, s = math.cos(math.radians(azimuth_deg)), math.sin(math.radians(azimuth_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    mx, my, mz = ARM_MOUNT
    z = mz + ARM["shoulder_up_m"]
    ra = ARM["com_fraction"] * reach_m
    return [
        (vehicle_mass_kg, *VEHICLE["com"]),
        (arm_mass_kg, mx + ra * cp * c, my + ra * cp * s, z + ra * sp),
        (payload_kg, mx + reach_m * cp * c, my + reach_m * cp * s, z + reach_m * sp),
    ]


def analyze(azimuth_deg: float, slope_deg: float = 0.0, downhill_deg: float = None, brake_g: float = 0.0,
            vehicle_mass_kg: float = VEHICLE["mass_kg"], arm_mass_kg: float = ARM["mass_kg"],
            payload_kg: float = ARM["payload_kg"], pitch_deg: float = 0.0) -> Dict[str, float]:
    """Margin and tipping safety factor for one arm direction and pitch, one slope and one level of braking
    (positive brake_g) or pulling away (negative)."""
    if downhill_deg is None:
        downhill_deg = azimuth_deg                     # the slope falls away under the arm
    t = math.tan(math.radians(slope_deg))
    dx, dy = math.cos(math.radians(downhill_deg)) * t, math.sin(math.radians(downhill_deg)) * t
    contacts = VEHICLE["contacts"]
    sign = _inside_sign(contacts)
    pts = []                                           # each mass's ground point
    for m, x, y, z in masses(azimuth_deg, vehicle_mass_kg, arm_mass_kg, payload_kg, pitch_deg=pitch_deg):
        pts.append((m, x + z * (dx + brake_g), y + z * dy))
    total = sum(m for m, _, _ in pts)
    zmp = (sum(m * x for m, x, _ in pts) / total, sum(m * y for m, _, y in pts) / total)
    margin, factor = math.inf, math.inf
    for a, b in _edges(contacts):
        d = sign * _signed_dist(zmp, a, b)
        margin = min(margin, d)
        restoring = sum(m * max(sign * _signed_dist((x, y), a, b), 0.0) for m, x, y in pts)
        overturning = sum(m * max(-sign * _signed_dist((x, y), a, b), 0.0) for m, x, y in pts)
        if overturning > 1e-9:
            factor = min(factor, restoring / overturning)
    return {"margin_m": margin, "safety_factor": factor, "zmp_x": zmp[0], "zmp_y": zmp[1]}


def worst_case(slope_deg: float = 15.0, brake_g: float = 0.5, **kw) -> Dict[str, float]:
    """The lowest safety factor over: the arm's direction (every 10 degrees) and pitch (level to 60 degrees up),
    the downhill direction (toward the arm, or 30 degrees to either side of it, or straight ahead, astern or to
    either side), and braking versus pulling away at `brake_g`."""
    worst = None
    brakes = (0.0,) if brake_g == 0 else (brake_g, -brake_g)
    for az in range(0, 360, 10):
        downhills = {float(az), (az + 30.0) % 360, (az - 30.0) % 360, 0.0, 90.0, 180.0, 270.0} if slope_deg else {float(az)}
        for pitch in (0.0, 20.0, 40.0, 60.0):
            for downhill in downhills:
                for b in brakes:
                    r = analyze(float(az), slope_deg, downhill, b, pitch_deg=pitch, **kw)
                    if worst is None or r["safety_factor"] < worst["safety_factor"]:
                        worst = {**r, "arm_azimuth_deg": float(az), "arm_pitch_deg": pitch, "downhill_deg": downhill,
                                 "accel_g": -b}
    return worst


def tip_slope_deg(**kw) -> float:
    """The slope at which the worst-case safety factor falls to 1 with no braking (the machine starts to tip)."""
    lo, hi = 0.0, 60.0
    if worst_case(hi, 0.0, **kw)["safety_factor"] > 1.0:
        return hi
    for _ in range(8):
        mid = (lo + hi) / 2
        if worst_case(mid, 0.0, **kw)["safety_factor"] > 1.0:
            lo = mid
        else:
            hi = mid
    return round((lo + hi) / 2, 1)


def report(vehicle_mass_kg: float = VEHICLE["mass_kg"], arm_mass_kg: float = ARM["mass_kg"],
           payload_kg: float = ARM["payload_kg"], slope_deg: float = 15.0, brake_g: float = 0.5,
           min_factor: float = 2.0) -> Dict[str, object]:
    """What the test reports and grades: flat and worst-case margins, and whether the factor is enough."""
    kw = {"vehicle_mass_kg": float(vehicle_mass_kg), "arm_mass_kg": float(arm_mass_kg), "payload_kg": float(payload_kg)}
    flat = worst_case(0.0, 0.0, **kw)
    worst = worst_case(float(slope_deg), float(brake_g), **kw)

    def r(v):
        return None if v == math.inf else round(v, 2)

    return {
        "vehicle_mass_kg": kw["vehicle_mass_kg"], "arm_mass_kg": kw["arm_mass_kg"], "payload_kg": kw["payload_kg"],
        "arm_share_of_mass": round((kw["arm_mass_kg"] + kw["payload_kg"]) / kw["vehicle_mass_kg"], 3),
        "flat_safety_factor": r(flat["safety_factor"]), "flat_margin_m": r(flat["margin_m"]),
        "case": f"{slope_deg:g} deg slope in the worst direction, braking or pulling away at {brake_g:g} g, "
                "arm stretched out in the worst direction with its rated payload",
        "worst_safety_factor": r(worst["safety_factor"]), "worst_margin_m": r(worst["margin_m"]),
        "worst_arm_azimuth_deg": worst["arm_azimuth_deg"], "worst_arm_pitch_deg": worst["arm_pitch_deg"],
        "worst_downhill_deg": worst["downhill_deg"], "worst_accel_g": worst["accel_g"],
        "tips_at_slope_deg": tip_slope_deg(**kw),
        "min_safety_factor": float(min_factor),
        "ok": worst["safety_factor"] >= float(min_factor) and worst["margin_m"] > 0,
    }
