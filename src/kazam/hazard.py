"""The ball hazard and the emergency-stop / sidestep geometry. Pure Python, standard library only.

Metres, world frame, Z up; poses are kazam.geometry poses (x, y, yaw_rad). "Base axes" = the mower's base_link
(rear-axle midpoint on the ground, x forward, y left).

The story: while the mower mows stripe 1 (heading -x), a soccer ball rolls out from the far hedge and comes to
rest on the stripe's centreline a few metres in front of the bumper. The mower sees it in its forward corridor
(in_corridor), makes a hard stop (stop_distance, time_to_collision), then brings the arm's tool point over the
ball with one spin and one straight drive (sidestep_plan), picks it up, sets it down where no remaining swath
will run over it (cleared), drives back (back_to) and resumes the stripe.

    BallHazard(seed)                    the ball's seeded event: rest_xy, start_xy, park, maybe_kick, position
    in_corridor(pose, x, y, r, range)   (inside, gap_m) for a disc ahead of the bumper
    stop_distance(speed, decel)         braking distance
    time_to_collision(gap, speed)
    sidestep_plan(pose, target_xy)      spin + drive that puts the tool point over the target
    place_point(pose)                   the world point under the tool for a pose
    cleared(obj_xy, r, swaths)          True when a disc is clear of every remaining swath band

Shared numbers come from kazam.estate when it is importable (ball_event / OBJECT); otherwise the local ones below.
"""

from __future__ import annotations

import math
import random
from typing import Dict, Iterable, Optional, Sequence, Tuple

from . import geometry as G
from . import scene

try:                                    # the single source of truth for the estate scene, when present
    from . import estate as _estate     # type: ignore
except Exception:                       # noqa: BLE001 (half-written or missing: use the local numbers)
    _estate = None

XY = Tuple[float, float]

# ---------------------------------------------------------------- the ball event
BALL_NAME = "ball_1"
BALL_RADIUS = 0.11                      # a size-5 soccer ball
BALL_STRIPE = 1                         # the stripe it rolls onto (driven -x)
# Where it comes to rest along stripe 1. The mower starts stripe 1 standing still with its bumper at
# x = STRIPE_X[1] - BODY_X[1] = 10.72; for the ball to settle about 3 m ahead of a bumper that is accelerating to
# 1.2 m/s, the rest point has to be at x <= ~7.5 (at 9.5 it would settle under the bumper).
REST_X = (5.0, 6.2)                     # far enough along the stripe that the mower is up to speed when it rolls in
START_Y = 2.9                           # just in front of the far hedge / planter (its face is at y = 3.0)
START_DX = (-1.2, -0.2)                 # start x relative to rest x: it rolls diagonally toward +x, never past rest
BALL_PARK = (-3.1, 1.9)                 # off the lawn, beside the other parked props
ROLL_S = 2.2                            # roll duration
EASE_P = 1.6                            # ease-out exponent: f(u) = 1 - (1 - u)^p, initial speed p * L / roll_s
LEAD_M = 3.0                            # the ball settles this far ahead of the bumper (at a steady speed)
MIN_TRIGGER_MPS = 0.3                   # a crawling or stopped mower still sets it off, just from closer


def _xy(v, default: XY) -> XY:
    try:
        return float(v[0]), float(v[1])
    except Exception:                   # noqa: BLE001
        return default


def _estate_ball() -> dict:
    """Ball numbers from kazam.estate.OBJECT, if it describes ball_1 (name -> dict or list of dicts)."""
    obj = getattr(_estate, "OBJECT", None) if _estate is not None else None
    try:
        if isinstance(obj, dict):
            d = obj.get(BALL_NAME) or (obj if obj.get("name") == BALL_NAME else None)
        else:
            d = next((o for o in obj if isinstance(o, dict) and o.get("name") == BALL_NAME), None)
        return dict(d) if isinstance(d, dict) else {}
    except Exception:                   # noqa: BLE001
        return {}


def ball_event(seed: int) -> dict:
    """The ball's seeded event: {"rest_xy", "start_xy", "park", "radius", "roll_s", "stripe"} (deterministic).

    kazam.estate.ball_event is used instead when it exists and returns at least rest and start points."""
    if _estate is not None and callable(getattr(_estate, "ball_event", None)):
        try:
            e = _estate.ball_event(seed)
            rest = e.get("rest_xy", e.get("rest"))
            start = e.get("start_xy", e.get("start"))
            if rest is not None and start is not None:
                return {"rest_xy": _xy(rest, (0.0, 0.0)), "start_xy": _xy(start, (0.0, 0.0)),
                        "park": _xy(e.get("park", BALL_PARK), BALL_PARK),
                        "radius": float(e.get("radius", BALL_RADIUS)), "roll_s": float(e.get("roll_s", ROLL_S)),
                        "stripe": int(e.get("stripe", BALL_STRIPE))}
        except Exception:               # noqa: BLE001 (half-written estate: fall back)
            pass
    o = _estate_ball()
    rng = random.Random(seed * 104729 + 31)
    rx = rng.uniform(*REST_X)
    sx = rx + rng.uniform(*START_DX)
    stripe = BALL_STRIPE
    return {"rest_xy": (rx, float(scene.STRIPE_Y[stripe])), "start_xy": (sx, START_Y),
            "park": _xy(o.get("park", BALL_PARK), BALL_PARK),
            "radius": float(o.get("radius", BALL_RADIUS)), "roll_s": ROLL_S, "stripe": stripe}


def _roll_quat(axis: XY, angle: float):
    """[w, x, y, z] for a turn of `angle` about the horizontal unit axis (ax, ay, 0)."""
    s = math.sin(angle / 2)
    return [math.cos(angle / 2), axis[0] * s, axis[1] * s, 0.0]


def ball_position(event: dict, since_kick: Optional[float]) -> Tuple[float, float, list, bool]:
    """(x, y, quat_wxyz, moving) `since_kick` seconds after the kick (None: not kicked, at the park).

    An ease-out roll from start to rest over roll_s, turning about the horizontal axis perpendicular to the
    travel direction by distance / radius (rolling without slipping); exactly at rest afterwards."""
    if since_kick is None:
        px, py = event["park"]
        return px, py, [1.0, 0.0, 0.0, 0.0], False
    (sx, sy), (rx, ry) = event["start_xy"], event["rest_xy"]
    dx, dy = rx - sx, ry - sy
    L = math.hypot(dx, dy)
    axis = (-dy / L, dx / L) if L > 1e-9 else (1.0, 0.0)       # z cross direction
    T = max(float(event["roll_s"]), 1e-6)
    if since_kick >= T - 1e-9:
        return rx, ry, _roll_quat(axis, L / event["radius"]), False
    u = max(since_kick / T, 0.0)
    f = 1.0 - (1.0 - u) ** EASE_P
    return sx + dx * f, sy + dy * f, _roll_quat(axis, f * L / event["radius"]), True


class BallHazard:
    """The soccer ball that rolls onto stripe 1 in front of the mower, once per run."""

    name = BALL_NAME
    stripe = BALL_STRIPE

    def __init__(self, seed: int, enabled: bool = True):
        self.seed, self.enabled = seed, bool(enabled)
        e = ball_event(seed)
        self.event = e
        self.radius = float(e["radius"])
        self.z = self.radius                    # centre height when it lies on the ground
        self.rest_xy: XY = tuple(e["rest_xy"])
        self.start_xy: XY = tuple(e["start_xy"])
        self.park: XY = tuple(e["park"])
        self.roll_s = float(e["roll_s"])
        self.stripe = int(e["stripe"])
        self.kicked_at: Optional[float] = None
        sx, sy = self.start_xy
        rx, ry = self.rest_xy
        self.roll_m = math.hypot(rx - sx, ry - sy)
        self.v0 = EASE_P * self.roll_m / self.roll_s   # initial speed of the roll

    def trigger_gap(self, speed: float) -> float:
        """Bumper-to-rest-point distance (along the stripe) at which it is kicked: at the current speed the
        bumper is LEAD_M short of the rest point when the ball gets there."""
        return LEAD_M + max(speed, MIN_TRIGGER_MPS) * self.roll_s

    def bumper_gap(self, pose) -> float:
        """How far the rest point lies ahead of the front bumper, measured along the stripe's direction."""
        heading = 1.0 if self.stripe % 2 == 0 else -1.0
        return heading * (self.rest_xy[0] - pose[0]) - scene.BODY_X[1]

    def maybe_kick(self, t: float, pose, stripe: Optional[int], speed: float) -> bool:
        """Kick it (once) when the mower is mowing our stripe and its bumper is within trigger_gap of the rest
        point. True only on the call that kicks."""
        if not self.enabled or self.kicked_at is not None or stripe != self.stripe:
            return False
        gap = self.bumper_gap(pose)
        if 0.0 <= gap <= self.trigger_gap(speed):
            self.kicked_at = float(t)
            return True
        return False

    def position(self, t: float) -> Tuple[float, float, list, bool]:
        """(x, y, quat_wxyz, moving) at mission time t: parked before the kick, rolling, then at rest."""
        since = None if self.kicked_at is None else t - self.kicked_at
        return ball_position(self.event, since)

    def done(self, t: float) -> bool:
        """True once the ball has come to rest after the kick."""
        return self.kicked_at is not None and t - self.kicked_at >= self.roll_s - 1e-9


# ---------------------------------------------------------------- the forward corridor and braking
def in_corridor(pose, x: float, y: float, r: float, range_m: float, half_w: float = scene.BODY_HALF_W,
                margin: float = 0.15) -> Tuple[bool, float]:
    """(inside, gap_m) for a disc of radius r at world (x, y) and the mower's forward corridor.

    inside: |lateral| < half_w + r + margin and the disc's nearest point is at most range_m ahead of the front
    bumper. A disc already touching the bumper line (nearest point behind it, far point ahead of it) also counts
    as inside, so a mower that braked a little late never thinks the way is clear. gap_m: bumper to the disc's
    nearest point along the heading (negative when it is already under the body)."""
    lx, ly = G.to_local(pose, x, y)
    bumper = scene.BODY_X[1]
    gap = lx - r - bumper
    lateral_ok = abs(ly) < half_w + r + margin
    inside = lateral_ok and gap <= range_m and lx + r >= bumper
    return inside, gap


def stop_distance(speed: float, decel: float) -> float:
    """Braking distance from `speed` at a constant deceleration `decel` (m/s^2)."""
    if decel <= 0:
        return math.inf if abs(speed) > 1e-9 else 0.0
    return speed * speed / (2.0 * decel)


def time_to_collision(gap: float, speed: float) -> float:
    """Seconds until the bumper covers `gap` at `speed` (0 when already touching, inf when not closing)."""
    if gap <= 0:
        return 0.0
    if speed <= 1e-9:
        return math.inf
    return gap / speed


# ---------------------------------------------------------------- the sidestep pick
TOOL_LOCAL = (0.64, -1.30)              # where the tool reaches the ground, base axes (right of the body)
CLEAR_M = 0.05                          # body-to-disc clearance the drive must keep
_SAMPLE_M = 0.02


def place_point(pose, tool_local: XY = TOOL_LOCAL) -> XY:
    """World (x, y) of the tool point for a base pose."""
    return G.to_world(pose, tool_local[0], tool_local[1])


def _min_clearance(poses: Iterable, tx: float, ty: float, r: float) -> float:
    return min(G.rect_dist(p, scene.BODY_X, scene.BODY_HALF_W, tx, ty) - r for p in poses)


def sidestep_plan(pose, target_xy: XY, tool_local: XY = TOOL_LOCAL, r: float = BALL_RADIUS) -> dict:
    """One spin in place and one straight forward drive that bring the tool point over the target.

    With D the distance from the base origin to the target and b its bearing in base axes, spin by
    alpha = b - asin(tool_y / D) (for a tool on the right, b + asin(|tool_y| / D)), so the target lies at lateral
    tool_y, then drive forward sqrt(D^2 - tool_y^2) - tool_x.

    Returns {"feasible": True, "spin_yaw", "spin_by", "drive_to", "drive_m", "back_to", "resume_yaw",
    "tool_world", "swept_clear", "spin_clear", "min_clear_m"} or {"feasible": False, "reason", ...}.
    swept_clear: the body rectangle stays >= CLEAR_M from the target disc (radius r) during the drive.
    spin_clear: the same during the spin (False when the object is close to a front corner)."""
    x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    tx, ty = float(target_xy[0]), float(target_xy[1])
    tool_x, tool_y = float(tool_local[0]), float(tool_local[1])
    lx, ly = G.to_local((x, y, yaw), tx, ty)
    D = math.hypot(lx, ly)
    b = math.atan2(ly, lx)
    base = {"back_to": (x, y), "resume_yaw": yaw, "distance_m": D, "bearing": b}
    if D < abs(tool_y) + 0.05:
        return dict(base, feasible=False, reason=f"target {D:.2f} m from the base: inside the tool's reach circle")
    ahead = math.sqrt(D * D - tool_y * tool_y)
    drive_m = ahead - tool_x
    if drive_m < 0:
        return dict(base, feasible=False, reason=f"target too close: the drive would be {drive_m:.2f} m (backward)")
    alpha = b - math.asin(tool_y / D)
    spin_by = G.wrap(alpha)
    spin_yaw = G.wrap(yaw + alpha)
    c, s = math.cos(spin_yaw), math.sin(spin_yaw)
    drive_to = (x + drive_m * c, y + drive_m * s)
    tool_world = G.to_world((drive_to[0], drive_to[1], spin_yaw), tool_x, tool_y)

    n = max(1, int(math.ceil(drive_m / _SAMPLE_M)))
    drive_clear = _min_clearance(((x + drive_m * c * i / n, y + drive_m * s * i / n, spin_yaw)
                                  for i in range(n + 1)), tx, ty, r)
    # the spin sweeps the front corners (2.70 m from the base) through about |spin_by| * 2.7 m of arc
    m = max(1, int(math.ceil(abs(spin_by) * 2.8 / _SAMPLE_M)))
    spin_clear = _min_clearance(((x, y, yaw + spin_by * i / m) for i in range(m + 1)), tx, ty, r)
    return dict(base, feasible=True, spin_yaw=spin_yaw, spin_by=spin_by, drive_to=drive_to, drive_m=drive_m,
                tool_world=tool_world, swept_clear=drive_clear >= CLEAR_M, spin_clear=spin_clear >= CLEAR_M,
                min_clear_m=min(drive_clear, spin_clear))


# ---------------------------------------------------------------- setting it aside
def cleared(obj_xy: XY, r: float, remaining_swaths: Sequence[Sequence[float]], margin: float = 0.10,
            x_range: Sequence[float] = scene.MOW_X) -> bool:
    """True when a disc of radius r at obj_xy misses every remaining swath band (y_lo, y_hi), each spanning
    the lawn's x range, by at least `margin`."""
    ox, oy = float(obj_xy[0]), float(obj_xy[1])
    pad = r + margin
    if not (min(x_range) - pad < ox < max(x_range) + pad):
        return True
    for band in remaining_swaths:
        lo, hi = min(band[0], band[1]), max(band[0], band[1])
        if lo - pad < oy < hi + pad:
            return False
    return True
