"""Living things (kid_1, kid_2, dog_1): seeded, deterministic paths across the lawn.

Each actor waits at its park spot until its start time, then walks a polyline:
children walk ~1.2 m/s across the stripes roughly along y, the dog trots ~2 m/s
diagonally and pauses 3 to 5 s once in the middle of the lawn. Every path ends at a
rest spot beyond the sidewalk (y = REST_Y), at least 3 m from anywhere the mower's
body goes, so a robot that follows the stop policy is never stalled. (The dog's park
spot, (16.0, 2.8), is only 1.75 m from the mower's body at the end of stripe 0, so a
dog resting there would stall a correct robot forever.) `reset` parks them again.

A living thing never walks into the robot: a nominal position inside the body
footprint inflated by AVOID_M is projected out to that inflated boundary.
"""

import math
import random
from typing import Dict, List, Optional, Tuple

from . import geometry as G
from .scene import ACTORS, BODY_HALF_W, BODY_X

AVOID_M = 0.9
REST_Y = -10.0
KID_MPS = 1.2
DOG_MPS = 2.0
# Rough robot timeline (no stops) used to time the crossings: when the mower is on stripe k.
_NOMINAL_STRIPE_T = [0.0, 26.0, 50.0]


class ActorPlan:
    def __init__(self, name: str, kind: str, size, park, keys: List[Tuple[float, float, float]]):
        self.name, self.kind, self.size, self.park = name, kind, list(size), (float(park[0]), float(park[1]))
        self.keys = keys  # (t, x, y), t increasing; equal positions = pause

    def nominal(self, t: float) -> Tuple[float, float, float, bool]:
        """(x, y, heading, moving) at mission time t, ignoring the robot."""
        k = self.keys
        if t <= k[0][0]:
            return self.park[0], self.park[1], self._heading(0), False
        for i in range(1, len(k)):
            t0, x0, y0 = k[i - 1]
            t1, x1, y1 = k[i]
            if t <= t1:
                f = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
                moving = (x0, y0) != (x1, y1)
                return x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, self._heading(i - 1), moving
        return k[-1][1], k[-1][2], self._heading(len(k) - 2), False

    def _heading(self, i: int) -> float:
        k = self.keys
        for j in range(max(i, 0), len(k) - 1):
            dx, dy = k[j + 1][1] - k[j][1], k[j + 1][2] - k[j][2]
            if abs(dx) + abs(dy) > 1e-9:
                return math.atan2(dy, dx)
        return 0.0

    @property
    def end_t(self) -> float:
        return self.keys[-1][0]


def _timed(start_t: float, points, speed: float, pause_at: Optional[int] = None, pause_s: float = 0.0):
    keys = [(start_t, points[0][0], points[0][1])]
    t = start_t
    for i in range(1, len(points)):
        (x0, y0), (x1, y1) = points[i - 1], points[i]
        t += math.hypot(x1 - x0, y1 - y0) / speed
        keys.append((t, x1, y1))
        if pause_at == i:
            t += pause_s
            keys.append((t, x1, y1))
    return keys


def plan_actors(seed: int) -> List[ActorPlan]:
    """The three actors' timed paths for a seed (deterministic)."""
    rng = random.Random(seed * 7919 + 17)
    by_name = {a["name"]: a for a in ACTORS}
    plans = []

    # dog_1 crosses diagonally ahead of the mower on stripe 0, pauses mid-lawn, leaves over the sidewalk.
    dog = by_name["dog_1"]
    p = (rng.uniform(6.5, 8.5), rng.uniform(-3.2, -2.4))
    exit_x = p[0] - rng.uniform(1.5, 2.5)
    pause = rng.uniform(3.0, 5.0)
    pts = [tuple(dog["park"]), p, (exit_x, REST_Y)]
    plans.append(ActorPlan("dog_1", dog["kind"], dog["size"], dog["park"],
                           _timed(rng.uniform(0.0, 1.5), pts, DOG_MPS, pause_at=1, pause_s=pause)))

    # kid_1 crosses during stripe 1 (mower heading -x), kid_2 during stripe 2 (heading +x).
    for name, stripe, xr in (("kid_1", 1, (6.0, 8.0)), ("kid_2", 2, (8.0, 10.5))):
        kid = by_name[name]
        xc = rng.uniform(*xr)
        top = (xc, 2.4)
        bottom = (xc + rng.uniform(-1.0, 1.0), REST_Y)
        park = tuple(kid["park"])
        approach = math.hypot(top[0] - park[0], top[1] - park[1]) / KID_MPS
        # Reach the top of the crossing a little before the mower gets there.
        t_stripe = _NOMINAL_STRIPE_T[stripe]
        along = (13.2 - xc) if stripe % 2 else xc
        t_top = t_stripe + max(0.0, along - 6.0) / 1.2 + rng.uniform(-1.0, 1.0)
        start = max(0.5, t_top - approach)
        plans.append(ActorPlan(name, kid["kind"], kid["size"], kid["park"],
                               _timed(start, [park, top, bottom], KID_MPS)))
    return plans


def positions(plans: List[ActorPlan], t: float, robot_pose) -> Dict[str, Tuple[float, float, float, bool]]:
    """True positions at time t, walked around the robot: name -> (x, y, heading, moving)."""
    xr = (BODY_X[0] - AVOID_M, BODY_X[1] + AVOID_M)
    hw = BODY_HALF_W + AVOID_M
    out = {}
    for p in plans:
        x, y, h, moving = p.nominal(t)
        x, y = G.push_out(robot_pose, xr, hw, x, y)
        out[p.name] = (x, y, h, moving)
    return out
