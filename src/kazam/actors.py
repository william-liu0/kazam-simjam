"""Living things (kid_1, kid_2, dog_1): seeded crossings, each set off by the mower's own progress.

Each one waits at a spot well clear of the mower, so the stop policy never stalls on a
child who is only standing there. It sets off when the mower, on one particular stripe,
comes within a trigger distance of the point where its path crosses that stripe. The
distance is chosen so that it steps onto the stripe a few metres in front of the bumper,
however long the mower was held up earlier in the run (a debris pickup, another stop).
Afterwards it walks on to a rest spot far from everything the mower still has to do.

    kid_1  jogs across stripe 1 from the far side of the lawn to the sidewalk
    kid_2  jogs across stripe 2 from the sidewalk to the far side
    dog_1  trots onto stripe 3 from the sidewalk, sits there for a few seconds, trots back

A living thing never walks into the robot: a nominal position inside the body footprint
inflated by AVOID_M is projected out to that inflated boundary.
"""

import math
import random
from typing import Dict, List, Optional, Tuple

from . import geometry as G
from .scene import ACTORS, BODY_HALF_W, BODY_X, EDGE_Y, STRIPE_Y

AVOID_M = 0.9
KID_MPS = 1.4
DOG_MPS = 2.0
MOW_MPS = 1.2          # the mower's nominal speed, used only to size the trigger distances
KID_GAP_M = 2.6        # how far ahead of the bumper a child steps onto the stripe
DOG_GAP_M = 4.0        # how far ahead of the bumper the dog sits down
FAR_Y = 4.4            # waiting line beyond the far side of the lawn (3.3 m from the mower on stripe 0)
NEAR_Y = EDGE_Y - 3.0  # waiting line beyond the sidewalk
REST_NEAR_Y = EDGE_Y - 5.5


class ActorPlan:
    """One actor's path: `keys` are (seconds after it sets off, x, y); equal positions are a pause."""

    def __init__(self, name: str, kind: str, size, stripe: int, cross_x: float, trigger_gap: float,
                 keys: List[Tuple[float, float, float]]):
        self.name, self.kind, self.size = name, kind, list(size)
        self.stripe, self.cross_x, self.trigger_gap = stripe, cross_x, trigger_gap
        self.keys = keys
        self.wait = (keys[0][1], keys[0][2])
        self.start_t: Optional[float] = None      # mission time at which it set off

    def maybe_start(self, t: float, robot_pose, stripe: Optional[int]) -> None:
        """Set off when the mower is on our stripe and its bumper is within trigger_gap of the crossing."""
        if self.start_t is not None or stripe != self.stripe:
            return
        heading = 1.0 if self.stripe % 2 == 0 else -1.0
        gap = heading * (self.cross_x - robot_pose[0]) - BODY_X[1]
        if gap <= self.trigger_gap:
            self.start_t = t

    def nominal(self, t: float) -> Tuple[float, float, float, bool]:
        """(x, y, heading, moving) at mission time t, ignoring the robot."""
        k = self.keys
        if self.start_t is None:
            return k[0][1], k[0][2], self._heading(0), False
        u = t - self.start_t
        for i in range(1, len(k)):
            t0, x0, y0 = k[i - 1]
            t1, x1, y1 = k[i]
            if u <= t1:
                f = 0.0 if t1 <= t0 else (u - t0) / (t1 - t0)
                return x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, self._heading(i - 1), (x0, y0) != (x1, y1)
        return k[-1][1], k[-1][2], self._heading(len(k) - 2), False

    def _heading(self, i: int) -> float:
        k = self.keys
        for j in range(max(i, 0), len(k) - 1):
            dx, dy = k[j + 1][1] - k[j][1], k[j + 1][2] - k[j][2]
            if abs(dx) + abs(dy) > 1e-9:
                return math.atan2(dy, dx)
        return 0.0


def _timed(points, speed: float, pause_at: Optional[int] = None, pause_s: float = 0.0):
    keys = [(0.0, points[0][0], points[0][1])]
    t = 0.0
    for i in range(1, len(points)):
        (x0, y0), (x1, y1) = points[i - 1], points[i]
        t += math.hypot(x1 - x0, y1 - y0) / speed
        keys.append((t, x1, y1))
        if pause_at == i:
            t += pause_s
            keys.append((t, x1, y1))
    return keys


def _gap(lead_m: float, walk_m: float, speed: float) -> float:
    """Bumper-to-crossing distance at which to set off, to arrive `lead_m` ahead of the bumper."""
    return lead_m + MOW_MPS * walk_m / speed


def plan_actors(seed: int) -> List[ActorPlan]:
    """The three actors' paths for a seed (deterministic)."""
    rng = random.Random(seed * 7919 + 17)
    by_name = {a["name"]: a for a in ACTORS}
    plans = []

    # kid_1: far side -> across stripe 1 -> over the sidewalk. Crosses near the -x end, clear of the planter.
    kid = by_name["kid_1"]
    x = rng.uniform(1.6, 2.3)
    v = KID_MPS * rng.uniform(0.95, 1.05)
    pts = [(x, FAR_Y), (x, EDGE_Y - 1.5), (x - 1.5, REST_NEAR_Y)]
    plans.append(ActorPlan("kid_1", kid["kind"], kid["size"], 1, x, _gap(KID_GAP_M, FAR_Y - STRIPE_Y[1], v),
                           _timed(pts, v)))

    # kid_2: sidewalk -> across stripe 2 -> far side. Crosses near the +x end, past where the stone lies.
    kid = by_name["kid_2"]
    x = rng.uniform(10.2, 11.0)
    v = KID_MPS * rng.uniform(0.95, 1.05)
    wait_y = STRIPE_Y[2] - (BODY_HALF_W + 3.12)
    pts = [(x, wait_y), (x, FAR_Y), (x + 0.5, 6.0)]
    plans.append(ActorPlan("kid_2", kid["kind"], kid["size"], 2, x, _gap(KID_GAP_M, STRIPE_Y[2] - wait_y, v),
                           _timed(pts, v)))

    # dog_1: trots onto stripe 3, sits there for 3 to 5 s, trots back the way it came and beyond.
    dog = by_name["dog_1"]
    x = rng.uniform(3.8, 4.8)
    start, sit = (x + 1.0, NEAR_Y), (x, STRIPE_Y[3])
    pts = [start, sit, (x + 2.5, REST_NEAR_Y)]
    walk = math.hypot(sit[0] - start[0], sit[1] - start[1])
    plans.append(ActorPlan("dog_1", dog["kind"], dog["size"], 3, x, _gap(DOG_GAP_M, walk, DOG_MPS),
                           _timed(pts, DOG_MPS, pause_at=1, pause_s=rng.uniform(3.0, 5.0))))
    return plans


def positions(plans: List[ActorPlan], t: float, robot_pose,
              stripe: Optional[int] = None) -> Dict[str, Tuple[float, float, float, bool]]:
    """True positions at time t, walked around the robot: name -> (x, y, heading, moving).

    `stripe` is the stripe the mower is mowing right now (None between stripes); it sets actors off.
    """
    xr = (BODY_X[0] - AVOID_M, BODY_X[1] + AVOID_M)
    hw = BODY_HALF_W + AVOID_M
    out = {}
    for p in plans:
        p.maybe_start(t, robot_pose, stripe)
        x, y, h, moving = p.nominal(t)
        x, y = G.push_out(robot_pose, xr, hw, x, y)
        out[p.name] = (x, y, h, moving)
    return out
