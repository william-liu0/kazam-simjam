"""The arm must not swing a held object through the mower's body, and must let go when a move fails.

Found on the live machine at 12:24 on 2026-12-11 (module 0.0.8, which failed two default runs with
"edge trim 0.0% is below 90%"):

- `_pickup` swung straight from HOVER (tool beside the body, 0.45 m above the ground) to the DROP pose over
  the roof. On the way the 0.5 m stick on the suction tool caught on the side of the body, wrist_1 was pushed
  back to about 56 degrees (target 90) and the move timed out after 30 s.
- The failure path never called `release()`, so the stick stayed welded to the tool and every later STOW /
  HOVER / TRIM move jammed against the roof. The edge was never trimmed.

The sequence that worked when run by hand on the machine (joint degrees), every joint reaching its target and
the stick ending on the roof at z = 1.392:

    HOVER [76.3, 4.0, 76.1, 9.9, 90, -23.7] -> PICK [76.3, 28.9, 42.7, 18.4, 90, -23.7] -> grab -> HOVER
    -> LIFT [76.3, -71.4, 84.4, 77.0, 90, -23.7]     (still beside the body, tool tip about 0.5 m above the roof)
    -> OVER [-50.5, -80.5, 96.3, 74.3, 90, -25.5]    (over the tray, same height)
    -> DROP [-50.5, -73.2, 108.6, 54.6, 90, -25.5]   (about 0.25 m above the roof) -> release
    -> OVER -> STOW [-60, 0, 170, 60, 0, 0]

So the rule is: lift above the roof first, then swing, then lower. `kazam.armposes` has the same rule built in
(side_transit, roof_transit, tray_drop_path, tray_regrab_path, ground_place_path). And: whatever goes wrong
after a grab, release the tool before doing anything else.
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from kazam import armposes  # noqa: E402
from kazam.fakeworld import FakeSim  # noqa: E402
from kazam.mission import Mission, reset_scene  # noqa: E402
from kazam.scene import BODY_HALF_W, BODY_X, TRAY  # noqa: E402

ROOF_Z = TRAY[2]
SWING_CLEARANCE = 0.25      # a held object crosses the body's edge with the tool tip at least this far above the roof


class Recorder(FakeSim):
    """Remembers, for every arm move, the target joints and what the tool was holding when the move began."""

    def __init__(self, *a, fail_roof_moves: bool = False, **kw):
        super().__init__(*a, **kw)
        self.trace = []
        self.fail_roof_moves = fail_roof_moves

    async def move_arm(self, joints_deg) -> None:
        joints = [float(j) for j in joints_deg]
        self.trace.append((joints, self.held))
        if self.fail_roof_moves and self.held and over_body(joints):
            raise RuntimeError("arm move timed out (the held object is caught on the body)")
        await super().move_arm(joints)


def over_body(joints) -> bool:
    x, y, _ = armposes.tip_from_joints(joints)
    return BODY_X[0] < x < BODY_X[1] and abs(y) < BODY_HALF_W


def run(sim, **opts):
    async def go():
        scene = await reset_scene(sim, 1, opts)
        return await Mission(sim, opts, scene).run()
    return asyncio.run(go())


def test_a_held_object_is_lifted_above_the_roof_before_it_swings_over_the_body():
    sim = Recorder(has_arm=True, has_tool=True)
    r = run(sim)
    carried = [i for i, (_, held) in enumerate(sim.trace) if held]
    assert carried, "the arm never carried anything; timeline: %s" % r["metrics"].get("timeline")
    for i in carried:
        if i == 0:
            continue
        a, b = sim.trace[i - 1][0], sim.trace[i][0]
        if over_body(a) == over_body(b):
            continue
        za, zb = armposes.tip_from_joints(a)[2], armposes.tip_from_joints(b)[2]
        assert min(za, zb) >= ROOF_Z + SWING_CLEARANCE, (
            "the arm swings %s across the edge of the body with the tool tip at %.2f m -> %.2f m; lift it to at "
            "least %.2f m (%.2f m above the roof) beside the body first, swing, then lower. Moves: %s -> %s"
            % (sim.trace[i][1], za, zb, ROOF_Z + SWING_CLEARANCE, SWING_CLEARANCE, a, b))


def test_the_tool_lets_go_when_a_move_fails_after_a_grab():
    sim = Recorder(has_arm=True, has_tool=True, fail_roof_moves=True)
    r = run(sim)
    assert sim.held is None, "a failed move left %s welded to the tool; timeline: %s" % (
        sim.held, r["metrics"].get("timeline"))
    assert sim.calls.get("release", 0) >= 1
    # a pick that fails is a result, not a crash, and the arm can still trim the edge afterwards
    assert r["metrics"].get("edge_trim", 0.0) >= 0.9, r["summary"]
