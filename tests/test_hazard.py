import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from kazam import geometry as G  # noqa: E402
from kazam import hazard as H  # noqa: E402
from kazam import scene  # noqa: E402


def stripe1_pose(bumper_x: float):
    """Base pose on stripe 1 (heading -x) with the front bumper at world x = bumper_x."""
    return (bumper_x + scene.BODY_X[1], scene.STRIPE_Y[1], math.pi)


# ---------------------------------------------------------------- BallHazard
def test_ball_numbers_and_determinism():
    for seed in range(1, 30):
        b = H.BallHazard(seed)
        assert b.name == "ball_1" and b.radius == pytest.approx(0.11) and b.stripe == 1
        assert b.rest_xy[1] == pytest.approx(scene.STRIPE_Y[1])
        assert H.REST_X[0] <= b.rest_xy[0] <= H.REST_X[1]
        assert abs(b.start_xy[0] - b.rest_xy[0]) <= 1.5
        assert b.start_xy[1] == pytest.approx(H.START_Y, abs=0.2)
        assert not (scene.MOW_X[0] <= b.park[0] <= scene.MOW_X[1] and scene.MOW_Y[0] <= b.park[1] <= scene.MOW_Y[1])
        assert b.kicked_at is None
        assert 3.0 < b.v0 < 4.2                      # starts near 3.5 m/s
        assert (b.rest_xy, b.start_xy) == (H.BallHazard(seed).rest_xy, H.BallHazard(seed).start_xy)


def test_kick_once_and_only_on_stripe_1():
    b = H.BallHazard(1)
    rx = b.rest_xy[0]
    near = stripe1_pose(rx + 2.0)                    # bumper 2 m short of the rest point
    for stripe in (0, 2, 3, None):
        assert not b.maybe_kick(1.0, near, stripe, 1.2)
    assert b.kicked_at is None
    far = stripe1_pose(rx + b.trigger_gap(1.2) + 0.5)
    assert not b.maybe_kick(2.0, far, 1, 1.2)
    assert b.maybe_kick(3.0, near, 1, 1.2)
    assert b.kicked_at == 3.0
    assert not b.maybe_kick(4.0, near, 1, 1.2)       # never twice
    assert b.kicked_at == 3.0


def test_disabled_never_kicks():
    b = H.BallHazard(1, enabled=False)
    assert not b.maybe_kick(0.0, stripe1_pose(b.rest_xy[0] + 1.0), 1, 1.2)
    x, y, q, moving = b.position(100.0)
    assert (x, y) == pytest.approx(b.park) and not moving and not b.done(100.0)


def test_trigger_gap_gives_3m_lead():
    b = H.BallHazard(1)
    assert b.trigger_gap(1.2) == pytest.approx(3.0 + 1.2 * b.roll_s)
    assert b.trigger_gap(0.0) == pytest.approx(3.0 + 0.3 * b.roll_s)
    # a mower at a steady 1.2 m/s, ticking at 20 Hz: the ball comes to rest 3 m (+ one tick) ahead of the bumper
    t, dt, bx = 0.0, 0.05, b.rest_xy[0] + 8.0
    while not b.maybe_kick(t, stripe1_pose(bx), 1, 1.2):
        t, bx = t + dt, bx - 1.2 * dt
    bx_at_rest = bx - 1.2 * b.roll_s
    assert bx_at_rest - b.rest_xy[0] == pytest.approx(3.0, abs=1.2 * dt + 1e-9)


def test_stripe_start_kick_is_still_ahead():
    """Stripe 1 starts with the bumper at STRIPE_X[1] - BODY_X[1]; the rest point is ahead of it."""
    for seed in range(1, 50):
        b = H.BallHazard(seed)
        assert b.bumper_gap((scene.STRIPE_X[1], scene.STRIPE_Y[1], math.pi)) > 3.0


def test_roll_path_park_then_segment_then_rest():
    b = H.BallHazard(7)
    x, y, q, moving = b.position(5.0)
    assert (x, y) == pytest.approx(b.park) and q == [1.0, 0.0, 0.0, 0.0] and not moving
    assert not b.done(5.0)
    assert b.maybe_kick(10.0, stripe1_pose(b.rest_xy[0] + 1.0), 1, 0.0)
    (sx, sy), (rx, ry) = b.start_xy, b.rest_xy
    L = math.hypot(rx - sx, ry - sy)
    x, y, q, moving = b.position(10.0)
    assert (x, y) == pytest.approx(b.start_xy) and moving
    ax, ay = -(ry - sy) / L, (rx - sx) / L            # z x travel direction
    last_s = -1.0
    for i in range(0, 221):
        t = 10.0 + i * 0.01
        x, y, q, moving = b.position(t)
        # on the segment start..rest, never beyond either end
        s = ((x - sx) * (rx - sx) + (y - sy) * (ry - sy)) / L
        off = abs(-(x - sx) * (ry - sy) + (y - sy) * (rx - sx)) / L
        assert off < 1e-9 and -1e-9 <= s <= L + 1e-9
        assert s >= last_s - 1e-12                    # monotone
        last_s = s
        assert sum(c * c for c in q) == pytest.approx(1.0, abs=1e-12)
        # a turn of distance / radius about the horizontal axis perpendicular to the travel direction
        h = s / b.radius / 2
        assert q == pytest.approx([math.cos(h), ax * math.sin(h), ay * math.sin(h), 0.0], abs=1e-9)
    x, y, q, moving = b.position(10.0 + b.roll_s)
    assert (x, y) == (rx, ry) and not moving and b.done(10.0 + b.roll_s)
    x, y, q2, moving = b.position(99.0)
    assert (x, y) == (rx, ry) and not moving and q2 == q
    assert sum(c * c for c in q2) == pytest.approx(1.0)


def test_roll_rotation_matches_rolling_without_slipping():
    """The quaternion's angle equals distance / radius (checked by composing small steps)."""
    ev = {"start_xy": (0.0, 3.0), "rest_xy": (0.0, -1.88), "park": (0.0, 0.0), "radius": 0.11, "roll_s": 2.2}
    _, _, q, _ = H.ball_position(ev, 0.5)
    x, y, _, _ = H.ball_position(ev, 0.5)
    s = 3.0 - y
    theta = s / 0.11
    assert q == pytest.approx([math.cos(theta / 2), math.sin(theta / 2), 0.0, 0.0])
    # travelling -y, the axis is z x (-y) = +x: a positive turn about +x moves the top of the ball toward -y
    assert x == 0.0


def test_initial_roll_speed():
    b = H.BallHazard(1)
    b.kicked_at = 0.0
    x0, y0, _, _ = b.position(0.0)
    x1, y1, _, _ = b.position(0.01)
    v = math.hypot(x1 - x0, y1 - y0) / 0.01
    assert 3.0 < v < 4.2


# ---------------------------------------------------------------- corridor and braking
def test_in_corridor_edges():
    pose = (0.0, 0.0, 0.0)
    bumper = scene.BODY_X[1]
    r = 0.11
    inside, gap = H.in_corridor(pose, bumper + 2.0 + r, 0.0, r, 3.0)
    assert inside and gap == pytest.approx(2.0)
    inside, gap = H.in_corridor(pose, bumper + 3.5 + r, 0.0, r, 3.0)
    assert not inside and gap == pytest.approx(3.5)            # beyond range
    lim = scene.BODY_HALF_W + r + 0.15
    assert H.in_corridor(pose, bumper + 1.0, lim - 0.01, r, 3.0)[0]
    assert not H.in_corridor(pose, bumper + 1.0, lim + 0.01, r, 3.0)[0]
    assert not H.in_corridor(pose, bumper + 1.0, -(lim + 0.01), r, 3.0)[0]
    assert H.in_corridor(pose, bumper + 1.0, -(lim - 0.01), r, 3.0)[0]
    # touching the bumper: gap 0, inside
    inside, gap = H.in_corridor(pose, bumper + r, 0.0, r, 3.0)
    assert inside and gap == pytest.approx(0.0)
    # already under the body: negative gap; straddling the bumper line still counts, fully under does not
    inside, gap = H.in_corridor(pose, bumper, 0.0, r, 3.0)
    assert inside and gap == pytest.approx(-r)
    inside, gap = H.in_corridor(pose, 1.0, 0.0, r, 3.0)
    assert not inside and gap < 0
    # behind the mower
    assert not H.in_corridor(pose, -3.0, 0.0, r, 3.0)[0]
    # heading pi: ahead means -x
    p2 = (5.0, -1.88, math.pi)
    inside, gap = H.in_corridor(p2, 5.0 - bumper - 1.0 - r, -1.88, r, 3.0)
    assert inside and gap == pytest.approx(1.0)
    assert not H.in_corridor(p2, 5.0 + bumper + 1.0, -1.88, r, 3.0)[0]


def test_stop_distance_and_ttc():
    assert H.stop_distance(1.2, 2.5) == pytest.approx(0.288)
    assert H.stop_distance(0.0, 2.5) == 0.0
    assert H.stop_distance(1.0, 0.0) == math.inf
    assert H.time_to_collision(3.0, 1.2) == pytest.approx(2.5)
    assert H.time_to_collision(3.0, 0.0) == math.inf
    assert H.time_to_collision(-0.1, 1.2) == 0.0


# ---------------------------------------------------------------- sidestep
@pytest.mark.parametrize("yaw", [0.0, math.pi])
@pytest.mark.parametrize("gap", [2.0, 3.0, 4.5])
@pytest.mark.parametrize("lateral", [0.0, 0.25, -0.3])
def test_sidestep_puts_tool_over_target(yaw, gap, lateral):
    pose = (4.0, -1.88, yaw)
    r = H.BALL_RADIUS
    target = G.to_world(pose, scene.BODY_X[1] + gap + r, lateral)
    plan = H.sidestep_plan(pose, target)
    assert plan["feasible"]
    assert plan["drive_m"] >= 0
    tw = plan["tool_world"]
    assert math.hypot(tw[0] - target[0], tw[1] - target[1]) < 1e-3
    # consistent with driving drive_m along spin_yaw and place_point
    dx, dy = plan["drive_to"][0] - pose[0], plan["drive_to"][1] - pose[1]
    assert math.hypot(dx, dy) == pytest.approx(plan["drive_m"])
    if plan["drive_m"] > 1e-9:
        assert math.atan2(dy, dx) == pytest.approx(plan["spin_yaw"], abs=1e-9) or abs(
            G.wrap(math.atan2(dy, dx) - plan["spin_yaw"])) < 1e-9
    pp = H.place_point((plan["drive_to"][0], plan["drive_to"][1], plan["spin_yaw"]))
    assert pp == pytest.approx(tw)
    assert plan["back_to"] == pytest.approx(pose[:2]) and plan["resume_yaw"] == yaw
    assert plan["swept_clear"]                        # the target slides past 0.22 m from the right side
    assert plan["spin_clear"]                         # >= 2 m ahead: the front corner never reaches it
    assert -math.pi <= plan["spin_yaw"] < math.pi
    # the target ends up on the right, at lateral tool_y
    lx, ly = G.to_local((plan["drive_to"][0], plan["drive_to"][1], plan["spin_yaw"]), *target)
    assert (lx, ly) == pytest.approx(H.TOOL_LOCAL, abs=1e-6)


def test_sidestep_infeasible_when_too_close():
    pose = (0.0, 0.0, 0.0)
    plan = H.sidestep_plan(pose, (1.0, 0.0))          # inside the 1.30 m reach circle
    assert not plan["feasible"] and plan["reason"]
    plan = H.sidestep_plan(pose, (1.40, 0.0))         # sqrt(1.4^2 - 1.3^2) = 0.52 < 0.64: would drive backward
    assert not plan["feasible"] and "close" in plan["reason"]
    plan = H.sidestep_plan(pose, (1.50, 0.0))         # sqrt(1.5^2 - 1.3^2) = 0.748 > 0.64: feasible
    assert plan["feasible"] and plan["drive_m"] == pytest.approx(math.sqrt(1.5 ** 2 - 1.3 ** 2) - 0.64)


def test_sidestep_flags_unsafe_spin_and_drive():
    pose = (0.0, 0.0, 0.0)
    # just in front of the bumper: the spin swings the front-right corner through it
    plan = H.sidestep_plan(pose, (scene.BODY_X[1] + 0.12, 0.0))
    assert plan["feasible"] and not plan["spin_clear"]
    # a tool point tucked in next to the body: the drive passes too close
    plan = H.sidestep_plan(pose, (5.0, 0.0), tool_local=(0.64, -1.15))
    assert plan["feasible"] and not plan["swept_clear"]


def test_place_point():
    assert H.place_point((0.0, 0.0, 0.0)) == pytest.approx((0.64, -1.30))
    assert H.place_point((1.0, 2.0, math.pi)) == pytest.approx((1.0 - 0.64, 2.0 + 1.30))


# ---------------------------------------------------------------- cleared
def test_cleared():
    swaths = [(-0.94, -2.82), (-2.82, -4.70), (-4.70, -6.63)]
    r = 0.11
    assert H.cleared((6.0, -0.50), r, swaths)                     # on stripe 0's mowed swath
    assert not H.cleared((6.0, -0.80), r, swaths)                 # 0.03 m from stripe 1's band
    assert H.cleared((6.0, -0.94 + r + 0.10 + 0.001), r, swaths)  # just outside margin
    assert not H.cleared((6.0, -0.94 + r + 0.10 - 0.001), r, swaths)
    assert not H.cleared((6.0, -3.0), r, swaths)
    assert H.cleared((6.0, -7.5), r, swaths)                      # on the sidewalk side, past the last band
    assert H.cleared((14.0, -3.0), r, swaths)                     # off the lawn's x range
    assert not H.cleared((12.7, -3.0), r, swaths)                 # within r + margin of the lawn end
    assert H.cleared((6.0, -3.0), r, [])
