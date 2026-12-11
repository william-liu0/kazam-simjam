import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from kazam import armposes as A  # noqa: E402
from kazam.scene import ARM_MOUNT, TRAY, TRIM_TOOL  # noqa: E402

MM5 = 0.005


def close(p, q, tol):
    return all(abs(a - b) <= tol for a, b in zip(p, q))


def joints_close(p, q, tol=0.5):
    return all(abs(A._wrap(a - b)) <= tol for a, b in zip(p, q))


def is_down(q):
    return close(A.tool_axis(q), (0.0, 0.0, -1.0), 1e-5)   # joints are rounded to 1e-4 degrees


# ---- forward kinematics reproduces the four poses verified on the live machine ----
def test_trim_pose_tip():
    x, y, z = A.tip_from_joints(A.TRIM_JOINTS)
    assert close((x, y, z), (TRIM_TOOL[0], TRIM_TOOL[1], 0.12), MM5)
    assert is_down(A.TRIM_JOINTS)


def test_hover_pose_tip():
    assert close(A.tip_from_joints(A.HOVER_JOINTS), (TRIM_TOOL[0], TRIM_TOOL[1], 0.45), MM5)
    assert is_down(A.HOVER_JOINTS)


def test_drop_pose_tip():
    x, y, z = A.tip_from_joints(A.DROP_JOINTS)
    assert close((x, y), TRAY[:2], MM5)
    assert abs((z - ARM_MOUNT[2]) - 0.149) <= MM5          # ~0.149 above the mount plane
    assert abs((z - TRAY[2]) - A.DROP_HEIGHT_ABOVE_ROOF) <= MM5
    assert is_down(A.DROP_JOINTS)


def test_stow_pose_over_the_roof():
    x, y, z = A.tip_from_joints(A.STOW_JOINTS)
    assert z > A.ROOF_Z
    assert A.in_footprint(x, y)


def test_closed_form_matches_fk():
    # the tool-down closed form of the module docstring, against full forward kinematics
    for q in (A.TRIM_JOINTS, A.HOVER_JOINTS, A.DROP_JOINTS):
        q1, q2, q3 = (math.radians(v) for v in q[:3])
        assert abs(q[1] + q[2] + q[3] - 90.0) < 0.05 and q[4] == 90.0
        rw1 = A.L2 * math.cos(q2) + A.L3 * math.cos(q2 + q3)
        az = q1 + math.pi + math.atan2(A.D4, rw1 - A.D5)
        R = math.hypot(rw1 - A.D5, A.D4)
        h = ARM_MOUNT[2] + A.D1 - (A.L2 * math.sin(q2) + A.L3 * math.sin(q2 + q3)) - A.D6 - A.TOOL_LEN
        pred = (ARM_MOUNT[0] + R * math.cos(az), ARM_MOUNT[1] + R * math.sin(az), h)
        assert close(pred, A.tip_from_joints(q), 1e-9)


def test_trim_hover_horizontal_distance():
    for q in (A.TRIM_JOINTS, A.HOVER_JOINTS):
        x, y, _ = A.tip_from_joints(q)
        assert abs(math.hypot(x - ARM_MOUNT[0], y - ARM_MOUNT[1]) - 0.850) < MM5
        assert abs(math.degrees(math.atan2(y - ARM_MOUNT[1], x - ARM_MOUNT[0])) + 90.0) < 0.5


# ---- inverse kinematics returns the verified poses for their targets ----
def test_ik_returns_verified_poses():
    assert joints_close(A.tool_down_joints(0.64, -1.25, 0.12), A.TRIM_JOINTS)
    assert joints_close(A.tool_down_joints(0.64, -1.25, 0.45), A.HOVER_JOINTS)
    assert joints_close(A.tool_down_joints(0.05, 0.0, TRAY[2] + A.DROP_HEIGHT_ABOVE_ROOF, wrist3_deg=-25.5),
                        A.DROP_JOINTS)
    assert joints_close(A.side_pick(0.12), A.TRIM_JOINTS)
    assert joints_close(A.side_pick(0.45), A.HOVER_JOINTS)
    assert joints_close(A.tray_pose(), A.DROP_JOINTS)
    assert joints_close(A.tool_down_joints(0.64, -1.25, 0.12, elbow="up"), A.TRIM_JOINTS)


@pytest.mark.parametrize("target", [(0.64, -1.25, 0.12), (0.3, -1.3, 0.25), (1.1, -1.2, 0.3), (0.05, 0.0, 1.5),
                                    (0.2, 0.3, 1.45), (1.2, -0.3, 1.6), (0.64, -1.4, 1.0), (0.0, -0.9, 1.7)])
@pytest.mark.parametrize("elbow", ["auto", "down"])
def test_ik_round_trip(target, elbow):
    q = A.tool_down_joints(*target, elbow=elbow)
    assert close(A.tip_from_joints(q), target, 1e-4)
    assert is_down(q)
    assert all(-180.0 < v <= 180.0 for v in q)
    assert (q[2] > 0) == (elbow == "auto")


def test_auto_branch_signs():
    side, roof = A.side_pick(0.12), A.tray_pose()
    assert side[1] > 0 and side[2] > 0          # side: upper arm below horizontal, elbow up
    assert roof[1] < 0 and roof[2] > 0          # roof: upper arm raised, same elbow-up branch


def test_tool_yaw():
    for yaw in (0.0, 37.0, -120.0):
        q = A.tool_down_joints(0.64, -1.25, 0.2, tool_yaw_deg=yaw)
        T = A.fk_frames(q)[6]
        assert abs(A._wrap(math.degrees(math.atan2(T[1][0], T[0][0])) - yaw)) < 1e-3
        assert close(A.tip_from_joints(q), (0.64, -1.25, 0.2), 1e-4)


def test_out_of_reach_raises():
    with pytest.raises(ValueError, match="out of reach"):
        A.tool_down_joints(0.64, -2.0, 0.12)
    with pytest.raises(ValueError, match="out of reach"):
        A.tool_down_joints(ARM_MOUNT[0], ARM_MOUNT[1], 1.2)      # on the mount axis
    with pytest.raises(ValueError, match="out of reach"):
        A.tool_down_joints(3.5, -0.4, 0.2)                      # in front of the mower
    with pytest.raises(ValueError):
        A.tool_down_joints(0.64, -1.25, 0.12, elbow="sideways")
    assert not A.reachable(0.64, -2.0, 0.12)
    assert A.reachable(0.64, -1.25, 0.12)


def test_max_side_reach():
    for z in (0.12, 0.25):
        R = A.max_side_reach(z)
        assert A.reachable(ARM_MOUNT[0], ARM_MOUNT[1] - (R - 0.002), z)
        assert not A.reachable(ARM_MOUNT[0], ARM_MOUNT[1] - (R + 0.002), z)
    assert 0.99 < A.max_side_reach(0.12) < 1.01
    assert 1.10 < A.max_side_reach(0.25) < 1.13
    assert A.max_side_reach(0.25, margin=0.05) < A.max_side_reach(0.25)
    assert A.side_lateral_limit(0.12) == pytest.approx(ARM_MOUNT[1] - A.max_side_reach(0.12))


def test_soccer_ball_pick_and_set_down():
    path = A.ground_pick_path(0.22, lateral=-1.30)
    assert len(path) == 3 and path[0] == path[2]
    assert len({round(q[0], 6) for q in path}) == 1            # straight down and up: q1 never changes
    assert close(A.tip_from_joints(path[1]), (0.64, -1.30, 0.25), 1e-4)
    assert close(A.tip_from_joints(path[0]), (0.64, -1.30, 0.45), 1e-4)
    place = A.ground_place_path(0.25, -1.40, 0.20, held_height=0.22, via_transit=False)
    assert close(A.tip_from_joints(place[1]), (0.20, -1.40, 0.25), 1e-4)


def test_tray_paths():
    drop = A.tray_drop_path(TRAY[:2])
    assert joints_close(drop[-1], A.DROP_JOINTS)
    assert all(A.tip_from_joints(q)[2] >= A.TRANSIT_Z - 1e-6 for q in drop[:2])
    ball_drop = A.tray_drop_path(TRAY[:2], held_height=0.25)
    assert A.tip_from_joints(ball_drop[-1])[2] - 0.25 >= A.ROOF_Z + A.HELD_MARGIN - 1e-6
    regrab = A.tray_regrab_path((0.15, 0.1), thickness=0.06)
    assert close(A.tip_from_joints(regrab[1]), (0.15, 0.1, 1.38 + 0.06 + 0.03), 1e-4)
    assert A.tip_from_joints(regrab[0])[2] >= A.TRANSIT_Z - 1e-6


def test_tray_slot_limits():
    rmin, rmax = A.tray_slot_limits()
    assert rmin == A.TRAY_MIN_RADIUS and 1.40 < rmax < 1.43
    for sx in (-0.25, 0.05, 0.35):
        for sy in (-0.2, 0.0, 0.25, 0.5):
            A.tray_pose((sx, sy))
            for path in (A.tray_regrab_path((sx, sy), 0.06), A.tray_drop_path((sx, sy))):
                c = A.path_clearance(path)
                assert c["over_body"] is None or c["over_body"] >= 0.06 - 1e-6


def test_path_helpers_are_tool_down():
    paths = [A.ground_pick_path(0.05), A.tray_drop_path(), A.tray_regrab_path(), A.ground_place_path(0.1),
             A.unstow_path(), A.trim_path(), A.stow_path(True)[:-1]]
    for p in paths:
        for q in p:
            assert is_down(q)
            assert all(-180.0 < v <= 180.0 for v in q)


def test_interpolate_step():
    s = A.interpolate([A.HOVER_JOINTS, A.DROP_JOINTS], 5.0)
    assert s[0] == [float(v) for v in A.HOVER_JOINTS] and close(s[-1], A.DROP_JOINTS, 1e-9)
    assert all(max(abs(b - a) for a, b in zip(p, q)) <= 5.0 + 1e-9 for p, q in zip(s, s[1:]))


def test_clearance_report():
    rows = A.clearance_report()
    assert len(rows) >= 6
    assert not rows[0]["ok"]                                    # the live direct moves: reference, known bad
    for r in rows[1:]:
        assert r["ok"], r
    # tool tip never goes through the roof on any helper path
    assert all(r["over_body"] is None or r["over_body"] > -0.01 for r in rows[1:])


def test_body_model():
    assert abs(A.body_top(0.05, 0.0) - 1.368) < 0.01            # roof under the tray
    assert A.body_top(0.48, 0.26) == pytest.approx(1.63)        # beacon
    assert A.body_top(0.0, -0.8) == pytest.approx(1.04)         # top of the rear tyre
    assert A.body_top(0.64, -1.25) == 0.0                       # beside the body: ground
