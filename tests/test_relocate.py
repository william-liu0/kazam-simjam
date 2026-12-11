"""Tests for kazam.relocate: roof-tray slots, tray waypoints, the drive to the woods and the unload plan."""

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from kazam import relocate as R  # noqa: E402
from kazam import scene  # noqa: E402

try:
    from kazam import armposes as AP  # noqa: E402
except Exception:  # noqa: BLE001
    AP = None

needs_armposes = pytest.mark.skipif(AP is None or R._armposes is None, reason="kazam.armposes not importable")

THICKNESSES = (0.02, 0.04, 0.08, 0.12)


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


# ---------------------------------------------------------------- slots
def test_default_slots_distinct_on_roof_reachable_and_spaced():
    slots = R.TraySlots().slots
    assert len(slots) >= 2
    assert len(set(slots)) == len(slots)
    for x, y in slots:
        assert R.ROOF_FLAT_X[0] <= x <= R.ROOF_FLAT_X[1], (x, y)
        assert R.ROOF_FLAT_Y[0] <= y <= R.ROOF_FLAT_Y[1], (x, y)
        assert _dist((x, y), R.MOUNT_XY) <= 0.95, (x, y)
    for i, a in enumerate(slots):
        for b in slots[i + 1:]:
            assert _dist(a, b) >= 0.20, (a, b)


def test_tray_slots_bookkeeping():
    t = R.TraySlots([(0.05, 0.0), (0.05, 0.24), (0.05, -0.24)])
    a = t.next_slot("stick_1")
    b = t.next_slot("stone_1")
    assert a != b
    assert t.next_slot("stick_1") == a            # idempotent
    assert t.slot_of("stone_1") == b
    assert t.slot_of("nothing") is None
    assert t.items() == ["stick_1", "stone_1"]
    c = t.next_slot("stick_2")
    assert c not in (a, b)
    with pytest.raises(ValueError):
        t.next_slot("stone_2")
    t.release("stone_1")
    assert t.slot_of("stone_1") is None
    assert t.items() == ["stick_1", "stick_2"]
    assert t.next_slot("stone_2") == b            # the freed slot is reused
    t.release("unknown")                          # no-op


# ---------------------------------------------------------------- the woods route
def _follow(route, pose):
    x, y, yaw = pose
    for seg in route:
        assert seg["kind"] in ("drive", "spin")
        assert "name" in seg
        if seg["kind"] == "spin":
            yaw = seg["yaw"]
        else:
            assert seg["tool"] is None
            ax, ay = seg["a"]
            bx, by = seg["b"]
            assert _dist((ax, ay), (x, y)) < 1e-6, "a drive must start where the mower is"
            heading = math.atan2(by - ay, bx - ax)
            assert abs(R._wrap(heading - yaw)) < math.radians(1.5), "a drive must go where the mower faces"
            x, y = bx, by
    return x, y, yaw


@pytest.mark.parametrize("start", [None, R.EDGE_TRIM_END, (13.2, -5.64, math.pi), (12.0, -4.0, -0.5)])
def test_route_ends_at_drop_pose_with_tool_over_woods(start):
    route = R.woods_route(start)
    x, y, yaw = _follow(route, start if start is not None else R.EDGE_TRIM_END)
    dx, dy, dyaw = R.woods_drop_pose()
    assert _dist((x, y), (dx, dy)) < 1e-6
    assert abs(R._wrap(yaw - dyaw)) < 1e-6
    tx, ty = R.tool_point_world((x, y, yaw))
    assert R.in_woods(tx, ty), (tx, ty)


def test_fallback_drop_numbers():
    if R._estate is not None and getattr(R._estate, "WOODS_DROP", None) is not None:
        pytest.skip("estate.WOODS_DROP is defined")
    assert R.woods_drop_pose() == pytest.approx((15.9, -5.64, math.pi / 2))
    assert R.tool_point_world() == pytest.approx((17.15, -5.0))


def test_drop_pose_keeps_body_off_lawn_sidewalk():
    pose = R.woods_drop_pose()
    for lx in (scene.BODY_X[0], scene.BODY_X[1]):
        for ly in (-scene.BODY_HALF_W, scene.BODY_HALF_W):
            cx, cy = R._to_world(pose, lx, ly)
            assert not R.on_sidewalk(cx, cy), (cx, cy)


# ---------------------------------------------------------------- the woods zone
def test_in_woods_false_on_lawn_and_sidewalk():
    for i in range(61):
        x = scene.MOW_X[0] + (scene.MOW_X[1] - scene.MOW_X[0]) * i / 60
        for j in range(41):
            y = scene.MOW_Y[0] + (scene.MOW_Y[1] - scene.MOW_Y[0]) * j / 40
            assert not R.in_woods(x, y), (x, y)
    for i in range(121):
        x = -5.0 + 35.0 * i / 120
        for j in range(9):
            y = R.SIDEWALK_Y[0] + (R.SIDEWALK_Y[1] - R.SIDEWALK_Y[0]) * j / 8
            assert not R.in_woods(x, y), (x, y)


def test_in_woods_true_at_tool_point():
    assert R.in_woods(*R.tool_point_world())


# ---------------------------------------------------------------- waypoints
def _check_path(path, held=0.0):
    for q in path:
        assert len(q) == 6 and all(isinstance(v, float) for v in q)
        ax, ay, az = AP.tool_axis(q)
        assert az == pytest.approx(-1.0, abs=1e-6), "tool must point down"
    c = AP.path_clearance(path, held)
    if c["over_body"] is not None:
        assert c["over_body"] >= -1e-6, c
    if c["above_ground"] is not None:
        assert c["above_ground"] >= -1e-6, c
    if c["chain_over_body"] is not None:
        assert c["chain_over_body"] >= 0.0, c


@needs_armposes
@pytest.mark.parametrize("t", THICKNESSES)
def test_tray_drop_and_regrab_reachable_and_clear(t):
    for slot in R.TraySlots().slots:
        drop = R.tray_drop_joints(slot, t)
        _check_path(drop)
        _check_path(drop, held=t + R.GRASP_GAP)
        rx, ry, rz = AP.tip_from_joints(drop[-2])
        assert (rx, ry) == pytest.approx(slot, abs=1e-4)
        assert rz == pytest.approx(R.ROOF_Z + t + R.drop_height_m, abs=1e-4)
        sx, sy, sz = AP.tip_from_joints(drop[-1])
        assert sz >= R.ROOF_Z + R.SAFE_ABOVE_ROOF - 1e-4
        assert drop[1] == drop[-1]
        regrab = R.tray_regrab_joints(slot, t)
        assert len(regrab) == 3 and regrab[0] == regrab[2]
        _check_path(regrab)
        _check_path(regrab[1:], held=t + R.GRASP_GAP)
        gz = AP.tip_from_joints(regrab[1])[2]
        assert gz == pytest.approx(R.ROOF_Z + t + R.regrab_clearance_m, abs=1e-4)
        assert gz - (R.ROOF_Z + t) <= 0.13          # inside the suction cup's attach window


@needs_armposes
@pytest.mark.parametrize("t", THICKNESSES)
def test_place_joints(t):
    path = R.place_joints(t)
    assert len(path) == 4                          # [transit, hover, release, hover]
    hover, release = AP.tip_from_joints(path[1]), AP.tip_from_joints(path[2])
    assert hover[2] == pytest.approx(max(0.45, t + 0.06 + 0.15), abs=1e-4)
    assert release[2] - R.GRASP_GAP - t == pytest.approx(R.PLACE_BOTTOM_GAP, abs=1e-4)   # item bottom above the ground
    assert 0.08 <= R.PLACE_BOTTOM_GAP <= 0.15      # high enough that a crooked stick cannot touch down first
    assert (release[0], release[1]) == pytest.approx(R.TOOL_XY, abs=1e-4)
    assert path[1] == path[3]
    _check_path(path)
    _check_path(path[1:], held=t + R.GRASP_GAP)
    assert len(R.place_joints(t, via_transit=False)) == 3


@needs_armposes
def test_unload_plan_reverse_order_and_in_woods():
    tray = R.TraySlots()
    names = ["stick_1", "stone_1", "stick_2"][:len(tray.slots)]
    for n in names:
        tray.next_slot(n)
    thick = {"stick_1": 0.04, "stone_1": 0.10, "stick_2": 0.04}
    plan = R.unload_plan(tray, thick)
    assert [s["name"] for s in plan] == list(reversed(names))
    worlds = []
    for step in plan:
        assert step["expect"] == "in_woods"
        assert step["slot"] == tray.slot_of(step["name"])
        _check_path(step["regrab"])
        _check_path(step["place"])
        t = thick[step["name"]] + R.GRASP_GAP
        _check_path(step["regrab"][1:] + step["place"][:3], held=t)
        assert R.in_woods(*step["world"]), step["world"]
        worlds.append(step["world"])
    for i, a in enumerate(worlds):
        for b in worlds[i + 1:]:
            assert _dist(a, b) >= 0.20
    # the same plan from a plain list of names (slots assigned in pick order) and a callable thickness
    plan2 = R.unload_plan(names, lambda n: thick[n])
    assert [s["name"] for s in plan2] == [s["name"] for s in plan]
    assert [s["regrab"] for s in plan2] == [s["regrab"] for s in plan]


def test_missing_armposes_raises_import_error_at_call_time(monkeypatch):
    monkeypatch.setattr(R, "_armposes", None)
    with pytest.raises(ImportError):
        R.tray_drop_joints((0.05, 0.0), 0.04)
    with pytest.raises(ImportError):
        R.tray_regrab_joints((0.05, 0.0), 0.04)
    with pytest.raises(ImportError):
        R.place_joints(0.04)
