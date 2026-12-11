import asyncio
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from kazam.fakeworld import FakeSim  # noqa: E402
from kazam.mission import Mission, reset_scene  # noqa: E402


def run(seed=1, sim=None, **opts):
    """One mission on the fake world. By default the mower has its roof arm and tool, as on the real machine."""
    async def go():
        s = sim or FakeSim(has_arm=True, has_tool=True)
        scene = await reset_scene(s, seed, opts)
        return await Mission(s, opts, scene).run()
    return asyncio.run(go())


def test_arm_collects_debris_and_trims():
    r = run(1, sim=FakeSim(has_arm=True, has_tool=True))
    assert r["passed"], r["summary"]
    m = r["metrics"]
    assert sorted(m["debris_collected"]) == ["stick_1", "stone_1"], m["timeline"]
    assert m["debris_deck_raises"] == 0
    assert m["arm_used"] and m["edge_trim"] >= 0.9
    # kid_1 on stripe 1, kid_2 on stripe 2 and dog_1 on stripe 3 each step in front of the mower
    assert m["stops_for_living"] == 3, m["timeline"]
    assert m["min_clearance_moving_m"] > 0.8 and m["min_blade_clearance_m"] > 2.0


def test_failed_grab_falls_back_to_raising_the_deck():
    r = run(1, sim=FakeSim(has_arm=True, has_tool=True, grab_works=False))
    assert r["passed"], r["summary"]
    m = r["metrics"]
    assert m["debris_collected"] == [] and m["debris_mowed_over"] == 0
    assert m["debris_deck_raises"] == 2 and sorted(m["pickup_failures"]) == ["stick_1", "stone_1"]


def test_arm_seeds_pass():
    for seed in (2, 3, 7):
        r = run(seed, sim=FakeSim(has_arm=True, has_tool=True))
        assert r["passed"], (seed, r["summary"])
        assert len(r["metrics"]["debris_collected"]) == 2, (seed, r["metrics"]["timeline"])
        assert r["metrics"]["stops_for_living"] == 3, (seed, r["metrics"]["timeline"])


def test_blind_robot_fails_with_the_arm_too():
    for opts in ({"perception": False}, {"sensor_range_m": 1.0}):
        r = run(1, sim=FakeSim(has_arm=True, has_tool=True), **opts)
        assert not r["passed"] and r["summary"].startswith("FAIL: safety"), r["summary"]


def test_default_seed_passes():
    r = run(1)
    assert r["passed"], r["summary"]
    m = r["metrics"]
    assert m["stops_for_living"] >= 1
    assert m["debris_mowed_over"] == 0
    assert m["sim_duration_s"] < 240
    assert m["trimmer_head"]["source"] == "measured"


def test_without_an_arm_the_edge_cannot_be_trimmed():
    r = run(1, sim=FakeSim())
    # no trimmer, and the deck has to be raised over both pieces of debris, which costs coverage
    assert not r["passed"] and "edge_trim" in r["metrics"]["failed_criteria"], r["summary"]
    assert r["metrics"]["edge_trim"] == 0.0 and r["metrics"]["trimmer_head"]["source"] == "not deployed"
    assert r["metrics"]["debris_mowed_over"] == 0 and r["metrics"]["debris_deck_raises"] == 2
    # the driving and the safety still hold up when the arm's jobs are not asked for
    assert run(1, sim=FakeSim(), min_edge_trim=0.0, min_coverage=0.85)["passed"]


def test_running_out_of_time_says_so():
    r = run(1, time_limit_s=60)
    assert not r["passed"] and r["summary"].startswith("FAIL: did not finish within 60 s"), r["summary"]


def test_no_perception_fails_on_safety():
    r = run(1, perception=False)
    assert not r["passed"]
    assert "safety" in r["metrics"]["failed_criteria"]
    assert r["summary"].startswith("FAIL: safety"), r["summary"]
    # a blind mower drives into the dog sitting on its stripe: both safety checks fire, not just the blades one
    assert r["metrics"]["hazard_violations"] > 0 and r["metrics"]["blade_violations"] > 0
    assert r["metrics"]["min_clearance_moving_m"] < 0.8


def test_short_sensor_range_fails():
    r = run(1, sensor_range_m=1.0)
    assert not r["passed"]
    assert "safety" in r["metrics"]["failed_criteria"]


def test_clean_coverage():
    r = run(1, actors=False, debris=False)
    assert r["passed"], r["summary"]
    assert r["metrics"]["coverage"] >= 0.97


def test_other_seeds_pass():
    for seed in (2, 3, 7):
        r = run(seed)
        assert r["passed"], (seed, r["summary"])


def test_reset_places_debris_deterministically():
    async def go(seed):
        sim = FakeSim()
        scene = await reset_scene(sim, seed)
        return scene["debris"], {k: v["position"] for k, v in sim.props.items()}
    a = asyncio.run(go(5))
    b = asyncio.run(go(5))
    c = asyncio.run(go(6))
    assert a == b
    assert a[0] != c[0]
    for d in a[0]:
        assert 3.0 <= d["x"] <= 10.0


def test_stability_numbers_match_a_hand_calculation():
    from kazam import stability
    # Arm level to the right (-y), flat ground, no braking. The right-hand edge of the support polygon runs from
    # (0, -0.8) to (2.24, -0.635); at the arm's x it is at about y = -0.75.
    r = stability.analyze(-90.0)
    # body: 1210 kg, 0.75 m inside. arm: 64 kg at y = -0.4 - 0.45 * 1.75 = -1.19, payload 20 kg at y = -2.15.
    restoring = 1210 * 0.745
    overturning = 64 * (1.1875 - 0.75) + 20 * (2.15 - 0.75)
    assert abs(r["safety_factor"] - restoring / overturning) / (restoring / overturning) < 0.06
    rep = stability.report()
    assert rep["ok"] and rep["worst_safety_factor"] >= 2.0 and rep["flat_safety_factor"] > rep["worst_safety_factor"]
    light = stability.report(vehicle_mass_kg=150)
    assert not light["ok"]


def test_a_body_too_light_for_the_arm_fails_on_stability():
    r = run(1, actors=False, debris=False, vehicle_mass_kg=150)
    assert not r["passed"] and "stability" in r["metrics"]["failed_criteria"], r["summary"]


class SlipperyTray(FakeSim):
    """The tool lets go, but the piece does not stay on the roof: it ends up on the lawn in the next stripe."""

    async def release(self):
        name = self.held
        await super().release()
        if name:
            self.props[name]["position"] = [self.x + 1.0, self.y - 1.88, 0.02]


class LosesItLater(FakeSim):
    """The piece lands in the tray, then slides off the roof before the run ends."""

    async def get_prop(self, name):
        x, y, z = await super().get_prop(name)
        self.checks = getattr(self, "checks", {})
        self.checks[name] = self.checks.get(name, 0) + 1
        return (x, y, z) if self.checks[name] == 1 else (x, y, 0.02)


def test_a_piece_that_falls_back_on_the_lawn_is_graded_where_it_lies():
    r = run(1, sim=SlipperyTray(has_arm=True, has_tool=True))
    m = r["metrics"]
    assert m["debris_collected"] == [] and sorted(m["pickup_failures"]) == ["stick_1", "stone_1"]
    # the mower raises its deck over the new spots, so nothing is mowed over
    assert m["debris_mowed_over"] == 0 and m["debris_deck_raises"] >= 1, m["timeline"]


def test_debris_that_slides_off_the_tray_fails_the_run():
    r = run(1, sim=LosesItLater(has_arm=True, has_tool=True))
    assert not r["passed"] and r["metrics"]["failed_criteria"] == ["debris"], r["summary"]
    assert "fell off the roof tray" in r["summary"]
    assert sorted(r["metrics"]["debris_fell_off_tray"]) == ["stick_1", "stone_1"]


class TrimMoveFails(FakeSim):
    async def move_arm(self, joints_deg):
        if abs(joints_deg[1] - 28.9) < 0.01 and abs(joints_deg[0] - 76.3) < 0.01:   # the trim pose, not a pick
            raise RuntimeError("arm: joint limit")
        await super().move_arm(joints_deg)


def test_an_arm_that_cannot_reach_the_trim_pose_fails_the_edge():
    r = run(1, sim=TrimMoveFails(has_arm=True, has_tool=True), pickup=False, min_coverage=0.85)
    assert not r["passed"] and r["metrics"]["failed_criteria"] == ["edge_trim"], r["summary"]
    assert r["metrics"]["edge_trim"] == 0.0 and "joint limit" in r["metrics"]["arm_error"]


class PoseReadFailsInPickup(FakeSim):
    """One odometry read fails: the first one a pickup makes."""

    fail_once = True

    async def read_pose(self):
        task = asyncio.current_task()
        if self.fail_once and task is not None and "_pickup" in repr(task.get_coro()):
            self.fail_once = False
            raise ConnectionError("odometry dropped a read")
        return await super().read_pose()


def test_a_failed_read_inside_a_pickup_does_not_hold_the_mower_for_ever():
    r = run(1, sim=PoseReadFailsInPickup(has_arm=True, has_tool=True))
    m = r["metrics"]
    assert m["sim_duration_s"] < 200, m["timeline"]
    assert "stick_1" in m["pickup_failures"] and m["debris_mowed_over"] == 0
    assert r["passed"], r["summary"]


def test_a_stick_beside_the_deck_is_not_mowed_when_the_mower_drifts_a_few_centimetres():
    from kazam import geometry as G
    from kazam.mission import place_debris
    from kazam.scene import DECK_HALF_W, DECK_X
    stick = place_debris(1)[0]
    for drift in (0.0, 0.05, 0.10):                              # the mower wanders toward the stick
        pose = (stick["x"] - 1.0, -drift, 0.0)
        d = G.rect_dist_segment(pose, DECK_X, DECK_HALF_W, stick["x"], stick["y"], stick["yaw"], stick["half_len"])
        assert d > stick["rad"], (drift, d)


# The arm poses differ in the shoulder lift (j1); the shoulder pan (j0) moves with the pickup's pan correction.
POSE_BY_J1 = {28.9: "trim", 4.0: "hover", -71.4: "lift", -80.5: "over", -73.2: "drop", 0.0: "stow"}


def pose_names(moves):
    return [POSE_BY_J1.get(round(q[1], 1), "?") for q in moves]


def test_a_carried_piece_goes_up_before_it_swings_over_the_roof():
    """Swinging a stick straight from beside the body to the tray dragged it across the shell on the live machine
    and jammed the wrist. Every pickup has to lift first, swing above the roof, then lower onto the tray."""
    sim = FakeSim(has_arm=True, has_tool=True)
    r = run(1, sim=sim, actors=False)
    assert r["passed"], r["summary"]
    names = pose_names(sim.arm_moves)
    carry = ["hover", "trim", "hover", "lift", "over", "drop", "over", "stow"]
    starts = [i for i in range(len(names)) if names[i:i + len(carry)] == carry]
    assert len(starts) == 2, names                               # once for the stick, once for the stone
    assert "?" not in names, names


class CarryJams(FakeSim):
    """The first carry jams on the way up, the way a snagged stick did on the live machine. The tool must still let
    go, or the piece stays stuck on it and blocks every later arm move (and the edge never gets trimmed)."""

    jammed = False

    async def move_arm(self, joints_deg):
        if not self.jammed and self.held and round(joints_deg[1], 1) == -71.4:
            self.jammed = True
            raise TimeoutError("arm trim-arm did not reach target within 30.0s (stuck joints: j4)")
        await super().move_arm(joints_deg)

    async def release(self):
        name, jam = self.held, self.jammed and self.calls.get("release", 0) == 0
        await super().release()
        if name and jam:                                          # the jammed piece drops back beside the mower
            c, s = math.cos(self.yaw), math.sin(self.yaw)
            self.props[name]["position"] = [self.x + c * 0.64 + s * 1.30, self.y + s * 0.64 - c * 1.30, 0.02]


def test_a_carry_that_jams_still_lets_go_and_the_run_goes_on():
    sim = CarryJams(has_arm=True, has_tool=True)
    r = run(1, sim=sim)
    m = r["metrics"]
    assert sim.jammed and sim.held is None, m["timeline"]
    assert sim.calls["release"] == sim.calls["grab"] == 2, sim.calls          # every grab is let go
    assert "stick_1" in m["pickup_failures"] and "stone_1" in m["debris_collected"], m["timeline"]
    assert "stuck joints" in m["arm_error"]
    assert m["debris_mowed_over"] == 0 and m["edge_trim"] >= 0.9, m["timeline"]
