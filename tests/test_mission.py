import asyncio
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
