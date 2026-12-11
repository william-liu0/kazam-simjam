import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from kazam.fakeworld import FakeSim  # noqa: E402
from kazam.mission import Mission, reset_scene  # noqa: E402


def run(seed=1, **opts):
    async def go():
        sim = FakeSim()
        scene = await reset_scene(sim, seed, opts)
        return await Mission(sim, opts, scene).run()
    return asyncio.run(go())


def test_default_seed_passes():
    r = run(1)
    assert r["passed"], r["summary"]
    m = r["metrics"]
    assert m["stops_for_living"] >= 1
    assert m["debris_mowed_over"] == 0
    assert m["sim_duration_s"] < 240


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
