"""The estate scene in the mission: USD prop heights and the tall grass that is cut and grows back."""

import asyncio
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from kazam import mission as M  # noqa: E402
from kazam.fakeworld import FakeSim  # noqa: E402
from kazam.mission import Mission, make_grass, prop_rest_z, reset_scene  # noqa: E402
from kazam.scene import ACTORS, DEBRIS, EDGE_Y, MOW_X, STRIPE_Y  # noqa: E402

NO_REGROWTH = 1e9
needs_grass = pytest.mark.skipif(M.GrassField is None, reason="kazam.grass is not in this tree")


def fly(seed=1, sim=None, field=None, plan=None, **opts):
    """One mission on the fake world; returns (sim, mission, result). The arm and tool are there by default."""
    async def go():
        s = sim or FakeSim(has_arm=True, has_tool=True)
        scene = await reset_scene(s, seed, opts, grass=field)
        m = Mission(s, opts, scene)
        if plan is not None:
            m.plan = plan
        return s, m, await m.run()
    return asyncio.run(go())


def tile_z(sim, name, full=0.0):
    """Where the scene has a grass prop: props the mission never moved are still at full height."""
    p = sim.props.get(name)
    return full if p is None else p["position"][2]


def first_sink(sim, name, below=-0.05):
    return next((t for t, n, z in sim.prop_log if n == name and z < below), None)


def when(mission, text):
    """Mission time of the first timeline line containing `text`."""
    line = next(ln for ln in mission.timeline if text in ln)
    return float(line.split("s ", 1)[0])


# ---------------------------------------------------------------- prop heights

def test_usd_props_rest_at_their_own_height_and_boxes_at_half_their_size(monkeypatch):
    sim = FakeSim()
    asyncio.run(reset_scene(sim, 1))
    for a in ACTORS:
        assert sim.props[a["name"]]["position"][2] == pytest.approx(prop_rest_z(a["name"], a["size"]))
    for d in DEBRIS:
        assert sim.props[d["name"]]["position"][2] == pytest.approx(prop_rest_z(d["name"], d["size"]))
    if M.E is not None and hasattr(M.E, "ACTORS_USD") and hasattr(M.E, "OBJECT"):
        assert prop_rest_z("kid_1", [0.3, 0.38, 1.1]) == pytest.approx(M.E.ACTORS_USD["kid_1"]["rest_z"])   # feet
        assert prop_rest_z("stick_1", [0.5, 0.08, 0.025]) == pytest.approx(M.E.OBJECT["stick_1"]["rest_z"] + 0.01)
    # the older scene of boxes, or an estate that does not know the prop: the box's centre height
    assert prop_rest_z("no_such_prop", [0.3, 0.38, 1.1]) == pytest.approx(0.56)
    monkeypatch.setattr(M, "E", None)
    assert prop_rest_z("kid_1", [0.3, 0.38, 1.1]) == pytest.approx(0.56)
    assert prop_rest_z("stick_1", [0.5, 0.08, 0.025]) == pytest.approx(0.0225)
    sim = FakeSim()
    asyncio.run(reset_scene(sim, 1))
    assert sim.props["kid_1"]["position"][2] == pytest.approx(0.56)


def test_the_mission_runs_without_the_estate_modules(monkeypatch):
    monkeypatch.setattr(M, "E", None)
    monkeypatch.setattr(M, "GrassField", None)
    sim, m, r = fly(1)
    assert r["passed"], r["summary"]
    assert r["metrics"]["grass"] is False and r["metrics"]["grass_tiles_total"] == 0
    assert "mowed_0" in sim.props                       # the older scene's stripe markers are used instead


# ---------------------------------------------------------------- tall grass

@needs_grass
def test_every_tile_is_cut_by_a_full_run_and_the_metrics_say_so():
    field = make_grass()
    sim, m, r = fly(1, field=field, regrow_s=NO_REGROWTH)
    assert r["passed"], r["summary"]
    mt = r["metrics"]
    assert mt["grass"] is True and "grass_error" not in mt
    assert mt["grass_tiles_total"] == len(field.tiles) > 50
    assert mt["grass_tiles_cut"] == mt["grass_tiles_total"]
    assert mt["grass_mean_height_end"] == 0.0
    for t in field.tiles:                               # and the scene shows it: every prop is down
        assert tile_z(sim, t.name) == pytest.approx(field.cut_z), t.name


@needs_grass
def test_tiles_sink_as_the_deck_reaches_them_not_before():
    field = make_grass()
    sim, m, r = fly(1, field=field, regrow_s=NO_REGROWTH)
    stripe_done = [when(m, f"done: stripe {k}") for k in range(4)]
    stripe_start = [0.0] + [when(m, f"done: turn {k}") for k in range(3)]
    for t in field.tiles:
        if t.edge:
            continue
        k = min(range(4), key=lambda i: abs(STRIPE_Y[i] - t.y))
        sunk = first_sink(sim, t.name)
        assert sunk is not None, t.name
        assert stripe_start[k] <= sunk <= stripe_done[k] + 2.0, (t.name, k, sunk)
    # along stripe 0 (driven +x) the tiles go down in order of x
    row = sorted((t for t in field.tiles if not t.edge and abs(t.y - STRIPE_Y[0]) < 0.6), key=lambda t: t.x)
    times = [first_sink(sim, t.name) for t in row]
    assert times == sorted(times) and times[-1] - times[0] > 5.0


@needs_grass
def test_no_tile_sinks_while_the_blades_are_off():
    # the whole lawn driven with the deck up: nothing is cut
    plan = [{"kind": "drive", "a": (0.0, 0.0), "b": (13.2, 0.0), "tool": None, "name": "transit"}]
    field = make_grass()
    sim, m, r = fly(1, field=field, plan=plan, actors=False, debris=False)
    assert r["metrics"]["grass_tiles_cut"] == 0 and r["metrics"]["grass_mean_height_end"] == 1.0
    assert not [n for _, n, z in sim.prop_log if z < -0.01]
    # the deck is raised over debris the arm does not pick: the grass under that stretch stays up
    field = make_grass()
    sim, m, r = fly(1, field=field, pickup=False, regrow_s=NO_REGROWTH)
    mt = r["metrics"]
    assert mt["debris_deck_raises"] == 2 and mt["debris_mowed_over"] == 0
    standing = [t for t in field.tiles if not t.edge and t.h == 1.0]
    assert standing and mt["grass_tiles_cut"] == mt["grass_tiles_total"] - len(standing)
    spots = [(d["x"], d["y"]) for d in m.scene["debris"]]
    for t in standing:                                  # each one is near a piece of debris, and still up
        assert any(abs(t.x - x) < 1.6 and abs(t.y - y) < 1.6 for x, y in spots), (t.name, t.x, t.y)
        assert tile_z(sim, t.name) == pytest.approx(field.full_z)


@needs_grass
def test_edge_row_tiles_sink_only_on_the_trim_pass():
    field = make_grass()
    sim, m, r = fly(1, field=field, regrow_s=NO_REGROWTH)
    edge = [t for t in field.tiles if t.edge]
    assert edge and all(t.y < STRIPE_Y[-1] - 0.99 for t in edge)
    trim_start = when(m, "done: arm to trim pose")
    times = [first_sink(sim, t.name) for t in sorted(edge, key=lambda t: t.x)]
    assert all(t is not None and t >= trim_start for t in times), times
    assert times == sorted(times)                       # the trimmer works its way along +x
    # without an arm there is no trimmer: the deck cuts its four swaths and the edge row stays up
    field = make_grass()
    sim, m, r = fly(1, sim=FakeSim(), field=field, regrow_s=NO_REGROWTH)
    assert r["metrics"]["edge_trim"] == 0.0
    assert all(t.h == 1.0 for t in field.tiles if t.edge)
    assert not [n for _, n, z in sim.prop_log if n in {t.name for t in field.tiles if t.edge}]


@needs_grass
def test_cut_grass_grows_back_during_the_run():
    field = make_grass()
    sim, m, r = fly(1, field=field, regrow_s=60.0, relocate=False)      # ends right after the edge trim
    assert r["passed"], r["summary"]
    first = min((t for t in field.tiles if not t.edge), key=lambda t: (abs(t.y - STRIPE_Y[0]), t.x))
    zs = [z for _, n, z in sim.prop_log if n == first.name]
    assert zs[0] == pytest.approx(field.cut_z)          # cut first ...
    assert zs[1:] == sorted(zs[1:]) and len(zs) >= 4    # ... then raised step by step ...
    assert zs[-1] > field.full_z - 0.05                 # ... to full height (within one step), 60 s later
    assert first.h == 1.0
    assert 0.0 < r["metrics"]["grass_mean_height_end"] < 1.0
    last = max((t for t in field.tiles if t.edge), key=lambda t: t.x)     # trimmed seconds before the end
    assert tile_z(sim, last.name) < -0.1


@needs_grass
def test_reset_raises_only_the_tiles_that_are_down():
    field = make_grass()
    sim, m, r = fly(1, field=field, regrow_s=NO_REGROWTH, time_limit_s=40.0)      # stops part way: some are cut
    down = {t.name for t in field.tiles if t.h < 1.0}
    assert 0 < len(down) < len(field.tiles)
    mark = len(sim.prop_log)
    info = asyncio.run(reset_scene(sim, 1, {}, grass=field))
    moved = [n for _, n, _z in sim.prop_log[mark:] if n in field.by_name]
    assert sorted(moved) == sorted(down) and info["grass_reset"]["sent"] == len(down)
    assert all(tile_z(sim, t.name) == pytest.approx(field.full_z) for t in field.tiles)
    assert field.stats()["mean_height"] == 1.0 and field.stats()["tiles_cut_ever"] == 0
    # a second reset has nothing to move
    mark = len(sim.prop_log)
    asyncio.run(reset_scene(sim, 1, {}, grass=field))
    assert not [n for _, n, _z in sim.prop_log[mark:] if n in field.by_name]


class NoTiles(FakeSim):
    """A scene without grass props: the simulator refuses to move them."""

    async def set_prop(self, name, position, orientation_wxyz):
        if name.startswith("g"):
            raise ValueError(f"unknown prop {name!r}")
        await super().set_prop(name, position, orientation_wxyz)


@needs_grass
def test_a_scene_without_tiles_turns_the_grass_off_and_the_run_goes_on():
    sim, m, r = fly(1, sim=NoTiles(has_arm=True, has_tool=True))
    assert r["passed"], r["summary"]
    assert r["metrics"]["grass"] is False and "unknown prop" in r["metrics"]["grass_error"]
    assert len([ln for ln in m.timeline if "grass visuals off" in ln]) == 1
    assert r["metrics"]["coverage"] > 0.97              # the grading never depended on the props


@needs_grass
def test_grass_can_be_switched_off():
    sim, m, r = fly(1, grass=False)
    assert r["passed"], r["summary"]
    assert m.grass is None and r["metrics"]["grass"] is False and r["metrics"]["grass_tiles_total"] == 0
    assert not [n for n in sim.props if n.startswith("g_") or n.startswith("ge_")]


@needs_grass
def test_a_run_makes_its_own_field_when_the_scene_brings_none():
    async def go():
        s = FakeSim(has_arm=True, has_tool=True)
        await reset_scene(s, 1)
        return await Mission(s, {}, {"seed": 1, "debris": M.place_debris(1)}).run()
    r = asyncio.run(go())
    assert r["passed"] and r["metrics"]["grass_tiles_cut"] == r["metrics"]["grass_tiles_total"] > 0


def test_the_lawn_the_tiles_cover_is_the_graded_lawn():
    if M.GrassField is None:
        pytest.skip("kazam.grass is not in this tree")
    field = make_grass()
    xs = [t.x for t in field.tiles]
    ys = [t.y for t in field.tiles]
    assert MOW_X[0] < min(xs) and max(xs) < MOW_X[1]
    assert EDGE_Y < min(ys) and max(ys) < STRIPE_Y[0] + 0.99
