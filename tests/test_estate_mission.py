"""The estate scene in the mission: USD prop heights and the tall grass that is cut and grows back."""

import asyncio
import math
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
        s.t0 = s.t                                      # mission time starts here; the fake logs its own clock
        return s, m, await m.run()
    return asyncio.run(go())


def tile_z(sim, name, full=0.0):
    """Where the scene has a grass prop: props the mission never moved are still at full height."""
    p = sim.props.get(name)
    return full if p is None else p["position"][2]


def first_sink(sim, name, below=-0.05):
    """Mission time at which a grass prop first went down."""
    return next((t - sim.t0 for t, n, z in sim.prop_log if n == name and z < below), None)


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
        assert stripe_start[k] <= sunk <= stripe_done[k] + 1.0, (t.name, k, sunk)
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


# ---------------------------------------------------------------- the soccer ball and the emergency stop

def watch(seed=1, sim=None, **opts):
    """A mission with every tick's state recorded: returns (sim, mission, result, states)."""
    states = []

    async def go():
        s = sim or FakeSim(has_arm=True, has_tool=True)
        scene = await reset_scene(s, seed, opts)
        m = Mission(s, opts, scene, observer=lambda st: states.append(dict(st)))
        s.t0 = s.t
        return s, m, await m.run()
    s, m, r = asyncio.run(go())
    return s, m, r, states


needs_ball = pytest.mark.skipif(M.H is None or M.AP is None, reason="kazam.hazard / kazam.armposes are not in this tree")


@needs_ball
def test_the_ball_sets_off_an_emergency_stop_and_the_arm_sets_it_aside():
    sim, m, r, states = watch(1)
    assert r["passed"], r["summary"]
    mt = r["metrics"]
    assert mt["emergency_stops"] == 1 and mt["objects_cleared"] == ["ball_1"] and mt["objects_struck"] == []
    assert mt["estop_gap_m"] > 0.5 and mt["estop_distance_m"] < 0.6
    assert mt["min_object_gap_moving_m"] >= 0.05        # the body never came closer than this to the ball
    # the order of events
    lines = "\n".join(m.timeline)
    for a, b in (("rolls onto the lawn", "EMERGENCY STOP"), ("EMERGENCY STOP", "standing still"),
                 ("standing still", "lifted ball_1"), ("lifted ball_1", "done: reverse to the stripe"),
                 ("done: reverse to the stripe", "ball_1 set aside"), ("ball_1 set aside", "done: stripe 1")):
        assert lines.index(a) < lines.index(b), (a, b)
    # blades off from the tick of the stop until the stripe is taken up again
    t_stop, t_aside = when(m, "EMERGENCY STOP"), when(m, "ball_1 set aside")
    during = [st for st in states if t_stop <= st["t"] <= t_aside]
    assert during and not any(st["blades_on"] for st in during)
    assert any(st["blades_on"] for st in states if st["t"] > t_aside + 2.0)
    # it ends up on the side already mowed (stripe 0's swath), clear of the deck on stripe 1 and of the later ones
    bx, by = mt["ball_final"]
    assert STRIPE_Y[1] + 1.08 + 0.11 < by < STRIPE_Y[0] + 0.99 and MOW_X[0] - 1 < bx < MOW_X[1] + 2
    assert sim.props["ball_1"]["position"][2] == pytest.approx(M.make_ball(1).radius)
    # the mower took the stripe up again where it had stopped: all of it is mowed
    assert mt["coverage"] > 0.97 and "hazard" not in mt["failed_criteria"]


@needs_ball
def test_the_ball_is_moved_tick_by_tick_while_it_rolls_and_left_alone_afterwards():
    sim, m, r, states = watch(1)
    ball = M.make_ball(1)
    moves = [(t - sim.t0, z) for t, n, z in sim.prop_log if n == "ball_1" and t >= sim.t0]
    kick, rest = when(m, "rolls onto the lawn"), when(m, "ball_1 lies at")
    rolling = [t for t, _ in moves if kick - 0.01 <= t <= rest + 0.01]
    assert len(rolling) >= 10 and all(z == pytest.approx(ball.radius) for _, z in moves)
    assert not [t for t, _ in moves if t > rest + 0.01]  # the arm, not a teleport, moves it from then on
    assert 0.5 < rest - kick < 4.0


@needs_ball
def test_emergency_braking_is_harder_than_an_ordinary_stop():
    sim = FakeSim()
    m = Mission(sim, {}, {"seed": 1, "debris": []})
    m.v_cmd, m.w_cmd = 1.2, 0.5
    m._ramp(0.0, 0.0, 0.125)
    soft = m.v_cmd
    m.v_cmd, m.w_cmd = 1.2, 0.5
    m._ramp(0.0, 0.0, 0.125, hard=True)
    assert soft == pytest.approx(1.2 - 2.5 * 0.125) and m.v_cmd == pytest.approx(1.2 - 8.0 * 0.125)
    assert m.w_cmd == 0.0
    # in a run: standing within 0.3 s of the trigger, from whatever speed it had
    sim, m, r, states = watch(1, estop_range_m=1.0)      # a late trigger: the mower is at full speed by then
    t_stop = when(m, "EMERGENCY STOP")
    before = [st for st in states if st["t"] < t_stop][-1]
    assert before["speed"] > 1.0
    assert max(st["speed"] for st in states if t_stop + 0.8 <= st["t"] <= t_stop + 1.3) < 0.05
    # an ordinary stop from 1.2 m/s takes 0.29 m of braking alone; this one is shorter, lag and all
    assert r["metrics"]["estop_distance_m"] < 0.28 and r["passed"], r["summary"]


@needs_ball
def test_without_the_ball_option_the_ball_stays_parked():
    sim, m, r, states = watch(1, ball=False)
    assert r["passed"], r["summary"]
    mt = r["metrics"]
    assert mt["emergency_stops"] == 0 and mt["ball"] == "no ball" and mt["ball_final"] is None
    park = M.make_ball(1).park
    assert sim.props["ball_1"]["position"][:2] == pytest.approx(list(park))
    assert len([1 for _, n, _z in sim.prop_log if n == "ball_1"]) == 1          # placed once, by the reset


@needs_ball
def test_a_blind_mower_runs_into_the_ball_and_fails_on_hazard():
    sim, m, r, states = watch(1, perception=False, actors=False, debris=False)
    assert not r["passed"] and r["metrics"]["failed_criteria"] == ["hazard"], r["summary"]
    assert r["summary"].startswith("FAIL: hazard: the mower ran into ball_1")
    assert r["metrics"]["objects_struck"] == ["ball_1"] and r["metrics"]["emergency_stops"] == 0
    # with the children and the dog about, safety is named first, and hazard is still among the failures
    sim, m, r, states = watch(1, perception=False)
    assert r["summary"].startswith("FAIL: safety") and "hazard" in r["metrics"]["failed_criteria"]
    sim, m, r, states = watch(1, sensor_range_m=1.0)
    assert "hazard" in r["metrics"]["failed_criteria"] and "safety" in r["metrics"]["failed_criteria"]


@needs_ball
def test_braking_too_late_hits_the_ball():
    for seed in (1, 2, 3):
        sim, m, r, states = watch(seed, estop_range_m=0.1)
        assert not r["passed"] and r["summary"].startswith("FAIL: hazard: the mower ran into ball_1"), r["summary"]
        assert r["metrics"]["objects_struck"] == ["ball_1"] and r["metrics"]["objects_cleared"] == []


@needs_ball
def test_standing_too_close_to_turn_the_mower_backs_off_first():
    backed = 0
    for rng in (0.35, 0.4, 0.45, 0.5):                  # late triggers: it stands a few decimetres short
        sim, m, r, states = watch(1, estop_range_m=rng)
        lines = "\n".join(m.timeline)
        if "too close to turn: backing off" not in lines:
            continue
        backed += 1
        assert r["passed"], (rng, r["summary"])
        assert lines.index("backing off") < lines.index("lifted ball_1")
        assert r["metrics"]["estop_gap_m"] < 0.5 and r["metrics"]["objects_struck"] == []
        assert r["metrics"]["min_object_gap_moving_m"] >= 0.05
    assert backed


@needs_ball
def test_without_an_arm_the_mower_stops_for_the_ball_and_the_run_ends_there():
    sim, m, r, states = watch(1, sim=FakeSim())
    mt = r["metrics"]
    assert not r["passed"] and mt["failed_criteria"][0] == "hazard", r["summary"]
    assert r["summary"].startswith("FAIL: hazard: could not clear ball_1 off the stripe: the mower has no arm")
    assert mt["objects_struck"] == [] and mt["emergency_stops"] == 1
    assert mt["sim_duration_s"] < 60 and sim.cmd == (0.0, 0.0)
    # it stood still from the stop to the end of the run
    t_stop = when(m, "standing still")
    assert max(st["speed"] for st in states if st["t"] > t_stop + 0.3) < 0.05


@needs_ball
def test_a_ball_the_tool_cannot_hold_fails_on_hazard_without_being_run_over():
    sim, m, r, states = watch(1, sim=FakeSim(has_arm=True, has_tool=True, no_grab={"ball_1"}))
    mt = r["metrics"]
    assert not r["passed"] and r["summary"].startswith("FAIL: hazard: could not pick ball_1 up"), r["summary"]
    assert mt["objects_struck"] == [] and mt["objects_cleared"] == []
    assert sim.props["ball_1"]["position"][:2] == pytest.approx(list(M.make_ball(1).rest_xy), abs=1e-6)
    # the stick already lies on the roof tray, so the arm does not fold onto it: it rests raised over the roof
    from kazam import armposes
    assert sim.joints == pytest.approx([float(j) for j in armposes.roof_transit()])


class TipHigherThanThought(FakeSim):
    """The real tool tip is 12 cm higher than the kinematics say: the first reach stops too far above the ball."""

    def _tip_base(self):
        x, y, z = super()._tip_base()
        return x, y, z + 0.12


@needs_ball
def test_the_arm_tries_the_ball_again_from_another_height():
    sim, m, r, states = watch(1, sim=TipHigherThanThought(has_arm=True, has_tool=True), debris=False)
    assert r["passed"], r["summary"]
    assert sim.calls["grab"] == 3 and "on try 3" in "\n".join(m.timeline)
    assert r["metrics"]["objects_cleared"] == ["ball_1"]
    # set down from where it hung, not dropped from the height the kinematics believed in
    assert sim.props["ball_1"]["position"][2] == pytest.approx(0.11)


@needs_ball
def test_the_child_on_the_same_stripe_steps_out_after_the_ball_is_cleared():
    sim, m, r, states = watch(1)
    assert when(m, "ball_1 set aside") < when(m, "stop: kid_1") < when(m, "done: stripe 1")
    assert r["metrics"]["stops_for_living"] == 3


@needs_ball
def test_ball_seeds_pass():
    for seed in (2, 3, 7):
        sim, m, r, states = watch(seed)
        assert r["passed"], (seed, r["summary"])
        assert r["metrics"]["objects_cleared"] == ["ball_1"] and r["metrics"]["emergency_stops"] == 1, seed


# ---------------------------------------------------------------- the plan runner

def test_tasks_run_while_the_mission_ticks_and_segments_can_be_put_in_front():
    order = []

    async def go():
        sim = FakeSim(has_arm=True, has_tool=True)
        opts = {"actors": False, "debris": False, "ball": False, "grass": False}
        scene = await reset_scene(sim, 1, opts)
        m = Mission(sim, opts, scene)

        async def job():
            order.append(("job starts", m.t, sim.x))
            await sim.move_arm([-60.0, 0.0, 170.0, 60.0, 0.0, 0.0])       # two seconds of simulated time
            order.append(("job ends", m.t, sim.x))

        m.plan = [{"kind": "drive", "a": (0.0, 0.0), "b": (2.0, 0.0), "tool": None, "name": "second"}]
        m.insert_segments([{"kind": "drive", "a": (0.0, 0.0), "b": (1.0, 0.0), "tool": None, "name": "first"},
                           {"kind": "task", "run": job, "name": "the job"}])
        r = await m.run()
        return sim, m, r
    sim, m, r = asyncio.run(go())
    assert [ln.split("s ", 1)[1] for ln in m.timeline] == ["done: first", "the job", "done: the job", "done: second"]
    (_, t0, x0), (_, t1, x1) = order
    assert t1 - t0 == pytest.approx(2.0, abs=0.3) and abs(x1 - x0) < 0.05 and 0.8 < x0 < 1.2
    assert sim.x == pytest.approx(2.0, abs=0.15)


def test_reverse_segments_drive_backward_holding_the_heading():
    async def go():
        sim = FakeSim()
        opts = {"actors": False, "debris": False, "ball": False, "grass": False}
        scene = await reset_scene(sim, 1, opts)
        yaws = []
        m = Mission(sim, opts, scene, observer=lambda st: yaws.append(st["yaw"]))
        m.plan = [{"kind": "drive", "a": (0.0, 0.0), "b": (-3.0, 0.4), "tool": None, "reverse": True, "tol": 0.05,
                   "name": "back up"}]
        await m.run()
        return sim, yaws
    sim, yaws = asyncio.run(go())
    assert math.hypot(sim.x + 3.0, sim.y - 0.4) < 0.08
    want = math.atan2(-0.4, 3.0)                       # nose pointing from b back to a
    assert abs(sim.yaw - want) < math.radians(4) and max(abs(y) for y in yaws) < math.radians(25)


# ---------------------------------------------------------------- the tray and the woods

class Tracer(FakeSim):
    """Remembers where the tool let go of what (base axes), and what each pad was doing."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.drops = []

    async def release(self):
        name = self.held
        bx, by, bz = self._tip_base()
        await super().release()
        if name:
            self.drops.append((name, round(bx, 3), round(by, 3), round(bz, 3), self.x, self.y))


needs_woods = pytest.mark.skipif(M.R is None or M.AP is None, reason="kazam.relocate / kazam.armposes are not in this tree")


@needs_woods
def test_debris_rides_in_its_own_tray_slot_and_is_unloaded_at_the_woods():
    from kazam import relocate as R
    sim = Tracer(has_arm=True, has_tool=True)
    sim, m, r, states = watch(1, sim=sim)
    assert r["passed"], r["summary"]
    mt = r["metrics"]
    assert sorted(mt["relocated_to_woods"]) == ["stick_1", "stone_1"] and mt["debris_on_tray"] == []
    assert sorted(mt["debris_collected"]) == ["stick_1", "stone_1"] and mt["debris_fell_off_tray"] == []
    onto_roof = [d for d in sim.drops if d[0] != "ball_1" and abs(d[2]) < 1.0]
    slots = R.tray_slots_default()
    assert [d[0] for d in onto_roof] == ["stick_1", "stone_1"]
    assert (onto_roof[0][1], onto_roof[0][2]) == pytest.approx(slots[0], abs=0.01)
    assert (onto_roof[1][1], onto_roof[1][2]) == pytest.approx(slots[1], abs=0.01)
    # both end up on the woods floor, apart from each other, set down from a few centimetres up
    ends = {n: sim.props[n]["position"] for n in ("stick_1", "stone_1")}
    assert all(R.in_woods(p[0], p[1]) and p[2] < 0.2 for p in ends.values()), ends
    assert math.hypot(ends["stick_1"][0] - ends["stone_1"][0], ends["stick_1"][1] - ends["stone_1"][1]) > 0.2
    in_woods = [d for d in sim.drops if d[0] != "ball_1" and abs(d[2]) > 1.0]
    assert len(in_woods) == 2 and all(d[3] < 0.3 for d in in_woods)
    # the trip comes after the edge trim, and the arm is stowed at the end
    assert when(m, "done: edge trim") < when(m, "done: drive to the woods") < when(m, "laid in the woods")
    assert sim.joints == pytest.approx([-60.0, 0.0, 170.0, 60.0, 0.0, 0.0])
    assert mt["geofence_excursions"] == 0


@needs_woods
def test_relocate_false_keeps_the_debris_on_the_tray():
    sim, m, r, states = watch(1, relocate=False)
    assert r["passed"], r["summary"]
    mt = r["metrics"]
    assert mt["relocated_to_woods"] == [] and sorted(mt["debris_on_tray"]) == ["stick_1", "stone_1"]
    assert not [ln for ln in m.timeline if "woods" in ln]
    assert all(sim.props[n]["position"][2] > 0.8 for n in ("stick_1", "stone_1"))


class MissesTheWoods(FakeSim):
    """At the woods the tool lets go too early: the piece lands on the lawn behind the mower."""

    async def release(self):
        name, at_woods = self.held, self.x > 14.0
        await super().release()
        if name and at_woods:
            self.props[name]["position"] = [12.0, -3.0, 0.03]


@needs_woods
def test_a_piece_set_down_outside_the_woods_fails_the_debris_criterion():
    sim, m, r, states = watch(1, sim=MissesTheWoods(has_arm=True, has_tool=True))
    mt = r["metrics"]
    assert not r["passed"] and mt["failed_criteria"] == ["debris"], r["summary"]
    assert r["summary"].startswith("FAIL: debris was set down outside the woods")
    assert sorted(mt["debris_misplaced"]) == ["stick_1", "stone_1"] and mt["relocated_to_woods"] == []


@needs_woods
def test_roof_pads_hold_the_pieces_while_the_mower_drives():
    # a roof the pieces slide off whenever the mower turns, unless a pad holds them
    sim, m, r, states = watch(1, sim=FakeSim(has_arm=True, has_tool=True, clamps=3, roof_slips=True))
    assert r["passed"], r["summary"]
    assert sim.slid_off == [] and sorted(r["metrics"]["relocated_to_woods"]) == ["stick_1", "stone_1"]
    assert sim.calls["clamp"] == 2 and sim.calls["unclamp"] == 2 and sim.clamped == {}
    assert len([ln for ln in m.timeline if "tray pad" in ln and "holds" in ln]) == 2
    # the same roof without pads: the pieces are lost and the run says so
    sim, m, r, states = watch(1, sim=FakeSim(has_arm=True, has_tool=True, roof_slips=True))
    assert not r["passed"] and "debris" in r["metrics"]["failed_criteria"]
    assert "fell off the roof tray" in "\n".join(m.timeline) and sim.slid_off


def test_a_reset_raises_the_grass_in_one_call_when_the_simulator_can_park_props():
    if M.GrassField is None:
        pytest.skip("kazam.grass is not in this tree")
    field = make_grass()
    sim, m, r = fly(1, field=field, regrow_s=NO_REGROWTH, time_limit_s=40.0)
    down = [t.name for t in field.tiles if t.h < 1.0]
    calls = dict(sim.calls)
    asyncio.run(reset_scene(sim, 1, {}, grass=field))
    assert sim.calls["park_props"] == calls.get("park_props", 0) + 1 and len(down) > 5
    assert all(tile_z(sim, n) == pytest.approx(field.full_z) for n in down)


# ---------------------------------------------------------------- the service

def test_the_service_keeps_the_grass_between_runs_and_can_grow_it():
    pytest.importorskip("viam")
    if M.GrassField is None:
        pytest.skip("kazam.grass is not in this tree")
    import models.simjam_test as st

    async def main():
        svc = st.SimJamTest.__new__(st.SimJamTest)
        svc.lock = asyncio.Lock()
        svc.cfg = {**st.DEFAULTS, "vla": dict(st.DEFAULT_VLA)}
        sim = svc.sim = FakeSim(has_arm=True, has_tool=True)
        svc.vla = st.VlaRunner(svc.cfg["vla"], {})
        svc.needs_reset, svc.mission, svc.last_result, svc.last_reset = True, None, None, None
        svc.background, svc.starting = None, False
        assert (await svc.do_command({"command": "grow", "seconds": 10}))["grown"] is False     # nothing yet
        r = await svc.do_command({"command": "reset"})
        total = len(svc.grass.tiles)
        assert r["grass_tiles_raised"] == total           # a new service puts every tile back once
        # watch a run from outside: the status shows the grass going down and the ball episode
        assert (await svc.do_command({"command": "run", "wait": False}))["started"] is True
        seen = []
        while not svc.background.done():
            s = await svc.do_command({"command": "status"})
            if s.get("running") and s.get("progress"):
                seen.append((s["progress"]["grass_cut"], s["progress"]["hazard"]))
            await asyncio.sleep(0)
        r = await svc.background
        assert r["passed"], r["summary"]
        cuts = [c for c, _ in seen]
        assert cuts == sorted(cuts) and cuts[0] < 0.1 and cuts[-1] > 0.9
        phases = {h for _, h in seen}
        assert {"waiting", "emergency stop: standing", "arm is moving ball_1", "ball_1 cleared"} <= phases, phases
        mean = r["metrics"]["grass_mean_height_end"]      # the first stripes are part grown again by the end
        assert 0.05 < mean < 0.9
        # the grass grows back on command, without a run
        g = await svc.do_command({"command": "grow", "seconds": 60})
        assert g["grown"] and mean + 0.1 < g["mean_height"] < 1.0 and g["tiles_moved"] > 0
        g = await svc.do_command({"command": "grow", "seconds": 400})
        assert g["mean_height"] == 1.0 and g["min_height"] == 1.0
        assert all(tile_z(sim, t.name) == pytest.approx(svc.grass.full_z) for t in svc.grass.tiles)
        # and after another run, a reset raises exactly what that run cut
        r = await svc.do_command({"command": "run", "time_limit_s": 30, "regrow_s": 1e9})
        down = sum(1 for t in svc.grass.tiles if t.h < 1.0)
        assert 0 < down < total
        assert (await svc.do_command({"command": "reset"}))["grass_tiles_raised"] == down
        opts = (await svc.do_command({"command": "list_scenarios"}))["options"]
        assert {"grass", "regrow_s", "ball", "relocate", "estop_range_m"} <= set(opts)
        return sim
    asyncio.run(main())


# ---------------------------------------------------------------- robustness

class UnloadJams(FakeSim):
    """At the woods, the first arm move with a piece on the tool fails (a planning timeout)."""

    failed = None

    async def move_arm(self, joints_deg):
        if self.held and self.x > 14.0 and self.failed is None:
            self.failed = self.held
            self._count("move_arm")
            raise RuntimeError("arm move timed out")
        await super().move_arm(joints_deg)


@needs_woods
def test_a_failed_move_while_unloading_one_piece_does_not_skip_the_next():
    sim, m, r, states = watch(1, sim=UnloadJams(has_arm=True, has_tool=True))
    mt = r["metrics"]
    first = sim.failed
    assert first in ("stick_1", "stone_1"), m.timeline
    other = ({"stick_1", "stone_1"} - {first}).pop()
    assert other in mt["relocated_to_woods"] and first not in mt["relocated_to_woods"], m.timeline
    assert "RuntimeError: arm move timed out" in mt["arm_error"]
    assert any(f"arm error while unloading {first}" in ln for ln in m.timeline)
    assert sim.held is None                             # the tool let go of the piece it jammed with


class OneTileRefused(FakeSim):
    """The simulator refuses the 10th grass-tile move of the run."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.tile_moves = 0
        self.armed = False

    async def set_prop(self, name, position, orientation_wxyz):
        if self.armed and name.startswith("g"):
            self.tile_moves += 1
            if self.tile_moves == 10:
                raise RuntimeError("set_prop_pose failed")
        await super().set_prop(name, position, orientation_wxyz)


@needs_grass
def test_after_a_failed_tile_move_the_next_reset_puts_every_tile_back():
    field = make_grass()
    sim = OneTileRefused(has_arm=True, has_tool=True)
    asyncio.run(reset_scene(sim, 1, {}, grass=field))
    sim.armed = True

    async def go():
        m = Mission(sim, {"regrow_s": NO_REGROWTH, "time_limit_s": 60.0}, {"seed": 1, "debris": M.place_debris(1),
                                                                          "grass": field})
        return m, await m.run()
    m, r = asyncio.run(go())
    assert "set_prop_pose failed" in r["metrics"]["grass_error"]
    sim.armed = False
    info = asyncio.run(reset_scene(sim, 1, {}, grass=field))
    assert info["grass_reset"]["sent"] == len(field.tiles)      # not only the ones the field believed were down
    assert all(tile_z(sim, t.name) == pytest.approx(field.full_z) for t in field.tiles)


def test_flush_grass_requeues_every_tile_after_a_failure():
    class Field:
        resent = 0

        def pending(self, n):
            return [("g_0_0", [0.0, 0.0, -0.2], 0.0)]

        def resend_all(self):
            self.resent += 1

    class Refuses:
        async def set_prop(self, *a):
            raise RuntimeError("no such prop")

    f = Field()
    out = asyncio.run(M.flush_grass(Refuses(), f))
    assert "no such prop" in out["error"] and f.resent == 1


class FrozenClock(FakeSim):
    """From t = 20 s the simulator stands still: pose and sim_time_s stop changing, the wall clock goes on."""

    async def read_pose(self):
        pose = await super().read_pose()
        if self.t - getattr(self, "t0", 0.0) < 20.0:
            self.frozen = pose
            return pose
        return self.frozen


class SlowClock(FakeSim):
    """The simulator runs at a quarter of real time: four wall-clock seconds per simulated second."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.wall = 0.0

    def now(self):
        return self.wall

    async def sleep(self, s):
        self.wall += max(0.0, s)
        await super().sleep(s / 4.0)


def test_a_simulator_that_stops_advancing_ends_the_run():
    sim, m, r, states = watch(1, sim=FrozenClock(has_arm=True, has_tool=True))
    assert not r["passed"] and r["summary"].startswith("FAIL: the simulator stopped advancing"), r["summary"]
    assert r["metrics"]["failed_criteria"][0] == "stopped"
    assert 75.0 <= sim.t - sim.t0 < 90.0                 # a minute after the clock froze, not later
    assert m.t == pytest.approx(20.0, abs=0.2)


def test_a_slow_simulator_is_not_a_stalled_one():
    sim, m, r, states = watch(1, sim=SlowClock(has_arm=True, has_tool=True), time_limit_s=30.0)
    assert "stopped" not in r["metrics"]["failed_criteria"], r["summary"]
    assert r["summary"].startswith("FAIL: did not finish within 30 s"), r["summary"]
    assert sim.wall > 100.0                              # well over the stall window in wall-clock time
    assert r["metrics"]["real_time_factor"] == pytest.approx(0.25, abs=0.02)


class ShadersCompiling(FakeSim):
    """Just after an Isaac restart: the first calls time out."""

    def __init__(self, *a, resets_failing=2, prop_failures=1, error=None, **k):
        super().__init__(*a, **k)
        self.resets_failing, self.prop_failures = resets_failing, prop_failures
        self.error = error or (lambda: TimeoutError("timed out"))

    async def world_reset(self):
        if self.resets_failing > 0:
            self.resets_failing -= 1
            self._count("world_reset_failed")
            raise self.error()
        await super().world_reset()

    async def set_prop(self, name, position, orientation_wxyz):
        if name == "kid_1" and self.prop_failures > 0:
            self.prop_failures -= 1
            raise RuntimeError("GRPCError: Status.DEADLINE_EXCEEDED: Deadline exceeded")
        await super().set_prop(name, position, orientation_wxyz)


def test_reset_retries_calls_that_time_out_after_a_restart():
    sim = ShadersCompiling()
    info = asyncio.run(reset_scene(sim, 1, {}))
    assert sim.calls["world_reset_failed"] == 2 and sim.calls["world_reset"] == 1
    assert "kid_1" in sim.props and info["seed"] == 1
    assert sim.t >= 3 * M.RETRY_PAUSE_S                 # three pauses: two resets and one prop move
    # any other error raises at once
    sim = ShadersCompiling(error=lambda: ValueError("no world"))
    with pytest.raises(ValueError):
        asyncio.run(reset_scene(sim, 1, {}))
    assert sim.calls["world_reset_failed"] == 1 and sim.t < 1.0
    # and a simulator that never answers gives up after the retry window
    sim = ShadersCompiling(resets_failing=10 ** 6)
    with pytest.raises(TimeoutError):
        asyncio.run(reset_scene(sim, 1, {}))
    assert M.RETRY_WINDOW_S - M.RETRY_PAUSE_S <= sim.t <= M.RETRY_WINDOW_S + 0.01


class StopWhileHolding(FakeSim):
    """The operator stops the run during the n-th arm move made with the ball on the tool."""

    def __init__(self, *a, nth=1, **k):
        super().__init__(*a, **k)
        self.nth, self.held_moves, self.mission = nth, 0, None

    async def move_arm(self, joints_deg):
        if self.held == "ball_1" and self.mission is not None:
            self.held_moves += 1
            if self.held_moves == self.nth:
                self.mission.abort("stopped by the operator")
        await super().move_arm(joints_deg)


@needs_ball
@pytest.mark.parametrize("nth,where", [(1, "picking up ball_1"), (2, "setting ball_1 aside")])
def test_a_stop_while_the_arm_holds_the_ball_lets_go_of_it(nth, where):
    async def go():
        s = StopWhileHolding(has_arm=True, has_tool=True, nth=nth)
        scene = await reset_scene(s, 1, {"debris": False})
        m = s.mission = Mission(s, {"debris": False}, scene)
        return s, m, await m.run()
    sim, m, r = asyncio.run(go())
    assert r["summary"].startswith("FAIL: stopped by the operator"), r["summary"]
    assert m._arm_label == where, m.timeline
    assert sim.held is None and "let go of ball_1" in "\n".join(m.timeline)


@needs_ball
def test_a_ball_that_comes_to_rest_clear_of_the_path_counts_as_cleared():
    sim = FakeSim(has_arm=True, has_tool=True)
    m = Mission(sim, {}, {"seed": 1, "debris": []})
    seg = {"kind": "drive", "tool": "deck", "stripe": m.ball.stripe, "a": (0, 0), "b": (10, 0)}
    assert m._actor_stripe(seg) is None                  # the child waits while the ball is to be dealt with
    pose, xy = (0.0, 0.0, 0.0), (3.0, 6.0)               # far to the side of the path
    m.hz.update({"state": "resting", "xy": xy})
    m.estop = {"name": "ball_1", "state": "standing", "t": 0.0, "t_stand": 0.0, "pose": pose, "xy": xy,
               "still_since": 0.0, "clear_since": None}
    held = []
    for k in range(8):
        m.t = 2.0 + 0.25 * k
        held.append(m._estop_policy(pose, {"ball_1": xy}, seg))
    assert held[0] and not held[-1] and m.estop is None
    assert m.hz["cleared"] and m._actor_stripe(seg) == m.ball.stripe
    assert "came to rest clear of the path" in "\n".join(m.timeline)


def test_the_result_reports_the_real_time_factor_and_where_the_arm_rests():
    sim, m, r = fly(1, ball=False, grass=False)
    assert r["metrics"]["real_time_factor"] == pytest.approx(1.0, abs=0.01)
    assert r["metrics"]["arm_rest"] == "folded"
    if M.R is not None and M.AP is not None:
        sim, m, r = fly(1, ball=False, grass=False, relocate=False)
        assert r["passed"] and r["metrics"]["debris_on_tray"] and r["metrics"]["arm_rest"] == "raised"
    sim, m, r = fly(1, sim=FakeSim(report_sim_time=False), ball=False, grass=False, debris=False)
    assert r["metrics"]["real_time_factor"] is None and r["metrics"]["arm_rest"] is None


class SlowReset(FakeSim):
    async def world_reset(self):
        await super().world_reset()
        await asyncio.sleep(0.05)                        # long enough for a stop to arrive meanwhile


def test_a_stop_sent_while_the_scene_resets_ends_the_run_before_the_mission():
    pytest.importorskip("viam")
    import models.simjam_test as st

    async def main():
        svc = st.SimJamTest.__new__(st.SimJamTest)
        svc.lock = asyncio.Lock()
        svc.cfg = {**st.DEFAULTS, "vla": dict(st.DEFAULT_VLA)}
        sim = svc.sim = SlowReset(has_arm=True, has_tool=True)
        svc.vla = st.VlaRunner(svc.cfg["vla"], {})
        svc.needs_reset, svc.mission, svc.last_result, svc.last_reset = True, None, None, None
        svc.background, svc.starting = None, False
        assert (await svc.do_command({"command": "run", "wait": False}))["started"] is True
        while not sim.calls.get("world_reset"):
            await asyncio.sleep(0)
        assert (await svc.do_command({"command": "status"}))["phase"] == "resetting the scene"
        assert (await svc.do_command({"command": "stop"}))["stopping"] is True
        r = await svc.background
        assert r["passed"] is False and r["summary"] == "FAIL: stopped by the operator before the mission started"
        assert r["metrics"]["failed_criteria"] == ["stopped"] and "run_time_s" in r["metrics"]
        assert not sim.calls.get("drive")                # the mission never drove
        assert (await svc.do_command({"command": "status"}))["summary"] == r["summary"]
        # the next run is not affected by the old stop
        r = await svc.do_command({"command": "run", "time_limit_s": 5})
        assert "stopped by the operator" not in r["summary"] and sim.calls.get("drive")
    asyncio.run(main())
