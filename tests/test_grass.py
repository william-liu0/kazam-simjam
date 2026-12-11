import math
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from kazam import grass, scene  # noqa: E402
from kazam.grass import GrassField  # noqa: E402

DECK = (0.60, 1.65)
HALF_W = 0.99
REGROW = 60.0


def tile_sets():
    """The fallback grid always; the estate grid too when kazam.estate provides one."""
    sets = [("fallback", grass._fallback_tiles())]
    if callable(getattr(grass._estate, "grass_tiles", None)):
        sets.append(("estate", grass._default_tiles()))
    return sets


@pytest.fixture(params=tile_sets(), ids=lambda p: p[0])
def tiles(request):
    return request.param[1]


def drive_stripe(field, k, t0=0.0, step=0.2, speed=1.0):
    """Drive stripe k end to end, cutting with the deck every `step` metres; returns (count, t_end)."""
    y = scene.STRIPE_Y[k]
    xa, xb = scene.STRIPE_X if k % 2 == 0 else scene.STRIPE_X[::-1]
    yaw = 0.0 if k % 2 == 0 else math.pi
    n_steps = int(round(abs(xb - xa) / step))
    total, t = 0, t0
    for i in range(n_steps + 1):
        x = xa + (xb - xa) * i / n_steps
        t = t0 + abs(x - xa) / speed
        total += field.cut_rect((x, y, yaw), DECK, HALF_W, t)
    return total, t


def cut_names(field):
    return {n for n, h in field.heights().items() if h < 1.0}


def by_swath(tiles, k):
    return {t["name"] for t in tiles if t["swath"] == k}


def test_fallback_grid_shape():
    tiles = grass._fallback_tiles()
    assert len(tiles) == 270
    assert len({t["name"] for t in tiles}) == 270
    edge = [t for t in tiles if t["swath"] == "edge"]
    assert len(edge) == 30 and all(t["name"].startswith("ge_") for t in edge)
    assert {t["col"] for t in tiles} == set(range(30))
    assert {t["row"] for t in tiles if t["swath"] != "edge"} == set(range(8))
    xs = sorted({t["x"] for t in tiles})
    assert xs[0] == pytest.approx(0.8) and xs[-1] == pytest.approx(12.4)
    for k in range(4):
        assert len({t["row"] for t in tiles if t["swath"] == k}) == 2
    assert edge[0]["y"] == pytest.approx(-6.81)
    assert grass.grass_z(1.0) == pytest.approx(0.0)
    assert grass.grass_z(0.0) == pytest.approx(grass._hide_z())
    assert -0.25 <= grass.grass_z(0.0) <= -0.10       # deep enough to hide every blade, shallow enough to show regrowth soon


def test_default_field_builds():
    f = GrassField()
    s = f.stats()
    assert s["tiles_total"] > 0
    assert s["tiles_cut_ever"] == 0 and s["mean_height"] == 1.0 and s["min_height"] == 1.0
    assert s["pending"] == 0
    assert f.pending(50) == []


def test_stripe0_cuts_exactly_swath0(tiles):
    f = GrassField(tiles, regrow_s=REGROW)
    n, _ = drive_stripe(f, 0)
    want = by_swath(tiles, 0)
    assert cut_names(f) == want
    assert n == len(want)
    assert len({t["col"] for t in tiles if t["name"] in want}) == len({t["col"] for t in tiles if t.get("swath") == 0})
    assert len({t["row"] for t in tiles if t["name"] in want}) == len({t["row"] for t in tiles if t.get("swath") == 0})
    assert f.stats()["tiles_cut_ever"] == len(want)


def test_each_stripe_cuts_its_swath_only(tiles):
    f = GrassField(tiles, regrow_s=0)
    seen = set()
    for k in range(4):
        before = cut_names(f)
        n, _ = drive_stripe(f, k)
        new = cut_names(f) - before
        assert new == by_swath(tiles, k), k
        assert n == len(new)
        seen |= new
    edge = {t["name"] for t in tiles if t["swath"] == "edge"}
    assert seen.isdisjoint(edge)
    assert cut_names(f) == {t["name"] for t in tiles} - edge


def test_cut_rect_ignores_edge_row(tiles):
    f = GrassField(tiles, regrow_s=0)
    # a deck rectangle laid right over the edge strip
    for x in [0.0 + 0.2 * i for i in range(67)]:
        f.cut_rect((x, -6.81, 0.0), (0.0, 0.5), 0.4, 0.0)
    assert not any(n.startswith("ge_") for n in cut_names(f))
    assert all(t["swath"] != "edge" for t in tiles if t["name"] in cut_names(f))


def test_trim_disc_cuts_edge_row_only(tiles):
    f = GrassField(tiles, regrow_s=0)
    n = 0
    x = scene.MOW_X[0]
    while x <= scene.MOW_X[1] + 1e-9:
        n += f.cut_disc(x, -6.89, scene.TRIM_RADIUS, 0.0)
        x += 0.2
    edge = {t["name"] for t in tiles if t["swath"] == "edge"}
    assert cut_names(f) == edge
    assert n == len(edge) == 30


def test_cut_disc_small_reaches_neighbours():
    tiles = grass._fallback_tiles()
    f = GrassField(tiles, regrow_s=0)
    t0 = next(t for t in tiles if t["name"] == "g_3_10")
    assert f.cut_disc(t0["x"], t0["y"], 0.05, 0.0) == 1
    assert cut_names(f) == {"g_3_10"}
    # a disc on the boundary between two columns touches both
    assert f.cut_disc(t0["x"] + 0.2, t0["y"], 0.05, 0.0) == 1
    assert cut_names(f) == {"g_3_10", "g_3_11"}


def test_recut_counts_only_tall_tiles(tiles):
    slow = 1000.0                             # a 13 s pass regrows 1.3 percent: still "cut"
    f = GrassField(tiles, regrow_s=slow)
    n1, t = drive_stripe(f, 0)
    n2, _ = drive_stripe(f, 0, t0=t)
    assert n1 == len(by_swath(tiles, 0)) and n2 == 0
    f.grow(t + 0.5 * slow)
    n3, _ = drive_stripe(f, 0, t0=t + 0.5 * slow)
    assert n3 == n1
    assert f.stats()["tiles_cut_ever"] == n1


def test_pending_respects_max_n_and_drains(tiles):
    f = GrassField(tiles, regrow_s=0)
    drive_stripe(f, 0)
    want = by_swath(tiles, 0)
    assert f.stats()["pending"] == len(want)
    got = []
    for _ in range(100):
        batch = f.pending(7)
        assert len(batch) <= 7
        if not batch:
            break
        got += batch
    assert {m[0] for m in got} == want and len(got) == len(want)
    for name, pos, yaw in got:
        assert pos[2] == pytest.approx(grass.grass_z(0.0))
        assert isinstance(yaw, float)
    assert f.pending(7) == [] and f.stats()["pending"] == 0
    assert f.pending(0) == []


def test_pending_oldest_cut_first(tiles):
    f = GrassField(tiles, regrow_s=0)
    drive_stripe(f, 0)
    moves = f.pending(1000)
    xs = [m[1][0] for m in moves]
    assert xs == sorted(xs)       # stripe 0 is driven +x, so the lowest x was cut first


def test_regrowth_reaches_full_height_in_steps(tiles):
    f = GrassField(tiles, regrow_s=REGROW)
    _, t_end = drive_stripe(f, 0, speed=1e9)      # cut everything at t ~ 0
    f.pending(1000)
    f.grow(REGROW / 2)
    hs = [h for n, h in f.heights().items() if n in by_swath(tiles, 0)]
    assert all(h == pytest.approx(0.5, abs=1e-6) for h in hs)
    assert f.stats()["mean_height"] < 1.0
    moves = f.pending(1000)
    assert len(moves) == len(by_swath(tiles, 0))
    assert all(m[1][2] == pytest.approx(grass.grass_z(0.5)) for m in moves)
    # small steps: nothing queued for a change under MOVE_EPS_Z
    f.grow(REGROW / 2 + 0.5 * REGROW * grass.MOVE_EPS_Z / abs(grass.grass_z(0.0)))
    assert f.pending(1000) == []
    n_moves = 0
    t = REGROW / 2
    while t < REGROW + 5:
        t += 0.5
        f.grow(t)
        batch = f.pending(1000)
        for name, pos, _ in batch:
            assert pos[2] <= 1e-9
        n_moves += len(batch)
    assert all(h == 1.0 for h in f.heights().values())
    assert f.stats()["mean_height"] == 1.0 and f.stats()["min_height"] == 1.0
    # the last 10 cm come back in steps of MOVE_EPS_Z, per tile (plus the final move to full height)
    steps = abs(grass.grass_z(0.0)) / 2 / grass.MOVE_EPS_Z
    assert int(steps) * len(by_swath(tiles, 0)) <= n_moves <= (int(steps) + 2) * len(by_swath(tiles, 0))
    assert f.pending(1000) == [] and f.stats()["pending"] == 0
    assert all(f.by_name[n].sent_z == pytest.approx(grass.grass_z(1.0)) for n in by_swath(tiles, 0))


def test_regrowth_exact_at_regrow_s():
    f = GrassField(grass._fallback_tiles(), regrow_s=REGROW)
    f.cut_disc(0.8, 0.5075, 0.01, 10.0)
    f.grow(10.0 + REGROW - 1e-3)
    assert f.heights()["g_0_0"] < 1.0
    f.grow(10.0 + REGROW)
    assert f.heights()["g_0_0"] == 1.0


def test_no_regrowth(tiles):
    for r in (0, -1, math.inf, 1e15):
        f = GrassField(tiles, regrow_s=r)
        drive_stripe(f, 0)
        f.grow(1e6)
        f.fast_forward(1e6)
        assert f.stats()["min_height"] == 0.0
        assert len(cut_names(f)) == len(by_swath(tiles, 0))


def test_fast_forward(tiles):
    f = GrassField(tiles, regrow_s=REGROW)
    drive_stripe(f, 0, speed=1e9)
    f.pending(1000)
    f.fast_forward(REGROW / 4)
    assert f.stats()["min_height"] == pytest.approx(0.25, abs=1e-6)
    assert len(f.pending(1000)) == len(by_swath(tiles, 0))
    f.fast_forward(REGROW)
    assert f.stats()["mean_height"] == 1.0
    assert all(m[1][2] == pytest.approx(0.0) for m in f.pending(1000))


def test_reset_queues_only_sent_tiles(tiles):
    f = GrassField(tiles, regrow_s=REGROW)
    drive_stripe(f, 0)
    sent = f.pending(10)
    assert len(sent) == 10
    f.reset()
    assert all(h == 1.0 for h in f.heights().values())
    s = f.stats()
    assert s["tiles_cut_ever"] == 0 and s["mean_height"] == 1.0 and s["pending"] == 10
    moves = f.pending(1000)
    assert {m[0] for m in moves} == {m[0] for m in sent}
    assert all(m[1][2] == pytest.approx(grass.grass_z(1.0)) for m in moves)
    assert f.pending(1000) == []
    f.reset()
    assert f.pending(1000) == []


def test_reset_queues_partially_regrown_sent_tiles():
    f = GrassField(grass._fallback_tiles(), regrow_s=100.0)
    f.cut_disc(0.8, 0.5075, 0.01, 0.0)
    f.pending(10)
    f.grow(99.0)            # z = -0.002: under the 1 cm threshold, never sent
    f.pending(10)
    f.reset()
    assert [m[0] for m in f.pending(10)] == ["g_0_0"]


def test_time_going_backwards(tiles):
    f = GrassField(tiles, regrow_s=REGROW)
    drive_stripe(f, 0, t0=100.0, speed=1e9)
    f.grow(100.0 + REGROW / 2)
    assert f.stats()["min_height"] == pytest.approx(0.5, abs=1e-6)
    f.grow(0.0)                               # a new run starts its clock at 0: heights kept
    assert f.stats()["min_height"] == pytest.approx(0.5, abs=1e-6)
    f.grow(REGROW / 4)
    assert f.stats()["min_height"] == pytest.approx(0.75, abs=1e-6)
    n, _ = drive_stripe(f, 1, t0=0.0)         # cutting on the new clock works
    assert n == len(by_swath(tiles, 1))
    f.grow(REGROW / 2)
    assert all(f.heights()[nm] == 1.0 for nm in by_swath(tiles, 0))
    moves = f.pending(10000)
    assert {m[0] for m in moves} == by_swath(tiles, 0) | by_swath(tiles, 1)


def test_backwards_clock_in_cut_and_disc():
    f = GrassField(grass._fallback_tiles(), regrow_s=REGROW)
    f.cut_disc(0.8, 0.5075, 0.01, 50.0)
    f.grow(80.0)
    assert f.heights()["g_0_0"] == pytest.approx(0.5)
    assert f.cut_disc(1.2, 0.5075, 0.01, 0.0) == 1    # new clock through a cut
    f.grow(30.0)
    assert f.heights()["g_0_0"] == 1.0
    assert f.heights()["g_0_1"] == pytest.approx(0.5)


def test_cut_rect_is_fast():
    f = GrassField(grass._fallback_tiles(), regrow_s=REGROW)
    t0 = time.perf_counter()
    for _ in range(5):
        for k in range(4):
            drive_stripe(f, k)
    assert time.perf_counter() - t0 < 1.0     # 5 x 4 x 67 calls
