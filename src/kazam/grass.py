"""The tall grass over the work lawn: a grid of small usd props the mission sinks when cut and raises as it regrows.

Each tile has a height fraction (1 = full height, 0 = freshly cut). A cut tile rises linearly back to full
height `regrow_s` seconds after it was cut. The live scene only changes when the mission sends a prop move,
so the field remembers the z it last sent for every tile and `pending()` hands out the most urgent moves.

Tile dicts come from kazam.estate.grass_tiles() (name, x, y, yaw, file, swath (0..3 or "edge"), row, col).
If kazam.estate is not importable, the same grid is built here from kazam.scene.
"""

import bisect
import math
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple

from kazam import scene
from kazam.geometry import to_local, to_world

try:  # the single source of truth for the estate scene, when it exists
    from kazam import estate as _estate
except Exception:  # pragma: no cover - depends on what else is in the tree
    _estate = None

# ---- fallback grid, used only when kazam.estate is missing or lacks a name ----
FALLBACK_COLS = 30
FALLBACK_ROWS_PER_SWATH = 2
FALLBACK_HIDE_Z = -0.20
FALLBACK_REGROW_S = 120.0
FALLBACK_FILE = "grass_tile.usda"

CUT_EPS = 0.05          # a tile counts as newly cut only if it stood above 5 percent height
MOVE_EPS_Z = 0.04       # a regrowth step is worth sending once z moved by at least 4 cm: the simulator applies
                        # about 15 prop moves a second in all, so 60 regrowing blocks must not ask for more
_TOL = 1e-9


def _swath_edges() -> List[float]:
    """y of the swath boundaries, from the far side (+y) toward the sidewalk: 0.99, -0.94, -2.82, -4.70, -6.63."""
    ys = scene.STRIPE_Y
    edges = [ys[0] + scene.DECK_HALF_W]
    edges += [ys[k] - scene.STRIPE_PITCH / 2 for k in range(len(ys) - 1)]
    edges.append(ys[-1] - scene.DECK_HALF_W)
    return edges


def _edge_strip() -> Tuple[float, float]:
    """(lo, hi) y of the strip the trimmer cuts along the sidewalk: (-6.99, -6.63)."""
    return scene.EDGE_Y, scene.STRIPE_Y[-1] - scene.DECK_HALF_W


def _fallback_tiles() -> List[dict]:
    x0, x1 = scene.MOW_X
    pitch = (x1 - x0) / FALLBACK_COLS
    xs = [round(x0 + pitch * (c + 0.5), 4) for c in range(FALLBACK_COLS)]
    edges = _swath_edges()
    tiles = []
    row = 0
    for k in range(len(edges) - 1):
        hi, lo = edges[k], edges[k + 1]
        h = (hi - lo) / FALLBACK_ROWS_PER_SWATH
        for j in range(FALLBACK_ROWS_PER_SWATH):
            y = round(hi - h * (j + 0.5), 4)
            for c, x in enumerate(xs):
                tiles.append({"name": f"g_{row}_{c}", "x": x, "y": y, "yaw": 0.0, "file": FALLBACK_FILE,
                              "swath": k, "row": row, "col": c, "size": [pitch, round(h, 4)]})
            row += 1
    lo, hi = _edge_strip()
    y = round((lo + hi) / 2, 4)
    for c, x in enumerate(xs):
        tiles.append({"name": f"ge_{c}", "x": x, "y": y, "yaw": 0.0, "file": FALLBACK_FILE,
                      "swath": "edge", "row": row, "col": c, "size": [pitch, round(hi - lo, 4)]})
    return tiles


def _hide_z() -> float:
    return float(getattr(_estate, "GRASS_HIDE_Z", FALLBACK_HIDE_Z))


def grass_z(frac: float) -> float:
    """Tile origin z for a height fraction: estate.grass_z if present, else linear from GRASS_HIDE_Z to 0."""
    f = 0.0 if frac < 0.0 else 1.0 if frac > 1.0 else frac
    fn = getattr(_estate, "grass_z", None)
    if callable(fn):
        return float(fn(f))
    return _hide_z() * (1.0 - f)


def _default_tiles() -> List[dict]:
    fn = getattr(_estate, "grass_tiles", None)
    if callable(fn):
        try:
            tiles = list(fn())
            if tiles:
                return tiles
        except Exception:
            pass
    return _fallback_tiles()


def _default_regrow() -> Optional[float]:
    if _estate is not None and hasattr(_estate, "REGROW_S"):
        return _estate.REGROW_S
    return FALLBACK_REGROW_S


def _is_edge(t: dict) -> bool:
    return t.get("swath") == "edge" or str(t.get("name", "")).startswith("ge_")


class _Tile:
    __slots__ = ("name", "x", "y", "yaw", "edge", "hx", "hy", "h", "t_cut", "sent_z")

    def __init__(self, d: dict, hx: float, hy: float, full_z: float):
        self.name = str(d["name"])
        self.x = float(d["x"])
        self.y = float(d["y"])
        self.yaw = float(d.get("yaw", 0.0))
        self.edge = _is_edge(d)
        self.hx, self.hy = hx, hy     # half extents along world x and y
        self.h = 1.0                  # height fraction as of the last cut / grow
        self.t_cut = None             # (virtual) time the tile was cut; None = not regrowing
        self.sent_z = full_z          # the scene spawns every tile at full height


def _half_extents(tiles: Sequence[dict]) -> List[Tuple[float, float]]:
    """Half the length (x) and width (y) of every tile, from its dict when given, else from the grid."""
    xs = sorted({round(float(t["x"]), 6) for t in tiles})
    gaps = [b - a for a, b in zip(xs, xs[1:]) if b - a > 1e-6]
    pitch = min(gaps) if gaps else (scene.MOW_X[1] - scene.MOW_X[0]) / FALLBACK_COLS
    edges = _swath_edges()
    rows_in = {}
    for t in tiles:
        if not _is_edge(t):
            rows_in.setdefault(t.get("swath"), set()).add(t.get("row", round(float(t["y"]), 4)))
    out = []
    for t in tiles:
        size = t.get("size")
        if not (size and len(size) >= 2) and "length" in t and "width" in t:
            size = (t["length"], t["width"])
        if size and len(size) >= 2:          # in the tile's own axes: a quarter turn swaps them in the world
            sx, sy = float(size[0]), float(size[1])
            if abs(math.sin(float(t.get("yaw", 0.0)))) > math.sqrt(0.5):
                sx, sy = sy, sx
        else:                                # from the grid, already in world axes
            sx = pitch
            if _is_edge(t):
                lo, hi = _edge_strip()
                sy = hi - lo
            else:
                k = t.get("swath")
                if isinstance(k, int) and 0 <= k < len(edges) - 1:
                    sy = (edges[k] - edges[k + 1]) / max(1, len(rows_in.get(k, ())))
                else:
                    sy = scene.STRIPE_PITCH / FALLBACK_ROWS_PER_SWATH
        out.append((sx / 2, sy / 2))
    return out


class GrassField:
    def __init__(self, tiles=None, regrow_s=None):
        tiles = list(tiles) if tiles is not None else _default_tiles()
        self.regrow_s = _default_regrow() if regrow_s is None else regrow_s
        self.full_z = grass_z(1.0)
        self.cut_z = grass_z(0.0)
        self.tiles: List[_Tile] = [_Tile(d, hx, hy, self.full_z) for d, (hx, hy) in zip(tiles, _half_extents(tiles))]
        self.by_name: Dict[str, _Tile] = {t.name: t for t in self.tiles}
        # index by column: distinct x values, sorted, each with its tiles
        cols: Dict[float, List[_Tile]] = {}
        for t in self.tiles:
            cols.setdefault(round(t.x, 6), []).append(t)
        self._col_x = sorted(cols)
        self._col_tiles = [cols[x] for x in self._col_x]
        self._max_hx = max((t.hx for t in self.tiles), default=0.0)
        self._clock: Optional[float] = None
        self._urgent: "OrderedDict[str, None]" = OrderedDict()   # cut since last send, oldest cut first
        self._forced = set()                                      # must be sent even if under MOVE_EPS_Z
        self._growing = set()                                     # names with t_cut set and h < 1
        self._cut_ever = set()

    # ---- time ----
    def _grows(self) -> bool:
        r = self.regrow_s
        return r is not None and 0 < r < math.inf and r < 1e12

    def _tick(self, t: float) -> None:
        """Track the caller's clock; a smaller t starts a new clock (heights kept, cut times re-based)."""
        t = float(t)
        if self._clock is not None and t < self._clock - _TOL:
            shift = t - self._clock
            for tile in self.tiles:
                if tile.t_cut is not None:
                    tile.t_cut += shift
            self._clock = t
        elif self._clock is None or t > self._clock:
            self._clock = t

    def _height_at(self, tile: _Tile, t: float) -> float:
        if tile.t_cut is None or not self._grows():
            return tile.h
        f = (t - tile.t_cut) / self.regrow_s
        return 0.0 if f < 0.0 else 1.0 if f > 1.0 else f

    # ---- cutting ----
    def _cut(self, tile: _Tile, t: float) -> bool:
        before = self._height_at(tile, t)
        tile.h = 0.0
        tile.t_cut = t
        if self._grows():
            self._growing.add(tile.name)
        if not abs(tile.sent_z - self.cut_z) <= 1e-6 and tile.name not in self._urgent:
            self._urgent[tile.name] = None
        self._forced.discard(tile.name)
        if before > CUT_EPS:
            self._cut_ever.add(tile.name)
            return True
        return False

    def _cols_between(self, lo: float, hi: float):
        i = bisect.bisect_left(self._col_x, lo - _TOL)
        j = bisect.bisect_right(self._col_x, hi + _TOL)
        for k in range(i, j):
            yield from self._col_tiles[k]

    def cut_rect(self, pose, xr, half_w, t) -> int:
        """Cut every non-edge tile whose centre is inside the rectangle xr x (+-half_w) fixed to the pose."""
        self._tick(t)
        t = self._clock
        x0, x1 = float(xr[0]), float(xr[1])
        hw = float(half_w)
        cx, cy = to_world(pose, (x0 + x1) / 2, 0.0)
        rad = math.hypot((x1 - x0) / 2, hw) + 1e-6
        r2 = rad * rad
        n = 0
        for tile in self._cols_between(cx - rad, cx + rad):
            if tile.edge:
                continue
            dx, dy = tile.x - cx, tile.y - cy
            if dx * dx + dy * dy > r2:
                continue
            lx, ly = to_local(pose, tile.x, tile.y)
            if x0 - _TOL <= lx <= x1 + _TOL and -hw - _TOL <= ly <= hw + _TOL:
                n += self._cut(tile, t)
        return n

    def cut_disc(self, x, y, r, t) -> int:
        """Cut every tile, edge row included, that the disc overlaps (centre within r + half extent in x and y)."""
        self._tick(t)
        t = self._clock
        x, y, r = float(x), float(y), float(r)
        n = 0
        for tile in self._cols_between(x - r - self._max_hx, x + r + self._max_hx):
            if abs(tile.x - x) <= r + tile.hx + _TOL and abs(tile.y - y) <= r + tile.hy + _TOL:
                n += self._cut(tile, t)
        return n

    # ---- regrowth ----
    def grow(self, t) -> None:
        """Bring every regrowing tile to its height at time t."""
        self._tick(t)
        if not self._grows():
            return
        t = self._clock
        done = []
        for name in self._growing:
            tile = self.by_name[name]
            tile.h = self._height_at(tile, t)
            if tile.h >= 1.0:
                done.append(name)
        for name in done:
            self._growing.discard(name)
            self.by_name[name].t_cut = None

    def fast_forward(self, seconds) -> None:
        """As if `seconds` had passed for every cut tile (no mission clock needed)."""
        s = float(seconds)
        if s <= 0 or not self._grows():
            return
        now = self._clock if self._clock is not None else 0.0
        if self._clock is None:
            self._clock = now
        for name in self._growing:
            self.by_name[name].t_cut -= s
        self.grow(now)

    def reset(self) -> None:
        """Every tile back to full height; queue a move for each tile whose last sent z is not full height."""
        self._urgent.clear()
        self._forced.clear()
        self._growing.clear()
        self._cut_ever.clear()
        for tile in self.tiles:
            tile.h = 1.0
            tile.t_cut = None
            if not abs(tile.sent_z - self.full_z) <= 1e-9:
                self._forced.add(tile.name)

    def resend_all(self) -> None:
        """Extra: queue a move for every tile (when the live scene's state is unknown, e.g. after a restart)."""
        for tile in self.tiles:
            tile.sent_z = math.nan
            if tile.name not in self._urgent:
                self._forced.add(tile.name)

    # ---- sending ----
    def _z(self, tile: _Tile) -> float:
        return round(grass_z(tile.h), 4)

    def _drift(self) -> List[Tuple[float, _Tile]]:
        """Tiles (not urgent) whose z moved by at least MOVE_EPS_Z since the last send, or forced, largest first."""
        out = []
        for tile in self.tiles:
            if tile.name in self._urgent:
                continue
            z = self._z(tile)
            d = abs(z - tile.sent_z) if tile.sent_z == tile.sent_z else math.inf
            # a step worth sending, or the last bit of the way back to full height (never leave a prop short)
            if tile.name in self._forced or d >= MOVE_EPS_Z - 1e-9 or (tile.h >= 1.0 and d > 1e-6):
                out.append((d, tile))
        out.sort(key=lambda e: -e[0])
        return out

    def pending(self, max_n) -> List[Tuple[str, List[float], float]]:
        """The most urgent prop moves (at most max_n); returning a move marks it sent."""
        n = int(max_n)
        if n <= 0:
            return []
        moves = []
        for name in list(self._urgent):
            if len(moves) >= n:
                break
            moves.append(self.by_name[name])
            del self._urgent[name]
        if len(moves) < n:
            taken = {tile.name for tile in moves}
            for _, tile in self._drift():
                if len(moves) >= n:
                    break
                if tile.name not in taken:
                    moves.append(tile)
        out = []
        for tile in moves:
            z = self._z(tile)
            tile.sent_z = z
            self._forced.discard(tile.name)
            out.append((tile.name, [tile.x, tile.y, z], tile.yaw))
        return out

    # ---- reporting ----
    def pending_count(self) -> int:
        return len(self._urgent) + len(self._drift())

    def stats(self) -> dict:
        hs = [t.h for t in self.tiles]
        return {
            "tiles_total": len(self.tiles),
            "tiles_cut_ever": len(self._cut_ever),
            "mean_height": round(sum(hs) / len(hs), 4) if hs else 1.0,
            "min_height": round(min(hs), 4) if hs else 1.0,
            "pending": self.pending_count(),
        }

    def heights(self) -> Dict[str, float]:
        return {t.name: t.h for t in self.tiles}
