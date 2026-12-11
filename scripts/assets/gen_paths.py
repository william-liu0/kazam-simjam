"""Hard landscaping for the Kazam estate: the concrete sidewalk along the lawn edge, the flagstone garden walks
(the walk up to the terrace, the spur and the ring around the fountain) and, if src/kazam/estate.py defines one,
a gravel driveway. Writes paths.usda plus tileable PNG textures (paths_*.png) in world coordinates: place the
prop at the world origin with no rotation.

Run: cd <repo> && uv run --with numpy python scripts/assets/gen_paths.py [--out DIR]
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

NAME = "paths"
ROOT = "paths"

# ---- layout (world frame, metres, Z up); overridden by src/kazam/estate.py when it defines the same things ----
SIDEWALK_X = (-30.0, 35.0)
SIDEWALK_Y = (-8.59, -6.99)          # lawn edge at -6.99 (crisp), curb on the far (-y) side
SIDEWALK_TOP = 0.020
SLAB_PITCH = 1.5
CURB_W = 0.15
CURB_RISE = 0.05                     # the curb stands 5 cm above the slabs
JOINT_Z = 0.012                      # joint / bed level under slabs and flagstones
FLAG_TOP = 0.025

WALK_W = 1.5
WALK_START = (-6.0, -6.99)           # leaves the sidewalk ...
WALK_END_Y = 13.0                    # ... and runs north to the terrace
FOUNTAIN = (6.6, 10.5)
RING_R = (3.0, 4.4)
EDGE_W = 0.10                        # stone edging (setts) on every flagstone walk

TEX = 512


# ------------------------------------------------------------------------------------------------ small helpers
def srgb_to_linear(c):
    c = np.asarray(c, dtype=float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _f(v: float) -> str:
    s = f"{v:.5f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _tuples(arr, n) -> str:
    a = np.asarray(arr, dtype=float).reshape(-1, n)
    return ", ".join("(" + ", ".join(_f(v) for v in row) + ")" for row in a)


class Mesh:
    """Accumulates polygons; every face is a fan-free polygon (quads and triangles) with per-vertex st."""

    def __init__(self):
        self.pts: list[tuple[float, float, float]] = []
        self.st: list[tuple[float, float]] = []
        self.counts: list[int] = []
        self.idx: list[int] = []

    def add_pts(self, pts, st):
        base = len(self.pts)
        self.pts.extend(map(tuple, np.asarray(pts, dtype=float)))
        self.st.extend(map(tuple, np.asarray(st, dtype=float)))
        return base

    def face(self, *ids):
        self.counts.append(len(ids))
        self.idx.extend(ids)

    def tris(self) -> int:
        return sum(c - 2 for c in self.counts)

    def normals(self) -> np.ndarray:
        p = np.asarray(self.pts)
        n = np.zeros_like(p)
        k = 0
        for c in self.counts:
            ids = self.idx[k:k + c]
            k += c
            for j in range(1, c - 1):
                a, b, d = p[ids[0]], p[ids[j]], p[ids[j + 1]]
                fn = np.cross(b - a, d - a)
                n[ids[0]] += fn
                n[ids[j]] += fn
                n[ids[j + 1]] += fn
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        ln[ln < 1e-12] = 1.0
        n = n / ln
        n[np.linalg.norm(n, axis=1) < 0.5] = (0.0, 0.0, 1.0)
        return n

    def bbox(self):
        p = np.asarray(self.pts)
        return p.min(axis=0), p.max(axis=0)


def outline_ring(m: Mesh, outline_xy, z_top, bevel, z_bot, st_scale, st_off, dome=0.0):
    """A flat-topped stone/slab: top polygon (fanned from its centre), a bevel band and vertical sides.
    outline_xy is a CCW polygon (seen from +z)."""
    o = np.asarray(outline_xy, dtype=float)
    c = o.mean(axis=0)
    inner = c + (o - c) * 1.0
    # shrink the top polygon by `bevel` toward the centroid (approximate inset)
    d = o - c
    dl = np.linalg.norm(d, axis=1, keepdims=True)
    dl[dl < 1e-9] = 1e-9
    inner = o - d / dl * min(bevel, 0.45 * float(dl.min()))
    n = len(o)

    def st_of(xy):
        return np.asarray(xy) / st_scale + st_off

    top = np.c_[inner, np.full(n, z_top)]
    mid = np.c_[o, np.full(n, z_top - bevel * 0.6)]
    bot = np.c_[o, np.full(n, z_bot)]
    ctr = np.array([[c[0], c[1], z_top + dome]])
    b_ctr = m.add_pts(ctr, st_of(c[None]))
    b_top = m.add_pts(top, st_of(inner))
    b_mid = m.add_pts(mid, st_of(o))
    b_bot = m.add_pts(bot, st_of(o))
    for i in range(n):
        j = (i + 1) % n
        m.face(b_ctr, b_top + i, b_top + j)
        m.face(b_top + i, b_mid + i, b_mid + j, b_top + j)
        m.face(b_mid + i, b_bot + i, b_bot + j, b_mid + j)


def grid_slab(m: Mesh, x0, x1, y0, y1, z_top, bevel, z_bot, nx, ny, rng, st_off, st_scale=1.0, wobble=0.0005):
    """A concrete slab whose top is an (nx x ny) grid with a slight wobble, ringed by a bevel and sides."""
    ix0, ix1, iy0, iy1 = x0 + bevel, x1 - bevel, y0 + bevel, y1 - bevel
    xs = np.linspace(ix0, ix1, nx + 1)
    ys = np.linspace(iy0, iy1, ny + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    gz = z_top + rng.uniform(-wobble, wobble, gx.shape)
    gz[0, :] = gz[-1, :] = gz[:, 0] = gz[:, -1] = z_top
    pts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)
    b = m.add_pts(pts, pts[:, :2] / st_scale + st_off)

    def gid(i, j):
        return b + i * (ny + 1) + j

    for i in range(nx):
        for j in range(ny):
            m.face(gid(i, j), gid(i + 1, j), gid(i + 1, j + 1), gid(i, j + 1))
    # boundary loop of the grid, CCW from (0,0)
    loop = [(i, 0) for i in range(nx)] + [(nx, j) for j in range(ny)] + \
           [(i, ny) for i in range(nx, 0, -1)] + [(0, j) for j in range(ny, 0, -1)]
    ring_top = [gid(i, j) for i, j in loop]
    outer = []
    for i, j in loop:
        x = x0 if i == 0 else x1 if i == nx else xs[i]
        y = y0 if j == 0 else y1 if j == ny else ys[j]
        outer.append((x, y))
    outer = np.asarray(outer)
    mid = np.c_[outer, np.full(len(outer), z_top - bevel * 0.7)]
    bot = np.c_[outer, np.full(len(outer), z_bot)]
    bm = m.add_pts(mid, outer / st_scale + st_off)
    bb = m.add_pts(bot, outer / st_scale + st_off)
    n = len(loop)
    for k in range(n):
        kk = (k + 1) % n
        m.face(ring_top[k], bm + k, bm + kk, ring_top[kk])
        m.face(bm + k, bb + k, bb + kk, bm + kk)


# ------------------------------------------------------------------------------------------------ textures
def _periodic_noise(rng, size, beta, lo=1.0):
    """Tileable fractal noise from a power-law spectrum, normalised to zero mean and unit std."""
    w = rng.standard_normal((size, size))
    f = np.fft.fftfreq(size)
    fx, fy = np.meshgrid(f, f, indexing="ij")
    r = np.sqrt(fx ** 2 + fy ** 2)
    r[0, 0] = 1.0
    amp = 1.0 / np.maximum(r * size, lo) ** beta
    amp[0, 0] = 0.0
    n = np.real(np.fft.ifft2(np.fft.fft2(w) * amp))
    return (n - n.mean()) / (n.std() + 1e-12)


def _write_png(path: Path, rgb: np.ndarray):
    a = np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    h, w, _ = a.shape
    raw = b"".join(b"\x00" + a[y].tobytes() for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def make_textures(out: Path, gravel: bool = False) -> dict[str, str]:
    rng = np.random.default_rng(7)
    s = TEX
    tex = {}

    # concrete: soft mottling + fine aggregate speckle, light grey (sRGB)
    mott = _periodic_noise(rng, s, 1.4, 2.0)
    fine = _periodic_noise(rng, s, 0.3)
    speck = rng.random((s, s))
    v = 0.80 + 0.018 * mott + 0.016 * fine
    v = np.where(speck > 0.985, v - 0.12, v)
    v = np.where(speck < 0.010, v + 0.06, v)
    rgb = np.stack([v * 1.00, v * 0.99, v * 0.955], axis=-1)
    _write_png(out / "paths_concrete.png", rgb)
    tex["concrete"] = "paths_concrete.png"

    # flagstone (sandstone / bluestone): layered bands, cloudy patches, grain
    big = _periodic_noise(rng, s, 1.8, 1.5)
    band = np.sin(np.linspace(0, 2 * np.pi * 6, s, endpoint=False))[None, :] * 0.5 + \
        0.5 * _periodic_noise(rng, s, 1.2, 3.0)
    grain = _periodic_noise(rng, s, 0.2)
    v = 0.78 + 0.05 * big + 0.03 * band + 0.03 * grain
    rgb = np.stack([v * 1.0, v * 0.97, v * 0.92], axis=-1)
    _write_png(out / "paths_flagstone.png", rgb)
    tex["flagstone"] = "paths_flagstone.png"

    # granite setts: salt-and-pepper speckle
    sp = rng.random((s, s))
    cl = _periodic_noise(rng, s, 1.0, 4.0)
    v = 0.74 + 0.03 * cl + 0.02 * _periodic_noise(rng, s, 0.0)
    v = np.where(sp > 0.93, v - 0.25, v)
    v = np.where(sp < 0.05, v + 0.12, v)
    rgb = np.stack([v * 1.0, v * 0.985, v * 0.975], axis=-1)
    _write_png(out / "paths_granite.png", rgb)
    tex["granite"] = "paths_granite.png"

    # joint bed: grit, soil and moss
    moss = _periodic_noise(rng, s, 1.5, 3.0)
    grit = rng.random((s, s))
    v = 0.55 + 0.06 * _periodic_noise(rng, s, 0.5)
    v = np.where(grit > 0.9, v + 0.15, v)
    g = np.clip((moss - 0.3) * 0.6, 0, 1)
    rgb = np.stack([v * (1.0 - 0.35 * g), v * (0.96 + 0.05 * g), v * (0.86 - 0.3 * g)], axis=-1)
    _write_png(out / "paths_joint.png", rgb)
    tex["joint"] = "paths_joint.png"

    if not gravel:
        return tex
    # pale gravel: dense pebble speckle
    v = 0.80 + 0.03 * _periodic_noise(rng, s, 1.0, 2.0)
    peb = _periodic_noise(rng, s, 0.6, 1.0)
    v = v + 0.07 * np.tanh(peb * 1.5)
    v = np.where(rng.random((s, s)) > 0.96, v - 0.2, v)
    rgb = np.stack([v * 1.0, v * 0.965, v * 0.90], axis=-1)
    _write_png(out / "paths_gravel.png", rgb)
    tex["gravel"] = "paths_gravel.png"
    return tex


# ------------------------------------------------------------------------------------------------ layout source
def load_estate():
    """Pick up SIDEWALK / PATHS / DRIVEWAY from src/kazam/estate.py if it exists and imports cleanly."""
    repo = Path(__file__).resolve().parents[2]
    try:
        sys.path.insert(0, str(repo / "src"))
        import importlib
        est = importlib.import_module("kazam.estate")
        return est
    except Exception:  # noqa: BLE001 - optional source of truth
        return None
    finally:
        if sys.path and sys.path[0] == str(repo / "src"):
            sys.path.pop(0)


def _get(d, *keys, default=None):
    if d is None:
        return default
    for k in keys:
        if isinstance(d, dict) and k in d:
            return d[k]
        if hasattr(d, k):
            return getattr(d, k)
    return default


def resolve_layout():
    """Return (sidewalk dict, list of walk specs, driveway spec or None)."""
    est = load_estate()
    sw = {"x": SIDEWALK_X, "y": SIDEWALK_Y}
    s = _get(est, "SIDEWALK")
    if s is not None:
        try:
            xr = _get(s, "x", "x_range", "xs")
            yr = _get(s, "y", "y_range", "ys")
            if xr is not None and yr is not None:
                sw = {"x": (float(min(xr)), float(max(xr))), "y": (float(min(yr)), float(max(yr)))}
            else:
                lo = _get(s, "min", "lo")
                hi = _get(s, "max", "hi")
                if lo is not None and hi is not None:
                    sw = {"x": (float(lo[0]), float(hi[0])), "y": (float(lo[1]), float(hi[1]))}
        except Exception:  # noqa: BLE001
            pass
    walks = []
    paths = _get(est, "PATHS")
    if paths:
        try:
            for p in paths:
                kind = str(_get(p, "kind", "type", "shape", default="line")).lower()
                if "ring" in kind or "circle" in kind or "annulus" in kind:
                    c = _get(p, "center", "centre")
                    r_in = _get(p, "r_in", "inner_radius", "inner")
                    r_out = _get(p, "r_out", "outer_radius", "outer")
                    if c is not None and r_in is not None and r_out is not None:
                        walks.append({"kind": "ring", "c": (float(c[0]), float(c[1])),
                                      "r": (float(r_in), float(r_out))})
                else:
                    pts = _get(p, "points", "polyline", "pts")
                    if pts is None:
                        a, b = _get(p, "start", "from"), _get(p, "end", "to")
                        pts = [a, b] if a is not None and b is not None else None
                    w = float(_get(p, "width", "w", default=WALK_W))
                    if pts:
                        for a, b in zip(pts[:-1], pts[1:]):
                            walks.append({"kind": "line", "a": (float(a[0]), float(a[1])),
                                          "b": (float(b[0]), float(b[1])), "w": w})
        except Exception:  # noqa: BLE001
            walks = []
    if not walks:
        cx, cy = FOUNTAIN
        walks = [
            {"kind": "line", "a": WALK_START, "b": (WALK_START[0], WALK_END_Y), "w": WALK_W},
            # spur from the main walk east to the fountain ring
            {"kind": "line", "a": (WALK_START[0] + WALK_W / 2, cy), "b": (cx - RING_R[1] + 0.03, cy), "w": WALK_W},
            {"kind": "ring", "c": FOUNTAIN, "r": RING_R},
        ]
    drive = None
    d = _get(est, "DRIVEWAY")
    if d:
        try:
            pts = _get(d, "points", "polyline", "pts")
            if pts is None:
                a, b = _get(d, "start", "from", "gate"), _get(d, "end", "to", "forecourt")
                pts = [a, b]
            drive = {"pts": [(float(p[0]), float(p[1])) for p in pts], "w": float(_get(d, "width", "w", default=4.0))}
        except Exception:  # noqa: BLE001
            drive = None
    return sw, walks, drive, est is not None


# ------------------------------------------------------------------------------------------------ the parts
def build_sidewalk(rng, sw, meshes, cracks: Mesh, n_tints=5):
    x0, x1 = sw["x"]
    y0, y1 = sw["y"]                      # y0 = far side (curb), y1 = lawn edge
    curb_in = y0 + CURB_W
    # joint bed under the slabs (shows in the 8 mm expansion joints)
    bed = meshes["joint_dark"]
    b = bed.add_pts([(x0, curb_in - 0.01, JOINT_Z), (x1, curb_in - 0.01, JOINT_Z), (x1, y1, JOINT_Z),
                     (x0, y1, JOINT_Z)], [(x0, curb_in), (x1, curb_in), (x1, y1), (x0, y1)])
    bed.face(b, b + 1, b + 2, b + 3)
    gap = 0.004                           # half joint width
    xs = list(np.arange(x0, x1, SLAB_PITCH)) + [x1]
    if xs[-1] - xs[-2] < 0.3:
        xs.pop(-2)
    slab_list = []
    for k in range(len(xs) - 1):
        a, c = xs[k] + (gap if k else 0.0), xs[k + 1] - (gap if k < len(xs) - 2 else 0.0)
        tint = int(rng.integers(n_tints))
        m = meshes[f"concrete_{tint}"]
        off = rng.uniform(0, 1, 2)
        z = SIDEWALK_TOP + rng.uniform(-0.0006, 0.0006)
        grid_slab(m, a, c, curb_in + gap, y1, z, 0.004, JOINT_Z - 0.002, 6, 4, rng, off, 1.2)
        slab_list.append((a, c, z))
    # hairline cracks on a few slabs: thin dark polylines 2.5 mm wide, a hair above the slab
    for k in rng.choice(len(slab_list), size=min(9, len(slab_list)), replace=False):
        a, c, z = slab_list[k]
        p = np.array([rng.uniform(a + 0.1, c - 0.1), curb_in + 0.02 if rng.random() < 0.5 else y1 - 0.02])
        heading = math.pi / 2 if p[1] < (curb_in + y1) / 2 else -math.pi / 2
        heading += rng.uniform(-0.6, 0.6)
        length = rng.uniform(0.35, 1.1)
        n_seg = 10
        pts = [p.copy()]
        for _ in range(n_seg):
            heading += rng.uniform(-0.5, 0.5)
            step = length / n_seg
            nxt = pts[-1] + step * np.array([math.cos(heading), math.sin(heading)])
            nxt[0] = min(max(nxt[0], a + 0.02), c - 0.02)
            nxt[1] = min(max(nxt[1], curb_in + 0.02), y1 - 0.02)
            pts.append(nxt)
        pts = np.asarray(pts)
        zc = z + 0.0007
        for i in range(len(pts) - 1):
            d = pts[i + 1] - pts[i]
            ln = np.linalg.norm(d)
            if ln < 1e-6:
                continue
            nrm = np.array([-d[1], d[0]]) / ln
            w0 = 0.0015 * (1 - i / len(pts)) + 0.0004
            w1 = 0.0015 * (1 - (i + 1) / len(pts)) + 0.0004
            q = [pts[i] - nrm * w0, pts[i + 1] - nrm * w1, pts[i + 1] + nrm * w1, pts[i] + nrm * w0]
            bb = cracks.add_pts([(v[0], v[1], zc) for v in q], [tuple(v) for v in q])
            cracks.face(bb, bb + 1, bb + 2, bb + 3)
    # rounded curb on the far side, cast in 3 m sections with 6 mm joints
    curb = meshes["curb"]
    top = SIDEWALK_TOP + CURB_RISE
    r = 0.022
    prof = [(curb_in, JOINT_Z)]
    for t in np.linspace(0, math.pi / 2, 5):       # lawn-side round-over
        prof.append((curb_in - r + r * math.cos(t), top - r + r * math.sin(t)))
    for t in np.linspace(math.pi / 2, math.pi, 5):  # road-side round-over
        prof.append((y0 + r + r * math.cos(t), top - r + r * math.sin(t)))
    prof.append((y0, 0.0))
    # de-duplicate the shared tangent points
    clean = [prof[0]]
    for p in prof[1:]:
        if abs(p[0] - clean[-1][0]) > 1e-6 or abs(p[1] - clean[-1][1]) > 1e-6:
            clean.append(p)
    prof = np.asarray(clean)
    cx = list(np.arange(x0, x1, 3.0)) + [x1]
    for k in range(len(cx) - 1):
        a, c = cx[k] + (0.003 if k else 0), cx[k + 1] - (0.003 if k < len(cx) - 2 else 0)
        n = len(prof)
        # profile runs from lawn side to road side, stations at x = a and x = c
        pa = np.c_[np.full(n, a), prof]
        pc = np.c_[np.full(n, c), prof]
        sa = np.c_[np.full(n, a), np.cumsum(np.r_[0, np.linalg.norm(np.diff(prof, axis=0), axis=1)])]
        sc = sa.copy()
        sc[:, 0] = c
        ba = curb.add_pts(pa, sa)
        bc = curb.add_pts(pc, sc)
        for i in range(n - 1):
            curb.face(ba + i, ba + i + 1, bc + i + 1, bc + i)   # +x stations -> normals up / outward
        # end caps (fan over the profile, closed along the bottom)
        curb.face(*[ba + i for i in range(n - 1, -1, -1)])
        curb.face(*[bc + i for i in range(n)])
    return len(slab_list)


def _stone_outline(rng, s0a, s0b, s1a, s1b, t0, t1, joint, n_side=4):
    """Irregular outline for a stone in walk-parameter space (s along the walk, t across it).
    The course boundaries are skewed lines s = s0a + (s0b - s0a) * u (u = across position 0..1)."""
    def s_lo(t):
        u = (t - t0) / max(t1 - t0, 1e-6)
        return s0a + (s0b - s0a) * u

    def s_hi(t):
        u = (t - t0) / max(t1 - t0, 1e-6)
        return s1a + (s1b - s1a) * u

    pts = []
    ts = np.linspace(t0, t1, n_side + 1)
    # bottom edge (s low), t increasing ... go CCW in (s, t) seen with s = +x', t = +y'
    # we walk: s_lo edge (t increasing), t1 edge (s increasing), s_hi edge (t decreasing), t0 edge (s decreasing)
    for t in ts[:-1]:
        pts.append((s_lo(t), t))
    ss = np.linspace(0, 1, n_side + 1)
    for u in ss[:-1]:
        pts.append((s_lo(t1) + (s_hi(t1) - s_lo(t1)) * u, t1))
    for t in ts[::-1][:-1]:
        pts.append((s_hi(t), t))
    for u in ss[::-1][:-1]:
        pts.append((s_lo(t0) + (s_hi(t0) - s_lo(t0)) * u, t0))
    p = np.asarray(pts)
    c = p.mean(axis=0)
    d = p - c
    ln = np.linalg.norm(d, axis=1, keepdims=True)
    ln[ln < 1e-9] = 1e-9
    # inward-only offsets: half a joint everywhere plus smooth random chipping, corners knocked off more
    m = len(p)
    phase = rng.uniform(0, 2 * math.pi, 3)
    k = np.arange(m) / m * 2 * math.pi
    chip = 0.010 * (1 + np.sin(2 * k + phase[0])) + 0.006 * (1 + np.sin(5 * k + phase[1])) + \
        rng.uniform(0, 0.006, m)
    corner = np.zeros(m)
    corner[[0, n_side, 2 * n_side, 3 * n_side]] = rng.uniform(0.015, 0.04, 4)
    inset = joint / 2 + chip + corner
    inset = np.minimum(inset, 0.35 * ln[:, 0])
    p = p - d / ln * inset[:, None]
    # outline must be CCW in (s, t); the walk above is CCW when (s, t) is right-handed
    area = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    if area < 0:
        p = p[::-1]
    return p


def build_walk(rng, spec, meshes, n_tints=4):
    """Flagstones with irregular joints over a joint bed, framed by granite setts on both sides."""
    joint = 0.024
    if spec["kind"] == "line":
        a, b, w = np.asarray(spec["a"]), np.asarray(spec["b"]), spec["w"]
        dvec = b - a
        length = float(np.linalg.norm(dvec))
        ex = dvec / length                       # along
        ey = np.array([-ex[1], ex[0]])          # across (left)
        half = w / 2

        def to_world(s, t):                     # t in [-half, half]
            return a + ex * s + ey * t

        def handed():
            return 1.0
        s_len = length
        t_lo, t_hi = -half, half
        r_mid = None
    else:
        c = np.asarray(spec["c"])
        r0, r1 = spec["r"]
        r_mid = 0.5 * (r0 + r1)
        s_len = 2 * math.pi * r_mid

        def to_world(s, t):                     # s: arc length at r_mid; t: radius offset from r_mid
            ang = s / r_mid
            rr = r_mid + t
            return c + rr * np.array([math.cos(ang), math.sin(ang)])
        t_lo, t_hi = r0 - r_mid, r1 - r_mid

    def map_pts(st):
        return np.array([to_world(s, t) for s, t in st])

    def ensure_ccw(xy):
        area = 0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1])
        return xy if area > 0 else xy[::-1]

    # joint bed: a band of quads over the whole walk, slightly below the stones
    bed = meshes["joint_bed"]
    n_b = max(2, int(s_len / 0.5))
    sb = np.linspace(0, s_len, n_b + 1)
    lo = map_pts([(s, t_lo) for s in sb])
    hi = map_pts([(s, t_hi) for s in sb])
    zb = np.full(n_b + 1, JOINT_Z + 0.001)
    b_lo = bed.add_pts(np.c_[lo, zb], lo / 0.8)
    b_hi = bed.add_pts(np.c_[hi, zb], hi / 0.8)
    for i in range(n_b):
        q = [b_lo + i, b_lo + i + 1, b_hi + i + 1, b_hi + i]
        pq = np.asarray([bed.pts[j][:2] for j in q])
        if 0.5 * np.sum(pq[:, 0] * np.roll(pq[:, 1], -1) - np.roll(pq[:, 0], -1) * pq[:, 1]) < 0:
            q = q[::-1]
        bed.face(*q)

    # flagstone courses
    inner_lo, inner_hi = t_lo + EDGE_W + 0.01, t_hi - EDGE_W - 0.01
    width = inner_hi - inner_lo
    bounds = [0.0]
    while bounds[-1] < s_len - 0.25:
        bounds.append(bounds[-1] + rng.uniform(0.38, 0.68))
    if r_mid is not None:
        bounds[-1] = s_len                       # close the ring exactly
    else:
        bounds[-1] = min(bounds[-1], s_len)
    skew = [0.0] + [rng.uniform(-0.09, 0.09) for _ in bounds[1:-1]] + [0.0]
    if r_mid is not None:
        skew[-1] = skew[0]
    n_st = 0
    for k in range(len(bounds) - 1):
        n_across = int(rng.choice([2, 2, 3])) if width > 0.9 else 1 if width < 0.55 else 2
        cuts = np.sort(rng.uniform(0.25, 0.75, n_across - 1)) if n_across > 1 else np.array([])
        if n_across == 3:
            cuts = np.array([rng.uniform(0.25, 0.4), rng.uniform(0.6, 0.75)])
        tt = np.r_[inner_lo, inner_lo + cuts * width, inner_hi]
        for j in range(len(tt) - 1):
            t0, t1 = tt[j], tt[j + 1]
            # the skewed course lines, evaluated at this stone's t0 / t1
            def line(si, t):
                u = (t - inner_lo) / width - 0.5
                return bounds[si] + skew[si] * u * 2
            o = _stone_outline(rng, line(k, t0), line(k, t1), line(k + 1, t0), line(k + 1, t1), t0, t1, joint)
            # densify long edges for curvature on the ring by mapping every outline point
            xy = ensure_ccw(map_pts(o))
            tint = int(rng.integers(n_tints))
            m = meshes[f"flag_{tint}"]
            ztop = FLAG_TOP + rng.uniform(-0.003, 0.003)
            outline_ring(m, xy, ztop, 0.008, JOINT_Z - 0.003, 0.9, rng.uniform(0, 1, 2),
                         dome=rng.uniform(0.0005, 0.0025))
            n_st += 1

    # granite sett edging on both sides
    sett = meshes["sett"]
    n_setts = 0
    for side in (0, 1):
        t_in = t_lo if side == 0 else t_hi - EDGE_W
        t_out = t_in + EDGE_W
        # arc length along this edge (ring radii differ)
        if r_mid is not None:
            r_edge = r_mid + 0.5 * (t_in + t_out)
            edge_len = 2 * math.pi * r_edge
            scale = r_mid / r_edge
        else:
            edge_len = s_len
            scale = 1.0
        n = max(1, int(round(edge_len / 0.21)))
        step = edge_len / n
        for i in range(n):
            e0 = (i * step + 0.006) * scale
            e1 = ((i + 1) * step - 0.006) * scale
            ts_ = np.array([t_in + 0.006, t_out - 0.006])
            ss_ = np.linspace(e0, e1, 3)
            o = [(s, ts_[0]) for s in ss_] + [(s, ts_[1]) for s in ss_[::-1]]
            o = np.asarray(o)
            # chamfer the 4 corners slightly via the inward jitter
            o = o + rng.uniform(-0.002, 0.002, o.shape)
            xy = ensure_ccw(map_pts(o))
            outline_ring(sett, xy, FLAG_TOP + 0.004 + rng.uniform(-0.002, 0.002), 0.008, JOINT_Z - 0.004, 0.6,
                         rng.uniform(0, 1, 2), dome=0.001)
            n_setts += 1
    return n_st, n_setts


def build_driveway(rng, drive, meshes):
    """A pale gravel drive with granite sett borders along a polyline."""
    pts = np.asarray(drive["pts"], dtype=float)
    w = drive["w"]
    m = meshes["gravel"]
    for a, b in zip(pts[:-1], pts[1:]):
        d = b - a
        ln = float(np.linalg.norm(d))
        if ln < 1e-6:
            continue
        ex = d / ln
        ey = np.array([-ex[1], ex[0]])
        n_s = max(2, int(ln / 0.5))
        n_t = 8
        ss = np.linspace(0, ln, n_s + 1)
        tt = np.linspace(-w / 2 + 0.12, w / 2 - 0.12, n_t + 1)
        grid = np.array([[a + ex * s + ey * t for t in tt] for s in ss])
        z = 0.018 + rng.uniform(-0.002, 0.002, grid.shape[:2])
        # a slight crown and wheel ruts make it read as loose gravel
        crown = 0.006 * (1 - (tt / (w / 2)) ** 2)
        z = z + crown[None, :]
        pts3 = np.concatenate([grid, z[..., None]], axis=-1).reshape(-1, 3)
        base = m.add_pts(pts3, pts3[:, :2] / 1.5)
        for i in range(n_s):
            for j in range(n_t):
                q = [base + i * (n_t + 1) + j, base + (i + 1) * (n_t + 1) + j,
                     base + (i + 1) * (n_t + 1) + j + 1, base + i * (n_t + 1) + j + 1]
                m.face(*q)
        sett = meshes["sett"]
        for side in (-1, 1):
            t_in = side * (w / 2 - 0.12)
            n = max(1, int(round(ln / 0.21)))
            step = ln / n
            for i in range(n):
                s0, s1 = i * step + 0.006, (i + 1) * step - 0.006
                t0, t1 = sorted((t_in, t_in + side * 0.11))
                o = np.array([(s0, t0), (s1, t0), (s1, t1), (s0, t1)])
                xy = np.array([a + ex * s + ey * t for s, t in o])
                area = 0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1])
                if area < 0:
                    xy = xy[::-1]
                outline_ring(sett, xy, 0.026, 0.008, JOINT_Z - 0.004, 0.6, rng.uniform(0, 1, 2), dome=0.001)


# ------------------------------------------------------------------------------------------------ USDA writer
MATERIALS = {
    # name: (texture key, sRGB tint, roughness)
    "concrete_0": ("concrete", (0.78, 0.77, 0.74), 0.88),
    "concrete_1": ("concrete", (0.73, 0.725, 0.70), 0.88),
    "concrete_2": ("concrete", (0.81, 0.80, 0.765), 0.90),
    "concrete_3": ("concrete", (0.71, 0.71, 0.695), 0.86),
    "concrete_4": ("concrete", (0.79, 0.775, 0.73), 0.89),
    "curb": ("concrete", (0.66, 0.655, 0.635), 0.85),
    "joint_dark": ("joint", (0.30, 0.29, 0.27), 0.95),
    "cracks": (None, (0.22, 0.215, 0.205), 0.95),
    "flag_0": ("flagstone", (0.66, 0.62, 0.55), 0.80),      # warm buff sandstone
    "flag_1": ("flagstone", (0.55, 0.56, 0.57), 0.78),      # bluestone grey
    "flag_2": ("flagstone", (0.70, 0.64, 0.54), 0.82),      # honey
    "flag_3": ("flagstone", (0.62, 0.55, 0.49), 0.80),      # rust-brown
    "joint_bed": ("joint", (0.40, 0.39, 0.32), 0.97),       # grit and moss between flagstones
    "sett": ("granite", (0.52, 0.51, 0.50), 0.72),          # granite edging
    "gravel": ("gravel", (0.80, 0.76, 0.68), 0.95),         # pale driveway gravel
}
TEX_MEAN_SRGB = {"concrete": 0.80, "flagstone": 0.78, "granite": 0.74, "joint": 0.56, "gravel": 0.81}


def material_usda(name, tex_files) -> str:
    key, tint, rough = MATERIALS[name]
    lin = srgb_to_linear(tint)
    p = f"/{ROOT}/Looks/{name}"
    lines = [f'        def Material "{name}"', "        {",
             f"            token outputs:surface.connect = <{p}/Surface.outputs:surface>",
             '            def Shader "Surface"', "            {",
             '                uniform token info:id = "UsdPreviewSurface"']
    if key is None:
        lines.append(f"                color3f inputs:diffuseColor = ({_f(lin[0])}, {_f(lin[1])}, {_f(lin[2])})")
    else:
        lines.append(f"                color3f inputs:diffuseColor.connect = <{p}/Tex.outputs:rgb>")
    lines += [f"                float inputs:roughness = {_f(rough)}",
              "                float inputs:metallic = 0",
              "                token outputs:surface", "            }"]
    if key is not None:
        mean_lin = float(srgb_to_linear(TEX_MEAN_SRGB[key]))
        sc = lin / mean_lin
        lines += ['            def Shader "Tex"', "            {",
                  '                uniform token info:id = "UsdUVTexture"',
                  f"                asset inputs:file = @./{tex_files[key]}@",
                  f"                float2 inputs:st.connect = <{p}/St.outputs:result>",
                  '                token inputs:wrapS = "repeat"',
                  '                token inputs:wrapT = "repeat"',
                  '                token inputs:sourceColorSpace = "sRGB"',
                  f"                float4 inputs:scale = ({_f(sc[0])}, {_f(sc[1])}, {_f(sc[2])}, 1)",
                  f"                float4 inputs:fallback = ({_f(lin[0])}, {_f(lin[1])}, {_f(lin[2])}, 1)",
                  "                float3 outputs:rgb", "            }",
                  '            def Shader "St"', "            {",
                  '                uniform token info:id = "UsdPrimvarReader_float2"',
                  '                string inputs:varname = "st"',
                  "                float2 outputs:result", "            }"]
    lines.append("        }")
    return "\n".join(lines)


def mesh_usda(prim, mat, m: Mesh) -> str:
    lin = srgb_to_linear(MATERIALS[mat][1])
    lo, hi = m.bbox()
    n = m.normals()
    return "\n".join([
        f'        def Mesh "{prim}" (',
        '            prepend apiSchemas = ["MaterialBindingAPI"]',
        "        )",
        "        {",
        f"            float3[] extent = [({_f(lo[0])}, {_f(lo[1])}, {_f(lo[2])}), ({_f(hi[0])}, {_f(hi[1])}, {_f(hi[2])})]",
        f"            int[] faceVertexCounts = [{', '.join(map(str, m.counts))}]",
        f"            int[] faceVertexIndices = [{', '.join(map(str, m.idx))}]",
        f"            point3f[] points = [{_tuples(m.pts, 3)}]",
        f"            normal3f[] normals = [{_tuples(n, 3)}] (",
        '                interpolation = "vertex"',
        "            )",
        f"            texCoord2f[] primvars:st = [{_tuples(m.st, 2)}] (",
        '                interpolation = "vertex"',
        "            )",
        f"            color3f[] primvars:displayColor = [({_f(lin[0])}, {_f(lin[1])}, {_f(lin[2])})] (",
        '                interpolation = "constant"',
        "            )",
        '            uniform token subdivisionScheme = "none"',
        '            uniform token orientation = "rightHanded"',
        "            uniform bool doubleSided = 0",
        f"            rel material:binding = </{ROOT}/Looks/{mat}>",
        "        }",
    ])


GROUPS = {   # Xform group -> mesh prims (prim name, material)
    "Sidewalk": [("JointBed", "joint_dark")] + [(f"Slabs_{i}", f"concrete_{i}") for i in range(5)] +
                [("Cracks", "cracks"), ("Curb", "curb")],
    "GardenWalks": [("JointBed", "joint_bed")] + [(f"Flagstones_{i}", f"flag_{i}") for i in range(4)] +
                   [("Edging", "sett")],
    "Driveway": [("Gravel", "gravel")],
}
MESH_KEY = {("Sidewalk", "JointBed"): "joint_dark", ("Sidewalk", "Cracks"): "cracks", ("Sidewalk", "Curb"): "curb",
            ("GardenWalks", "JointBed"): "joint_bed", ("GardenWalks", "Edging"): "sett",
            ("Driveway", "Gravel"): "gravel"}


def build(out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261211)
    sw, walks, drive, from_estate = resolve_layout()
    tex = make_textures(out_dir, gravel=bool(drive))

    meshes = {k: Mesh() for k in MATERIALS}
    cracks = meshes["cracks"]
    n_slabs = build_sidewalk(rng, sw, meshes, cracks)
    n_flags = n_setts = 0
    for spec in walks:
        a, b = build_walk(rng, spec, meshes)
        n_flags += a
        n_setts += b
    if drive:
        build_driveway(rng, drive, meshes)

    body = []
    for group, prims in GROUPS.items():
        parts = []
        for prim, mat in prims:
            m = meshes[mat]
            if m.counts:
                parts.append(mesh_usda(prim, mat, m))
        if parts:
            body.append(f'    def Xform "{group}"\n    {{\n' + "\n".join(parts) + "\n    }")
    used = [k for k in MATERIALS if meshes[k].counts]
    looks = '    def Scope "Looks"\n    {\n' + "\n".join(material_usda(k, tex) for k in used) + "\n    }"

    allp = np.concatenate([np.asarray(meshes[k].pts) for k in used])
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    tris = sum(meshes[k].tris() for k in used)
    text = "\n".join([
        "#usda 1.0", "(", f'    defaultPrim = "{ROOT}"', "    metersPerUnit = 1", '    upAxis = "Z"',
        '    doc = "Kazam estate hard landscaping: sidewalk, flagstone walks, driveway. World coordinates."', ")", "",
        f'def Xform "{ROOT}" (', '    kind = "component"', ")", "{",
        looks, *body, "}", ""])
    f = out_dir / "paths.usda"
    f.write_text(text)
    return {
        "files": ["paths.usda"] + [tex[k] for k in sorted(tex)],
        "bbox": {"paths.usda": [[round(float(v), 4) for v in lo], [round(float(v), 4) for v in hi]]},
        "triangles": {"paths.usda": int(tris)},
        "root_prim": f"/{ROOT}",
        "placement": "world origin, no rotation (world coordinates)",
        "counts": {"slabs": n_slabs, "flagstones": n_flags, "setts": n_setts, "driveway": bool(drive)},
        "layout_from_estate_py": from_estate,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "build" / "estate-assets")
    args = ap.parse_args()
    import json
    print(json.dumps(build(args.out), indent=1))
