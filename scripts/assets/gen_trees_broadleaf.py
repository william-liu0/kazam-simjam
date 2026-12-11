"""Generate stylised broadleaf (deciduous) trees for the Kazam estate.

Writes three self-contained USD ASCII files plus three bark textures:

    tree_oak.usda    11 m tall, broad crown ~9 m wide, lowest foliage 3.6 m
    tree_maple.usda   9 m tall, rounder crown ~7 m wide, some warm-tinted clumps
    tree_birch.usda  10 m tall, slender white trunk with dark marks, airy
                     light-green crown, lowest foliage 3.6 m
    trees_broadleaf_bark_{oak,maple,birch}.png   tileable bark textures

How a tree is built (deterministic, fixed seeds):
  1. Leaf-clump centres are scattered inside a crown envelope (hollow core,
     minimum spacing), then fitted so the foliage hits the target height,
     width and lowest-foliage height exactly.
  2. A crooked, tapered trunk with a lobed root flare and bark-bump noise rises
     to the fork (oak, maple) or runs up as a central leader (birch).
  3. Clumps are clustered (k-means) into main limbs, each limb's clumps into
     secondary branches, and every clump gets its own twig: three to four
     levels of tapered, bowed tubes that really feed every clump.
  4. Foliage clumps are noise-displaced icospheres with flattened undersides,
     plus small sprigs breaking the silhouette. Each face is put into a shade
     bucket (dark underneath / mid / light on top, plus warm or yellow accent
     clumps), one mesh + UsdPreviewSurface material per bucket, so the colour
     variation survives in a ray tracer that ignores displayColor. Per-vertex
     displayColor is authored too.

Origin: the base of the trunk on the ground (z = 0); the root flare sinks
8 cm below ground so the tree never floats on uneven terrain. Static scenery:
no physics is authored. Root prim = file stem (/tree_oak, /tree_maple,
/tree_birch), kind = component.

Run on its own:
    uv run --with numpy python scripts/assets/gen_trees_broadleaf.py [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import struct
import zlib

import numpy as np

NAME = "trees_broadleaf"


# --------------------------------------------------------------------------- #
# colour + formatting helpers (private; no usdlib dependency)
# --------------------------------------------------------------------------- #
def _lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _lin3(rgb) -> tuple[float, float, float]:
    return tuple(round(_lin(float(v)), 5) for v in rgb)


def _lin_arr(a: np.ndarray) -> np.ndarray:
    a = np.clip(a, 0.0, 1.0)
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def _vec3s(arr: np.ndarray, nd: int = 4) -> str:
    fmt = f"({{:.{nd}f}}, {{:.{nd}f}}, {{:.{nd}f}})"
    return "[" + ", ".join(fmt.format(*row) for row in np.asarray(arr, float)) + "]"


def _vec2s(arr: np.ndarray, nd: int = 4) -> str:
    fmt = f"({{:.{nd}f}}, {{:.{nd}f}})"
    return "[" + ", ".join(fmt.format(*row) for row in np.asarray(arr, float)) + "]"


def _ints(arr) -> str:
    return "[" + ", ".join(str(int(i)) for i in arr) + "]"


def _c3(rgb) -> str:
    r, g, b = _lin3(rgb)
    return f"({r}, {g}, {b})"


# --------------------------------------------------------------------------- #
# noise
# --------------------------------------------------------------------------- #
def _hash(ix, iy, iz, seed: int) -> np.ndarray:
    h = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263
         + iz.astype(np.int64) * 1440662683 + seed * 2246822519) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return h.astype(np.float64) / 4294967295.0


def _vnoise3(p: np.ndarray, seed: int) -> np.ndarray:
    """Smooth value noise in [-1, 1] for points (n, 3)."""
    p = np.asarray(p, float)
    i = np.floor(p).astype(np.int64)
    f = p - i
    u = f * f * (3.0 - 2.0 * f)
    out = np.zeros(len(p))
    for dx in (0, 1):
        wx = u[:, 0] if dx else 1.0 - u[:, 0]
        for dy in (0, 1):
            wy = u[:, 1] if dy else 1.0 - u[:, 1]
            for dz in (0, 1):
                wz = u[:, 2] if dz else 1.0 - u[:, 2]
                out += wx * wy * wz * _hash(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, seed)
    return out * 2.0 - 1.0


def _fbm3(p: np.ndarray, seed: int, octaves: int = 3) -> np.ndarray:
    tot, amp, freq, norm = 0.0, 1.0, 1.0, 0.0
    for k in range(octaves):
        tot = tot + amp * _vnoise3(p * freq, seed + 17 * k)
        norm += amp
        amp *= 0.5
        freq *= 2.03
    return tot / norm


def _pnoise2(w: int, h: int, cx: int, cy: int, rng: np.random.Generator) -> np.ndarray:
    """Tileable smooth value noise in [0, 1], shape (h, w), cx x cy cells."""
    grid = rng.random((cy, cx))
    x = np.arange(w) * cx / w
    y = np.arange(h) * cy / h
    xi = np.floor(x).astype(int)
    yi = np.floor(y).astype(int)
    xf = x - xi
    yf = y - yi
    u = xf * xf * (3 - 2 * xf)
    v = yf * yf * (3 - 2 * yf)
    x0, x1 = xi % cx, (xi + 1) % cx
    y0, y1 = yi % cy, (yi + 1) % cy
    g00 = grid[y0[:, None], x0[None, :]]
    g10 = grid[y0[:, None], x1[None, :]]
    g01 = grid[y1[:, None], x0[None, :]]
    g11 = grid[y1[:, None], x1[None, :]]
    top = g00 * (1 - u)[None, :] + g10 * u[None, :]
    bot = g01 * (1 - u)[None, :] + g11 * u[None, :]
    return top * (1 - v)[:, None] + bot * v[:, None]


def _pfbm2(w, h, cx, cy, rng, octaves=4):
    tot = np.zeros((h, w))
    amp, norm = 1.0, 0.0
    for k in range(octaves):
        tot += amp * _pnoise2(w, h, cx * 2 ** k, cy * 2 ** k, rng)
        norm += amp
        amp *= 0.5
    return tot / norm


def _smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# --------------------------------------------------------------------------- #
# PNG textures
# --------------------------------------------------------------------------- #
def _write_png(path: pathlib.Path, img: np.ndarray) -> None:
    img = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9))
           + chunk(b"IEND", b""))
    path.write_bytes(png)


def _bark_furrowed(seed: int, base, dark, periods: int, warp: float,
                   plate_cells: int, size: int = 512) -> np.ndarray:
    """Vertical, sinuous furrows between bark plates (oak, maple)."""
    rng = np.random.default_rng(seed)
    w = h = size
    n1 = _pfbm2(w, h, 4, 2, rng, 4)
    n2 = _pfbm2(w, h, 16, 6, rng, 3)
    fine = _pfbm2(w, h, 64, 32, rng, 2)
    u = np.arange(w)[None, :] / w
    ridge = np.abs(np.sin(math.pi * (u * periods + warp * n1)))
    # horizontal breaks between plates
    plates = _pnoise2(w, h, plate_cells, plate_cells * 2, rng)
    brk = _smooth(0.0, 0.08, np.abs(np.sin(math.pi * (np.arange(h)[:, None] / h * plate_cells * 2
                                                      + 1.5 * plates))))
    t = _smooth(0.08, 0.55, ridge * (0.55 + 0.45 * brk) + 0.25 * (n2 - 0.5))
    base = np.array(base)[None, None, :]
    dark = np.array(dark)[None, None, :]
    col = dark * (1 - t[..., None]) + base * t[..., None]
    col *= (0.80 + 0.40 * fine)[..., None]
    # faint lichen/green-grey tint patches
    lich = _smooth(0.62, 0.8, _pfbm2(w, h, 6, 6, rng, 3))[..., None]
    col = col * (1 - 0.25 * lich) + np.array([0.42, 0.45, 0.36])[None, None, :] * 0.25 * lich
    return col


def _bark_birch(seed: int, size: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = h = size
    Y, X = np.mgrid[0:h, 0:w].astype(float)
    tone = _pfbm2(w, h, 6, 6, rng, 4)
    fine = _pfbm2(w, h, 48, 48, rng, 2)
    col = np.empty((h, w, 3))
    white = np.array([0.93, 0.92, 0.88])
    cream = np.array([0.86, 0.82, 0.74])
    t = _smooth(0.45, 0.75, tone)[..., None]
    col[:] = white * (1 - t) + cream * t
    col *= (0.94 + 0.08 * fine)[..., None]
    dark = np.zeros((h, w))
    # lenticels: short horizontal dark dashes
    for _ in range(95):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        hl = rng.uniform(8, 46)
        hh = rng.uniform(1.2, 3.6)
        dx = ((X - cx + w / 2) % w) - w / 2
        dy = ((Y - cy + h / 2) % h) - h / 2
        d = (dx / hl) ** 2 + (dy / hh) ** 2
        dark = np.maximum(dark, rng.uniform(0.55, 0.95) * _smooth(1.0, 0.45, d))
    # a few large ragged black blotches / branch-scar chevrons
    rag = _pfbm2(w, h, 24, 24, rng, 3)
    for _ in range(7):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        hl = rng.uniform(22, 60)
        hh = rng.uniform(9, 22)
        dx = ((X - cx + w / 2) % w) - w / 2
        dy = ((Y - cy + h / 2) % h) - h / 2
        dyc = dy - 0.35 * np.abs(dx)  # chevron
        d = (dx / hl) ** 2 + (dyc / hh) ** 2 + 0.9 * (rag - 0.5)
        dark = np.maximum(dark, _smooth(1.0, 0.55, d))
    black = np.array([0.10, 0.09, 0.08])
    col = col * (1 - dark[..., None]) + black * dark[..., None]
    return col


# --------------------------------------------------------------------------- #
# geometry primitives
# --------------------------------------------------------------------------- #
class _Buf:
    """Accumulates one mesh (points, normals, st, colours, faces)."""

    def __init__(self):
        self.pts, self.nrm, self.st, self.col = [], [], [], []
        self.counts, self.idx = [], []
        self.n = 0
        self.tris = 0

    def add(self, pts, nrm, col, counts, idx, st=None):
        self.pts.append(np.asarray(pts, float))
        self.nrm.append(np.asarray(nrm, float))
        self.col.append(np.asarray(col, float))
        if st is not None:
            self.st.append(np.asarray(st, float))
        self.counts.append(np.asarray(counts, int))
        self.idx.append(np.asarray(idx, int) + self.n)
        self.n += len(pts)
        self.tris += int(np.sum(np.asarray(counts) - 2))

    def arrays(self):
        st = np.concatenate(self.st) if self.st else None
        return (np.concatenate(self.pts), np.concatenate(self.nrm), np.concatenate(self.col),
                np.concatenate(self.counts), np.concatenate(self.idx), st)


def _frames(path: np.ndarray):
    n = len(path)
    T = np.zeros_like(path)
    T[0] = path[1] - path[0]
    T[-1] = path[-1] - path[-2]
    if n > 2:
        T[1:-1] = path[2:] - path[:-2]
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    a = np.array([0.0, 0.0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    N = np.zeros_like(path)
    N0 = np.cross(T[0], a)
    N[0] = N0 / np.linalg.norm(N0)
    for i in range(1, n):
        v = N[i - 1] - np.dot(N[i - 1], T[i]) * T[i]
        ln = np.linalg.norm(v)
        N[i] = v / ln if ln > 1e-9 else N[i - 1]
    B = np.cross(T, N)
    return T, N, B


def _tube(buf: _Buf, path, radii, sides, colour, u_rep=1, v_tile=1.0,
          flare=None, bump=0.0, seed=0, cap=True):
    """Tapered tube along a polyline with vertex st (seam duplicated)."""
    path = np.asarray(path, float)
    radii = np.asarray(radii, float)
    n = len(path)
    T, N, B = _frames(path)
    ang = 2 * math.pi * np.arange(sides + 1) / sides
    d = (np.cos(ang)[None, :, None] * N[:, None, :]
         + np.sin(ang)[None, :, None] * B[:, None, :])          # (n, s+1, 3)
    r = np.repeat(radii[:, None], sides + 1, axis=1)
    if flare is not None:
        r = r * flare(path[:, 2][:, None], ang[None, :])
    pts = path[:, None, :] + r[..., None] * d
    if bump > 0:
        flat = pts.reshape(-1, 3)
        k = 1.0 + bump * _fbm3(flat * 2.2, seed, 2)
        k = k.reshape(n, sides + 1)
        k[:, -1] = k[:, 0]
        pts = path[:, None, :] + (r * k)[..., None] * d
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)]) / v_tile
    st = np.stack(np.broadcast_arrays(u_rep * np.arange(sides + 1)[None, :] / sides,
                                      s[:, None]), axis=-1)
    P = pts.reshape(-1, 3)
    Nn = d.reshape(-1, 3)
    S = st.reshape(-1, 2)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(sides), indexing="ij")
    a = i * (sides + 1) + j
    quads = np.stack([a, a + 1, a + 1 + (sides + 1), a + (sides + 1)], axis=-1).reshape(-1, 4)
    counts = [4] * len(quads)
    idx = list(quads.reshape(-1))
    if cap:
        tip = path[-1] + T[-1] * radii[-1] * 1.6
        P = np.vstack([P, tip])
        Nn = np.vstack([Nn, T[-1]])
        S = np.vstack([S, [u_rep * 0.5, s[-1] + radii[-1] * 1.6 / v_tile]])
        last = (n - 1) * (sides + 1)
        t_idx = len(P) - 1
        for jj in range(sides):
            idx += [last + jj, last + jj + 1, t_idx]
            counts.append(3)
    col = np.tile(np.asarray(colour, float), (len(P), 1))
    buf.add(P, Nn, col, counts, idx, st=S)


_ICO_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _icosphere(level: int):
    if level in _ICO_CACHE:
        return _ICO_CACHE[level]
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t),
         (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
         (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
         (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    verts = [np.array(p, float) / np.linalg.norm(p) for p in v]
    faces = f
    for _ in range(level):
        mid: dict[tuple[int, int], int] = {}

        def m(a, b):
            key = (a, b) if a < b else (b, a)
            if key not in mid:
                p = verts[a] + verts[b]
                verts.append(p / np.linalg.norm(p))
                mid[key] = len(verts) - 1
            return mid[key]

        nf = []
        for a, b, c in faces:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = nf
    V = np.array(verts)
    F = np.array(faces, int)
    # make sure winding is outward
    cen = V[F].mean(axis=1)
    nrm = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flip = np.einsum("ij,ij->i", nrm, cen) < 0
    F[flip] = F[flip][:, ::-1]
    _ICO_CACHE[level] = (V, F)
    return V, F


def _vertex_normals(P, F):
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    vn = np.zeros_like(P)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    return vn


def _kmeans(X: np.ndarray, k: int, rng, iters: int = 25, init=None):
    k = max(1, min(k, len(X)))
    if init is None:
        C = X[rng.choice(len(X), k, replace=False)].copy()
    else:
        C = np.asarray(init, float).copy()
    lab = np.zeros(len(X), int)
    for _ in range(iters):
        d = np.linalg.norm(X[:, None, :] - C[None, :, :], axis=2)
        lab = np.argmin(d, axis=1)
        for c in range(k):
            if np.any(lab == c):
                C[c] = X[lab == c].mean(axis=0)
    return lab, C


def _bowed_path(A, B, nseg, rng, bow, up, wiggle):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    D = B - A
    L = np.linalg.norm(D)
    d = D / L
    rnd = rng.normal(size=3)
    p1 = rnd - np.dot(rnd, d) * d
    p1 /= np.linalg.norm(p1)
    p2 = np.cross(d, p1)
    ph = rng.uniform(0, 2 * math.pi)
    t = np.linspace(0, 1, nseg + 1)[:, None]
    s1 = np.sin(math.pi * t)
    pts = (A + D * t + p1 * bow * L * s1 + np.array([0, 0, 1.0]) * up * L * s1
           + p2 * wiggle * L * np.sin(2 * math.pi * t + ph) * s1)
    return pts


def _closest_t(path, target, tmin, tmax):
    n = len(path)
    ts = np.linspace(0, 1, n)
    ok = (ts >= tmin) & (ts <= tmax)
    if not ok.any():
        ok[-1] = True
    d = np.linalg.norm(path - target, axis=1)
    d[~ok] = np.inf
    i = int(np.argmin(d))
    return i, ts[i]


# --------------------------------------------------------------------------- #
# tree specification
# --------------------------------------------------------------------------- #
SPECS = {
    "tree_oak": dict(
        seed=11, height=11.0, width=9.0, low=3.6,
        trunk_top=3.5, trunk_r=0.36, trunk_r_top=0.27, flare=0.85, lean=(0.10, 0.05),
        attach_min=2.9, slope=0.9, n_limbs=6, leader=False,
        limb_k=0.055, sec_k=0.042, twig_r=(0.03, 0.012),
        limb_bow=0.10, limb_up=0.06, limb_wiggle=0.06, twig_up=0.05,
        n_big=52, big_r=(0.95, 1.45), n_small=42, small_r=(0.42, 0.7),
        env_flat_bottom=0.6, spacing=0.84, hollow=0.5, under=(-0.25, 0.62),
        disp=(0.34, 0.18), flatten=0.6,
        bark_tex="bark_oak", bark_tile=0.9, bark_rgb=(0.33, 0.27, 0.21),
        leaves={"dark": (0.11, 0.20, 0.07), "mid": (0.20, 0.34, 0.10),
                "light": (0.34, 0.49, 0.15)},
        accent=None, accent_frac=0.0,
    ),
    "tree_maple": dict(
        seed=23, height=9.0, width=7.2, low=2.7,
        trunk_top=2.6, trunk_r=0.28, trunk_r_top=0.22, flare=0.6, lean=(-0.06, 0.08),
        attach_min=2.1, slope=0.8, n_limbs=5, leader=True,
        limb_k=0.05, sec_k=0.038, twig_r=(0.026, 0.01),
        limb_bow=0.08, limb_up=0.10, limb_wiggle=0.05, twig_up=0.06,
        n_big=48, big_r=(0.85, 1.3), n_small=46, small_r=(0.4, 0.62),
        env_flat_bottom=0.8, spacing=0.8, hollow=0.40, under=(-0.35, 0.5),
        disp=(0.32, 0.17), flatten=0.64,
        bark_tex="bark_maple", bark_tile=0.8, bark_rgb=(0.42, 0.38, 0.33),
        leaves={"dark": (0.13, 0.24, 0.07), "mid": (0.25, 0.41, 0.11),
                "light": (0.40, 0.55, 0.17)},
        accent={"dark": (0.30, 0.22, 0.07), "mid": (0.62, 0.34, 0.11),
                "light": (0.82, 0.50, 0.17)},
        accent_frac=0.13,
    ),
    "tree_birch": dict(
        seed=37, height=10.0, width=4.8, low=3.6,
        trunk_top=9.0, trunk_r=0.15, trunk_r_top=0.035, flare=0.35, lean=(0.12, -0.05),
        attach_min=3.0, slope=0.75, n_limbs=9, leader=True,
        limb_k=0.034, sec_k=0.026, twig_r=(0.016, 0.006),
        limb_bow=0.07, limb_up=0.12, limb_wiggle=0.05, twig_up=-0.14,
        n_big=34, big_r=(0.45, 0.75), n_small=98, small_r=(0.2, 0.36),
        env_flat_bottom=0.9, spacing=1.25, hollow=0.30, thin=0.6, sprig_out=(1.1, 1.9),
        disp=(0.34, 0.2), flatten=0.7,
        bark_tex="bark_birch", bark_tile=0.7, bark_rgb=(0.90, 0.89, 0.85),
        twig_rgb=(0.30, 0.25, 0.22),
        leaves={"dark": (0.24, 0.38, 0.10), "mid": (0.41, 0.58, 0.17),
                "light": (0.60, 0.74, 0.27)},
        accent={"dark": (0.30, 0.40, 0.10), "mid": (0.55, 0.64, 0.18),
                "light": (0.72, 0.78, 0.30)},
        accent_frac=0.10,
    ),
}


def _scatter_clumps(sp, rng):
    """Clump centres + radii inside a unit crown envelope (fitted later)."""
    n_big = sp["n_big"]
    bigs = []
    tries = 0
    while len(bigs) < n_big and tries < 20000:
        tries += 1
        p = rng.uniform(-1, 1, 3)
        rho = np.linalg.norm(p)
        if rho > 1 or rho < sp["hollow"]:
            continue
        if p[2] < -sp["env_flat_bottom"]:
            continue
        # open, domed underside so the limbs show below the crown
        uz, ur = sp.get("under", (-9.0, 0.0))
        if p[2] < uz + 0.5 * np.hypot(p[0], p[1]) and np.hypot(p[0], p[1]) < ur:
            continue
        # airy crowns: thin the interior
        if rng.random() < sp.get("thin", 0.0) * (1.0 - rho):
            continue
        r = rng.uniform(*sp["big_r"])
        bigs.append((p, r))
    return bigs


def _fit_centres(unit, radii, sp, cz_pad_top, cz_pad_bot, w_pad):
    """Map unit-envelope points to world so foliage spans the target box."""
    u = np.array(unit)
    lo_u, hi_u = u[:, 2].min(), u[:, 2].max()
    top_c = sp["height"] - cz_pad_top
    bot_c = sp["low"] + cz_pad_bot
    z = bot_c + (u[:, 2] - lo_u) / (hi_u - lo_u) * (top_c - bot_c)
    rxy = np.max(np.linalg.norm(u[:, :2], axis=1))
    half = sp["width"] / 2 - w_pad
    xy = u[:, :2] / rxy * half
    return np.column_stack([xy, z])


def _clump_mesh(centre, r, rng, sp, level, seed):
    V, F = _icosphere(level)
    P = V.copy()
    P[:, 2] *= 0.74
    n1 = _fbm3(V * 1.6 + rng.uniform(-50, 50, 3), seed, 3)
    n2 = _vnoise3(V * 5.0 + rng.uniform(-50, 50, 3), seed + 5)
    k = 1.0 + sp["disp"][0] * n1 + sp["disp"][1] * n2
    P = P * k[:, None]
    low = P[:, 2] < 0
    P[low, 2] *= sp["flatten"]
    P = P * r + centre
    return P, F


def _build_tree(stem: str, sp: dict, tex_name: str):
    rng = np.random.default_rng(sp["seed"])
    seed = sp["seed"] * 101
    H = sp["height"]
    # ---------------- foliage clumps -----------------------------------
    bigs = _scatter_clumps(sp, rng)
    unit = [b[0] for b in bigs]
    radii = np.array([b[1] for b in bigs])
    rmax = radii.max()
    centres = _fit_centres(unit, radii, sp, 0.95 * rmax * 0.82 * 1.1, 0.75 * rmax * 0.55, 0.9 * rmax)
    # enforce spacing by relaxing (push apart a few iterations)
    for _ in range(12):
        d = centres[:, None, :] - centres[None, :, :]
        dist = np.linalg.norm(d, axis=2) + np.eye(len(centres)) * 1e3
        want = sp["spacing"] * (radii[:, None] + radii[None, :])
        push = np.clip(want - dist, 0, None) / dist
        centres = centres + 0.25 * np.einsum("ij,ijk->ik", push, d)

    # small sprigs poking out of the crown surface (offsets from a parent)
    sprigs = []
    axis_c = np.array([0.0, 0.0, centres[:, 2].mean()])
    for k in range(sp["n_small"]):
        i = int(rng.integers(len(centres)))
        c, r = centres[i], radii[i]
        out = c - axis_c
        out[2] *= 0.6
        out = out / max(np.linalg.norm(out), 1e-6)
        dirv = out + rng.normal(0, 0.7, 3)
        dirv /= np.linalg.norm(dirv)
        if dirv[2] < -0.3:
            dirv[2] = -dirv[2] * 0.4
            dirv /= np.linalg.norm(dirv)
        sr = rng.uniform(*sp["small_r"])
        sprigs.append((i, dirv * r * rng.uniform(*sp.get("sprig_out", (0.85, 1.05))), sr))
    # local (centre-relative) clump geometry, fixed from here on
    local = [_clump_mesh(np.zeros(3), radii[i], rng, sp, 2, seed + 1000 + i)
             for i in range(len(centres))]
    local += [_clump_mesh(np.zeros(3), sr, rng, sp, 1, seed + 5000 + k)
              for k, (_, _, sr) in enumerate(sprigs)]

    def clump_centres(cen):
        return np.vstack([cen] + [cen[i] + off for i, off, _ in sprigs]) if sprigs else cen

    # fit: foliage spans z low..height and the target width exactly
    def measure():
        allc = clump_centres(centres)
        lo = np.min([c + P.min(axis=0) for c, (P, _) in zip(allc, local)], axis=0)
        hi = np.max([c + P.max(axis=0) for c, (P, _) in zip(allc, local)], axis=0)
        return lo, hi

    for _ in range(8):
        lo, hi = measure()
        a = (H - sp["low"]) / (hi[2] - lo[2])
        centres[:, 2] = lo[2] + (centres[:, 2] - lo[2]) * a
        lo, hi = measure()
        centres[:, 2] += sp["low"] - lo[2]
        lo, hi = measure()
        mid = 0.5 * (lo[:2] + hi[:2])
        wcur = max(hi[0] - lo[0], hi[1] - lo[1])
        s = sp["width"] / wcur
        centres[:, :2] = (centres[:, :2] - mid) * s + mid * 0.3
    clump_list = [(c, P, F) for c, (P, F) in zip(clump_centres(centres), local)]
    n_big_final = len(centres)

    trunk_top = sp["trunk_top"]

    # ---------------- trunk ------------------------------------------
    zs = [-0.08, 0.0, 0.06, 0.14, 0.26, 0.42, 0.65, 0.95]
    while zs[-1] < trunk_top - 0.05:
        zs.append(min(trunk_top, zs[-1] + (0.35 if trunk_top < 5 else 0.5)))
    zs = np.array(zs)
    zf = np.clip(zs / trunk_top, 0, 1)
    ph1, ph2 = rng.uniform(0, 2 * math.pi, 2)
    lx, ly = sp["lean"]
    tx = lx * zf ** 1.5 + 0.06 * (np.sin(zs * 1.1 + ph1) - math.sin(ph1)) * zf
    ty = ly * zf ** 1.5 + 0.06 * (np.sin(zs * 0.9 + ph2) - math.sin(ph2)) * zf
    trunk_path = np.column_stack([tx, ty, zs])
    tr = sp["trunk_r"] + (sp["trunk_r_top"] - sp["trunk_r"]) * zf ** (0.8 if sp["leader"] and trunk_top > 5 else 1.0)
    F_ = sp["flare"]
    fph = rng.uniform(0, 2 * math.pi)

    def flare(z, a):
        lob = (0.5 + 0.5 * np.cos(5 * a + fph + 0.6 * np.sin(3 * a))) ** 1.5
        return 1.0 + F_ * np.exp(-np.maximum(z, 0.0) / 0.38) * (0.30 + 0.70 * lob)

    def trunk_at(z):
        z = float(np.clip(z, 0, trunk_top))
        i = int(np.searchsorted(zs, z))
        i = min(max(i, 1), len(zs) - 1)
        t = (z - zs[i - 1]) / max(zs[i] - zs[i - 1], 1e-9)
        p = trunk_path[i - 1] * (1 - t) + trunk_path[i] * t
        r = tr[i - 1] * (1 - t) + tr[i] * t
        return p, r

    bark = _Buf()
    twigs = _Buf()  # birch: dark fine branches; others: same bark material
    bark_lin = np.array(_lin3(sp["bark_rgb"]))
    twig_rgb = sp.get("twig_rgb", sp["bark_rgb"])
    twig_lin = np.array(_lin3(twig_rgb))
    u_rep = max(1, round(2 * math.pi * sp["trunk_r"] / sp["bark_tile"]))
    _tube(bark, trunk_path, tr, 14, bark_lin, u_rep=u_rep, v_tile=sp["bark_tile"],
          flare=flare, bump=0.05, seed=seed + 1, cap=not sp["leader"] or trunk_top < 5)

    # ---------------- limbs ------------------------------------------
    n_l = sp["n_limbs"]
    feat = centres * np.array([1.0, 1.0, 0.55])
    az0 = rng.uniform(0, 2 * math.pi)
    rr = 0.5 * sp["width"] / 2
    zc = centres[:, 2].mean()
    if sp["leader"] and trunk_top > 5:   # birch: tiers along the leader
        init = []
        for k in range(n_l):
            a = az0 + k * 2.39996
            z = sp["low"] + 1.0 + (H - sp["low"] - 2.0) * (k + 0.5) / n_l
            init.append([rr * math.cos(a), rr * math.sin(a), z * 0.55])
    else:
        init = [[rr * math.cos(az0 + 2 * math.pi * k / n_l), rr * math.sin(az0 + 2 * math.pi * k / n_l),
                 zc * 0.55] for k in range(n_l)]
    leader_lab = None
    if sp["leader"] and trunk_top < 5:   # maple: one upright central limb
        init.append([0.0, 0.0, (H - 1.5) * 0.55])
        leader_lab = len(init) - 1
    lab, _ = _kmeans(feat, len(init), rng, init=init)

    twig_jobs = []
    for li in range(len(init)):
        members = np.where(lab == li)[0]
        if len(members) == 0:
            continue
        cen = centres[members].mean(axis=0)
        dxy = np.linalg.norm(cen[:2])
        z_att = cen[2] - dxy * sp["slope"]
        if li == leader_lab:
            z_att = trunk_top - 0.1
        z_att = float(np.clip(z_att, sp["attach_min"], trunk_top - 0.05))
        if not sp["leader"] or trunk_top < 5:
            z_att = min(z_att, trunk_top - rng.uniform(0.0, 0.5))
        A, r_par = trunk_at(z_att)
        r_l = min(sp["limb_k"] * math.sqrt(len(members)) + 0.02, 0.8 * r_par)
        Bp = A + 0.85 * (cen - A)
        nseg = 8 if np.linalg.norm(Bp - A) > 2.5 else 6
        lpath = _bowed_path(A, Bp, nseg, rng, sp["limb_bow"], sp["limb_up"], sp["limb_wiggle"])
        tt = np.linspace(0, 1, nseg + 1)
        lrad = r_l * (1 - 0.6 * tt)
        _tube(bark, lpath, lrad, 9 if r_l > 0.07 else 7, bark_lin,
              u_rep=max(1, round(2 * math.pi * r_l / sp["bark_tile"])), v_tile=sp["bark_tile"],
              bump=0.04, seed=seed + 7 + li)
        # secondary branches toward sub-clusters
        m = max(1, int(math.ceil(len(members) / 3.5)))
        sub_lab, _ = _kmeans(centres[members], m, rng)
        for si in range(m):
            sm = members[sub_lab == si]
            if len(sm) == 0:
                continue
            scen = centres[sm].mean(axis=0)
            i_att, t_att = _closest_t(lpath, scen, 0.3, 1.0)
            S0 = lpath[i_att]
            r_s = min(sp["sec_k"] * math.sqrt(len(sm)) + 0.012, 0.8 * lrad[i_att])
            S1 = S0 + 0.8 * (scen - S0)
            if np.linalg.norm(S1 - S0) < 0.4:
                S1 = S0 + (scen - S0)
            spath = _bowed_path(S0, S1, 5, rng, 0.08, sp["limb_up"] * 0.8, 0.05)
            srad = r_s * (1 - 0.6 * np.linspace(0, 1, 6))
            tgt = twigs if sp.get("twig_rgb") and r_s < 0.05 else bark
            col = twig_lin if tgt is twigs else bark_lin
            _tube(tgt, spath, srad, 6, col, u_rep=1, v_tile=sp["bark_tile"])
            for ci in sm:
                twig_jobs.append((spath, srad, ci))

    # ---------------- twigs, one per clump -----------------------------
    r0, r1 = sp["twig_r"]
    # fine twig from each parent clump out to its sprig
    tgt = twigs if sp.get("twig_rgb") else bark
    for k, (i, off, sr) in enumerate(sprigs):
        a0 = centres[i]
        b0 = centres[i] + off * (1.0 - 0.4 * sr / max(np.linalg.norm(off), 1e-6))
        if np.linalg.norm(b0 - a0) < 0.3:
            continue
        tpath = _bowed_path(a0, b0, 2, rng, 0.08, sp["twig_up"], 0.0)
        _tube(tgt, tpath, np.array([r1 * 1.4, r1 * 1.1, r1 * 0.7]), 4,
              twig_lin if tgt is twigs else bark_lin, u_rep=1, v_tile=sp["bark_tile"])
    for spath, srad, ci in twig_jobs:
        c = centres[ci]
        i_att, _ = _closest_t(spath, c, 0.35, 1.0)
        T0 = spath[i_att]
        end = c - 0.25 * radii[ci] * (c - T0) / max(np.linalg.norm(c - T0), 1e-6)
        if np.linalg.norm(end - T0) < 0.25:
            continue
        tpath = _bowed_path(T0, end, 3, rng, 0.1, sp["twig_up"], 0.06)
        rr0 = min(r0, 0.8 * srad[i_att])
        trad = np.linspace(rr0, r1, 4)
        tgt = twigs if sp.get("twig_rgb") else bark
        _tube(tgt, tpath, trad, 4, twig_lin if tgt is twigs else bark_lin,
              u_rep=1, v_tile=sp["bark_tile"])

    # ---------------- foliage meshes -----------------------------------
    names = ["dark", "mid", "light"]
    pal = {k: sp["leaves"][k] for k in names}
    if sp["accent"]:
        for k in names:
            pal["warm_" + k] = sp["accent"][k]
    leaf_bufs = {k: _Buf() for k in pal}
    crown_z0, crown_z1 = sp["low"], H

    accent_set = set()
    if sp["accent"]:
        n_acc = int(round(sp["accent_frac"] * len(clump_list)))
        # prefer upper / outer clumps for warm tint
        score = np.array([c[0][2] / H - (0.7 if j < n_big_final else 0.0)
                          + 0.3 * np.linalg.norm(c[0][:2]) / (sp["width"] / 2)
                          + rng.uniform(0, 1.2) for j, c in enumerate(clump_list)])
        accent_set = set(np.argsort(-score)[:n_acc].tolist())

    for ci, (c, Pl, Fc) in enumerate(clump_list):
        P = Pl + c
        Nv = _vertex_normals(P, Fc)
        fc = P[Fc].mean(axis=1)
        fn = np.cross(P[Fc[:, 1]] - P[Fc[:, 0]], P[Fc[:, 2]] - P[Fc[:, 0]])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        zfrac = (fc[:, 2] - crown_z0) / (crown_z1 - crown_z0)
        radial = np.linalg.norm(c[:2]) / (sp["width"] / 2)
        bias = rng.uniform(-0.15, 0.15) + 0.15 * (radial - 0.5)
        sc = (0.62 * fn[:, 2] + 0.45 * (zfrac - 0.45) + 0.28 * _vnoise3(fc * 2.5, seed + 3)
              + bias)
        bucket = np.where(sc < -0.12, 0, np.where(sc > 0.32, 2, 1))
        prefix = "warm_" if ci in accent_set else ""
        vjit = 0.88 + 0.24 * (0.5 + 0.5 * _vnoise3(P * 3.1, seed + 9))
        for b in range(3):
            sel = np.where(bucket == b)[0]
            if len(sel) == 0:
                continue
            key = prefix + names[b]
            faces = Fc[sel]
            used, inv = np.unique(faces.reshape(-1), return_inverse=True)
            base = np.array(_lin3(pal[key]))
            col = base[None, :] * vjit[used][:, None]
            leaf_bufs[key].add(P[used], Nv[used], col, [3] * len(sel), inv)

    return bark, twigs, leaf_bufs, pal


# --------------------------------------------------------------------------- #
# USDA writing
# --------------------------------------------------------------------------- #
def _mesh_usda(name, buf: _Buf, mat_path, indent="        ", with_st=False):
    P, N, C, counts, idx, st = buf.arrays()
    lo, hi = P.min(axis=0), P.max(axis=0)
    i2 = indent + "    "
    s = [f'{indent}def Mesh "{name}" (',
         f'{i2}prepend apiSchemas = ["MaterialBindingAPI"]',
         f"{indent})",
         f"{indent}{{",
         f"{i2}uniform bool doubleSided = 0",
         f"{i2}float3[] extent = [({lo[0]:.4f}, {lo[1]:.4f}, {lo[2]:.4f}), ({hi[0]:.4f}, {hi[1]:.4f}, {hi[2]:.4f})]",
         f"{i2}int[] faceVertexCounts = {_ints(counts)}",
         f"{i2}int[] faceVertexIndices = {_ints(idx)}",
         f"{i2}rel material:binding = <{mat_path}>",
         f'{i2}normal3f[] normals = {_vec3s(N, 3)} (',
         f'{i2}    interpolation = "vertex"',
         f"{i2})",
         f"{i2}point3f[] points = {_vec3s(P, 4)}",
         f'{i2}color3f[] primvars:displayColor = {_vec3s(C, 3)} (',
         f'{i2}    interpolation = "vertex"',
         f"{i2})"]
    if with_st and st is not None:
        s += [f'{i2}texCoord2f[] primvars:st = {_vec2s(st, 4)} (',
              f'{i2}    interpolation = "vertex"',
              f"{i2})"]
    s += [f'{i2}uniform token subdivisionScheme = "none"',
          f"{indent}}}"]
    return "\n".join(s), (lo, hi), buf.tris


def _material_usda(root, name, rgb, roughness, tex=None, indent="        "):
    i2 = indent + "    "
    i3 = i2 + "    "
    path = f"/{root}/Looks/{name}"
    lin = _lin3(rgb)
    s = [f'{indent}def Material "{name}"',
         f"{indent}{{",
         f"{i2}token outputs:surface.connect = <{path}/Surface.outputs:surface>",
         f'{i2}def Shader "Surface"',
         f"{i2}{{",
         f'{i3}uniform token info:id = "UsdPreviewSurface"']
    if tex:
        s.append(f"{i3}color3f inputs:diffuseColor.connect = <{path}/BarkTex.outputs:rgb>")
    else:
        s.append(f"{i3}color3f inputs:diffuseColor = ({lin[0]}, {lin[1]}, {lin[2]})")
    s += [f"{i3}float inputs:metallic = 0",
          f"{i3}float inputs:roughness = {roughness}",
          f"{i3}token outputs:surface",
          f"{i2}}}"]
    if tex:
        s += [f'{i2}def Shader "BarkTex"',
              f"{i2}{{",
              f'{i3}uniform token info:id = "UsdUVTexture"',
              f"{i3}float4 inputs:fallback = ({lin[0]}, {lin[1]}, {lin[2]}, 1)",
              f"{i3}asset inputs:file = @./{tex}@",
              f'{i3}token inputs:sourceColorSpace = "sRGB"',
              f"{i3}float2 inputs:st.connect = <{path}/StReader.outputs:result>",
              f'{i3}token inputs:wrapS = "repeat"',
              f'{i3}token inputs:wrapT = "repeat"',
              f"{i3}float3 outputs:rgb",
              f"{i2}}}",
              f'{i2}def Shader "StReader"',
              f"{i2}{{",
              f'{i3}uniform token info:id = "UsdPrimvarReader_float2"',
              f'{i3}string inputs:varname = "st"',
              f"{i3}float2 outputs:result",
              f"{i2}}}"]
    s.append(f"{indent}}}")
    return "\n".join(s)


def _write_tree(out_dir: pathlib.Path, stem: str, sp: dict, tex_file: str):
    bark, twigs, leaf_bufs, pal = _build_tree(stem, sp, tex_file)
    mats = [_material_usda(stem, "Bark", sp["bark_rgb"], 0.92, tex=tex_file)]
    if twigs.n:
        mats.append(_material_usda(stem, "Twigs", sp["twig_rgb"], 0.9))
    for k, rgb in pal.items():
        mats.append(_material_usda(stem, "Leaves_" + k, rgb, 0.6))
    wood_meshes = []
    tris = 0
    lo = np.array([np.inf] * 3)
    hi = -lo
    txt, (a, b), t = _mesh_usda("Bark", bark, f"/{stem}/Looks/Bark", with_st=True)
    wood_meshes.append(txt)
    tris += t
    lo, hi = np.minimum(lo, a), np.maximum(hi, b)
    if twigs.n:
        txt, (a, b), t = _mesh_usda("Twigs", twigs, f"/{stem}/Looks/Twigs", with_st=True)
        wood_meshes.append(txt)
        tris += t
        lo, hi = np.minimum(lo, a), np.maximum(hi, b)
    leaf_meshes = []
    flo = np.array([np.inf] * 3)
    fhi = -flo
    for k, buf in leaf_bufs.items():
        if buf.n == 0:
            continue
        txt, (a, b), t = _mesh_usda("Leaves_" + k, buf, f"/{stem}/Looks/Leaves_" + k)
        leaf_meshes.append(txt)
        tris += t
        lo, hi = np.minimum(lo, a), np.maximum(hi, b)
        flo, fhi = np.minimum(flo, a), np.maximum(fhi, b)
    doc = [
        "#usda 1.0",
        "(",
        f'    defaultPrim = "{stem}"',
        "    metersPerUnit = 1",
        '    upAxis = "Z"',
        f'    doc = "Kazam estate broadleaf tree {stem} (generated by scripts/assets/gen_trees_broadleaf.py)"',
        ")",
        "",
        f'def Xform "{stem}" (',
        '    kind = "component"',
        ")",
        "{",
        '    def Scope "Looks"',
        "    {",
        "\n".join(mats),
        "    }",
        "",
        '    def Xform "Wood"',
        "    {",
        "\n".join(wood_meshes),
        "    }",
        "",
        '    def Xform "Foliage"',
        "    {",
        "\n".join(leaf_meshes),
        "    }",
        "}",
        "",
    ]
    path = out_dir / f"{stem}.usda"
    path.write_text("\n".join(doc))
    bbox = [[round(float(v), 3) for v in lo], [round(float(v), 3) for v in hi]]
    fbox = [[round(float(v), 3) for v in flo], [round(float(v), 3) for v in fhi]]
    return path.name, bbox, fbox, tris


def build(out_dir: pathlib.Path) -> dict:
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tex = {
        "bark_oak": _bark_furrowed(101, (0.36, 0.30, 0.24), (0.10, 0.08, 0.07), 7, 0.55, 5),
        "bark_maple": _bark_furrowed(202, (0.48, 0.44, 0.39), (0.20, 0.17, 0.15), 5, 0.8, 7),
        "bark_birch": _bark_birch(303),
    }
    tex_files = {}
    for k, img in tex.items():
        fn = f"{NAME}_{k}.png"
        _write_png(out_dir / fn, img)
        tex_files[k] = fn
    files, bbox, tris, foliage = [], {}, {}, {}
    for stem, sp in SPECS.items():
        fname, bb, fb, t = _write_tree(out_dir, stem, sp, tex_files[sp["bark_tex"]])
        files.append(fname)
        bbox[fname] = bb
        tris[fname] = t
        foliage[fname] = fb
    return {
        "files": files + sorted(tex_files.values()),
        "usd": files,
        "textures": sorted(tex_files.values()),
        "bbox": bbox,
        "foliage_bbox": foliage,
        "triangles": tris,
        "root_prims": {f: "/" + f[:-5] for f in files},
        "origin": "base of trunk on the ground (z=0); root flare sinks to z=-0.08",
        "physics": "none (static scenery)",
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=pathlib.Path,
                    default=pathlib.Path(__file__).resolve().parents[2] / "build" / "estate-assets")
    args = ap.parse_args()
    print(json.dumps(build(args.out), indent=2))
