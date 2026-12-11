"""Generate the woods-floor detail assets for the Kazam estate.

Files (one flat directory, each with one root Xform named after its stem):
  log.usda          fallen mossy log, 2.5 m along local x, 0.35 m thick, bark
                    furrows, a splintered broken end (+x), an old saw-cut end
                    with rings (-x), branch stubs and bracket fungi
  stump.usda        0.5 m cut stump with flared base, roots, growth rings on top,
                    moss and a cluster of small mushrooms
  fern.usda         clump of arching fronds, 0.7 m across, plus fiddleheads
  rock_big.usda     1.2 m weathered boulder (cleavage facets, moss, lichen)
  debris_pile.usda  tidy heap 1.4 m across, 0.30 m high (branches, twigs,
                    leaves, stones) with a flat top; carries an invisible
                    convex-hull collider (purpose guide) so dropped sticks and
                    stones come to rest on top of it
  bush_wild.usda    1.5 m of wild undergrowth: lumpy mixed greens, bramble canes
                    with leaves and berries, grass tufts

Origins: centre of the footprint, on the ground (z = 0), Z up, metres.
Everything is procedural and deterministic (fixed seeds). Standard library plus
numpy only; private USDA helpers (no usdlib dependency).

    uv run --with numpy python scripts/assets/gen_woods.py [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib

import numpy as np

NAME = "woods"

TAU = 2.0 * math.pi
UP = np.array([0.0, 0.0, 1.0])

# name -> (sRGB diffuse, roughness, specular-ish metallic 0)
MATS: dict[str, tuple[tuple[float, float, float], float]] = {
    "bark": ((0.30, 0.24, 0.18), 0.92),
    "bark_dark": ((0.21, 0.16, 0.12), 0.95),
    "bark_grey": ((0.40, 0.36, 0.31), 0.9),
    "wood_broken": ((0.72, 0.60, 0.42), 0.85),
    "wood_light": ((0.70, 0.55, 0.36), 0.8),
    "wood_dark": ((0.52, 0.38, 0.23), 0.85),
    "wood_rot": ((0.22, 0.15, 0.09), 0.95),
    "moss": ((0.30, 0.45, 0.12), 0.97),
    "moss_dark": ((0.20, 0.32, 0.09), 0.97),
    "fungus_top": ((0.55, 0.40, 0.24), 0.7),
    "fungus_under": ((0.88, 0.82, 0.68), 0.8),
    "mush_cap": ((0.70, 0.36, 0.14), 0.55),
    "mush_stem": ((0.90, 0.85, 0.72), 0.7),
    "fern": ((0.24, 0.50, 0.14), 0.75),
    "fern_dark": ((0.15, 0.36, 0.10), 0.75),
    "fern_old": ((0.55, 0.55, 0.20), 0.8),
    "fern_stem": ((0.32, 0.36, 0.14), 0.8),
    "crown": ((0.30, 0.20, 0.11), 0.95),
    "rock": ((0.52, 0.51, 0.48), 0.88),
    "rock_light": ((0.64, 0.62, 0.58), 0.85),
    "rock_dark": ((0.33, 0.32, 0.31), 0.92),
    "lichen": ((0.72, 0.74, 0.55), 0.95),
    "litter": ((0.36, 0.25, 0.14), 0.95),
    "litter_dark": ((0.22, 0.15, 0.09), 0.97),
    "leaf_brown": ((0.48, 0.30, 0.13), 0.8),
    "leaf_orange": ((0.78, 0.42, 0.12), 0.75),
    "leaf_yellow": ((0.80, 0.64, 0.20), 0.75),
    "leaf_red": ((0.50, 0.17, 0.10), 0.8),
    "stone": ((0.50, 0.48, 0.45), 0.85),
    "stone_dark": ((0.34, 0.33, 0.32), 0.9),
    "leaf_green": ((0.20, 0.40, 0.11), 0.7),
    "leaf_olive": ((0.33, 0.40, 0.14), 0.75),
    "leaf_bluegreen": ((0.14, 0.33, 0.20), 0.7),
    "leaf_yellowgreen": ((0.42, 0.55, 0.16), 0.7),
    "cane": ((0.36, 0.20, 0.17), 0.7),
    "berry_black": ((0.08, 0.04, 0.10), 0.3),
    "berry_red": ((0.62, 0.08, 0.08), 0.35),
    "grass": ((0.36, 0.52, 0.16), 0.8),
    "grass_dry": ((0.62, 0.56, 0.32), 0.85),
}


# --------------------------------------------------------------------------- #
# small math helpers
# --------------------------------------------------------------------------- #
def _lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _lin3(rgb) -> tuple[float, float, float]:
    return tuple(round(_lin(v), 5) for v in rgb)


def _norm(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def _smoothstep(a: float, b: float, x):
    t = np.clip((np.asarray(x, dtype=float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class Noise:
    """Smooth 3D noise: a sum of random plane waves (unit variance)."""

    def __init__(self, seed: int, freq: float = 1.0, n: int = 24):
        rng = np.random.default_rng(seed)
        d = _norm(rng.normal(size=(n, 3)))
        self.k = d * (freq * rng.uniform(0.6, 1.5, size=(n, 1)))
        self.ph = rng.uniform(0.0, TAU, n)
        self.s = math.sqrt(2.0 / n)

    def __call__(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        return np.sin(p @ self.k.T + self.ph).sum(-1) * self.s


def fbm(seed: int, freq: float, octaves: int = 3, gain: float = 0.5):
    layers = [Noise(seed + 101 * o, freq * 2.0**o) for o in range(octaves)]
    amps = [gain**o for o in range(octaves)]
    tot = math.sqrt(sum(a * a for a in amps))

    def f(p):
        return sum(a * n(p) for a, n in zip(amps, layers)) / tot

    return f


def frames(path: np.ndarray):
    """Parallel-transport frames (T, N, B) along a polyline."""
    T = _norm(np.gradient(path, axis=0))
    a = UP if abs(T[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    N = np.zeros_like(path)
    n = a - np.dot(a, T[0]) * T[0]
    N[0] = n / np.linalg.norm(n)
    for i in range(1, len(path)):
        n = N[i - 1] - np.dot(N[i - 1], T[i]) * T[i]
        ln = np.linalg.norm(n)
        N[i] = n / ln if ln > 1e-9 else N[i - 1]
    B = np.cross(T, N)
    return T, N, B


def orient_outward(pts: np.ndarray, faces: list) -> list:
    """Flip every face if the (closed-ish) mesh has negative signed volume."""
    c = pts.mean(0)
    vol = 0.0
    for f in faces:
        for k in range(1, len(f) - 1):
            vol += np.dot(pts[f[0]] - c, np.cross(pts[f[k]] - c, pts[f[k + 1]] - c))
    return faces if vol >= 0 else [tuple(reversed(f)) for f in faces]


def vertex_normals(pts: np.ndarray, faces: list) -> np.ndarray:
    acc = np.zeros_like(pts)
    for f in faces:
        p0 = pts[f[0]]
        for k in range(1, len(f) - 1):
            n = np.cross(pts[f[k]] - p0, pts[f[k + 1]] - p0)
            acc[f[0]] += n
            acc[f[k]] += n
            acc[f[k + 1]] += n
    return _norm(acc)


# --------------------------------------------------------------------------- #
# mesh building blocks; each returns (pts (N,3) array, faces list of tuples)
# --------------------------------------------------------------------------- #
def grid_faces(rows: int, cols: int, closed: bool = True, base: int = 0) -> list:
    """Quads joining `rows` rings of `cols` vertices (row-major)."""
    out = []
    cc = cols if closed else cols - 1
    for i in range(rows - 1):
        for j in range(cc):
            j1 = (j + 1) % cols
            out.append((base + i * cols + j, base + i * cols + j1,
                        base + (i + 1) * cols + j1, base + (i + 1) * cols + j))
    return out


def tube(path, radii, sides, rfunc=None, ang0=0.0):
    """Generalised cylinder. rfunc(base_pts (M,S,3), dirs (M,S,3)) -> scale (M,S).
    Returns pts, faces, dirs (M,S,3), (T, N, B)."""
    path = np.asarray(path, dtype=float)
    radii = np.asarray(radii, dtype=float)
    T, N, B = frames(path)
    ang = ang0 + TAU * np.arange(sides) / sides
    dirs = (np.cos(ang)[None, :, None] * N[:, None, :]
            + np.sin(ang)[None, :, None] * B[:, None, :])
    base = path[:, None, :] + dirs * radii[:, None, None]
    scale = rfunc(base, dirs) if rfunc is not None else 1.0
    pts = path[:, None, :] + dirs * (radii[:, None] * scale)[..., None]
    return pts.reshape(-1, 3), grid_faces(len(path), sides), dirs, (T, N, B)


def cap(ring_idx: list, center_idx: int, facing_end: bool) -> list:
    """Triangle fan closing a ring. facing_end=True faces along +T of the tube."""
    s = len(ring_idx)
    out = []
    for j in range(s):
        a, b = ring_idx[j], ring_idx[(j + 1) % s]
        out.append((a, b, center_idx) if facing_end else (b, a, center_idx))
    return out


def lathe(profile, sides, center=(0.0, 0.0, 0.0), ang0=0.0):
    """Revolve [(r, z), ...] (top to bottom or bottom to top) around z.
    Points with r == 0 become single pole vertices."""
    c = np.asarray(center, dtype=float)
    pts: list = []
    rings: list = []
    for r, z in profile:
        if r < 1e-7:
            rings.append([len(pts)])
            pts.append(c + [0.0, 0.0, z])
        else:
            idx = []
            for j in range(sides):
                a = ang0 + TAU * j / sides
                idx.append(len(pts))
                pts.append(c + [r * math.cos(a), r * math.sin(a), z])
            rings.append(idx)
    faces = []
    for ra, rb in zip(rings[:-1], rings[1:]):
        if len(ra) == 1 and len(rb) == 1:
            continue
        if len(ra) == 1:
            for j in range(sides):
                faces.append((ra[0], rb[(j + 1) % sides], rb[j]))
        elif len(rb) == 1:
            for j in range(sides):
                faces.append((ra[j], ra[(j + 1) % sides], rb[0]))
        else:
            for j in range(sides):
                j1 = (j + 1) % sides
                faces.append((ra[j], ra[j1], rb[j1], rb[j]))
    pts = np.array(pts)
    return pts, orient_outward(pts, faces)


def icosphere(subdiv: int):
    t = (1.0 + 5 ** 0.5) / 2.0
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
         (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    verts = [np.array(p, dtype=float) / np.linalg.norm(p) for p in v]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9),
             (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2),
             (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
             (8, 6, 7), (9, 8, 1)]
    for _ in range(subdiv):
        cache: dict = {}

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]

        nf = []
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = nf
    return np.array(verts), faces


def leaf5(base, d, side, length, width, fold=0.25, droop=0.0, curl=0.0):
    """5-vertex folded leaf (4 tris): base, left, centre, right, tip."""
    base = np.asarray(base, dtype=float)
    d = _norm(np.asarray(d, dtype=float))
    side = np.asarray(side, dtype=float)
    side = _norm(side - np.dot(side, d) * d)
    n = np.cross(d, side)
    if n[2] < 0:
        n = -n
    m = base + d * (0.45 * length)
    tip = base + d * length - UP * droop + n * curl
    left = m + side * (0.5 * width) - n * (fold * width * 0.5)
    right = m - side * (0.5 * width) - n * (fold * width * 0.5)
    pts = np.array([base, left, m + n * 0.0, right, tip])
    faces = [(0, 2, 1), (0, 3, 2), (1, 2, 4), (2, 3, 4)]
    return pts, faces


# --------------------------------------------------------------------------- #
# mesh accumulator + USDA writer
# --------------------------------------------------------------------------- #
class Asset:
    def __init__(self, stem: str):
        self.stem = stem
        self.groups: dict[str, list] = {}  # mat -> [pts list, normals list, faces list]
        self.double_sided: set[str] = set()
        self.collider = None  # (pts, faces)

    def add(self, mat, pts, faces, normals=None, double_sided=False):
        pts = np.asarray(pts, dtype=float)
        if normals is None:
            normals = vertex_normals(pts, faces)
        g = self.groups.setdefault(mat, [[], [], []])
        off = sum(len(p) for p in g[0])
        g[0].append(pts)
        g[1].append(np.asarray(normals, dtype=float))
        g[2].extend(tuple(i + off for i in f) for f in faces)
        if double_sided:
            self.double_sided.add(mat)

    def add_split(self, pts, faces, face_mats, normals=None, double_sided=False):
        """Add one mesh whose faces go to different materials (shared normals)."""
        pts = np.asarray(pts, dtype=float)
        if normals is None:
            normals = vertex_normals(pts, faces)
        by: dict[str, list] = {}
        for f, m in zip(faces, face_mats):
            by.setdefault(m, []).append(f)
        for m, fs in by.items():
            used = sorted({i for f in fs for i in f})
            remap = {o: k for k, o in enumerate(used)}
            self.add(m, pts[used], [tuple(remap[i] for i in f) for f in fs],
                     normals[used], double_sided)

    def fit(self, max_xy: float | None = None) -> None:
        """Centre the footprint on the origin (xy) and optionally scale uniformly
        so the larger horizontal extent is at most max_xy (z stays on ground)."""
        lo, hi = self.bbox()
        c = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0.0])
        s = 1.0
        if max_xy is not None:
            s = min(1.0, max_xy / max(hi[0] - lo[0], hi[1] - lo[1]))
        for g in self.groups.values():
            g[0] = [(q - c) * s for q in g[0]]
        if self.collider is not None:
            self.collider = ((self.collider[0] - c) * s, self.collider[1])

    def triangles(self) -> int:
        n = sum(len(f) - 2 for g in self.groups.values() for f in g[2])
        if self.collider is not None:
            n += sum(len(f) - 2 for f in self.collider[1])
        return n

    def bbox(self):
        allp = np.concatenate([np.concatenate(g[0]) for g in self.groups.values()])
        return allp.min(0), allp.max(0)

    def write(self, out_dir: pathlib.Path) -> pathlib.Path:
        s = self.stem
        L = ['#usda 1.0', '(', f'    defaultPrim = "{s}"', '    metersPerUnit = 1',
             '    upAxis = "Z"', ')', '', f'def Xform "{s}" (', '    kind = "component"',
             ')', '{']
        lo, hi = self.bbox()
        L.append(f'    float3[] extentsHint = [{_v3(lo)}, {_v3(hi)}]')
        L += ['    def Scope "Looks"', '    {']
        for m in self.groups:
            rgb, rough = MATS[m]
            L += [f'        def Material "{m}"', '        {',
                  f'            token outputs:surface.connect = </{s}/Looks/{m}/PBR.outputs:surface>',
                  '            def Shader "PBR"', '            {',
                  '                uniform token info:id = "UsdPreviewSurface"',
                  f'                color3f inputs:diffuseColor = {_v3(_lin3(rgb), 5)}',
                  '                float inputs:metallic = 0',
                  f'                float inputs:roughness = {rough}',
                  '                token outputs:surface', '            }', '        }']
        L += ['    }', '', '    def Xform "Geom"', '    {']
        for m, (plist, nlist, faces) in self.groups.items():
            pts = np.concatenate(plist)
            nrm = np.concatenate(nlist)
            assert np.isfinite(pts).all() and np.isfinite(nrm).all(), (s, m)
            L += [f'        def Mesh "{m}" (', '            prepend apiSchemas = ["MaterialBindingAPI"]',
                  '        )', '        {']
            if m in self.double_sided:
                L.append('            uniform bool doubleSided = 1')
            L.append(f'            float3[] extent = [{_v3(pts.min(0))}, {_v3(pts.max(0))}]')
            L.append('            int[] faceVertexCounts = [' + ', '.join(str(len(f)) for f in faces) + ']')
            L.append('            int[] faceVertexIndices = [' + ', '.join(str(i) for f in faces for i in f) + ']')
            L.append(f'            rel material:binding = </{s}/Looks/{m}>')
            L.append('            normal3f[] normals = [' + ', '.join(_v3(n, 3) for n in nrm) + '] (')
            L += ['                interpolation = "vertex"', '            )']
            L.append('            point3f[] points = [' + ', '.join(_v3(p) for p in pts) + ']')
            L.append(f'            color3f[] primvars:displayColor = [{_v3(_lin3(MATS[m][0]), 4)}] (')
            L += ['                interpolation = "constant"', '            )']
            L += ['            uniform token subdivisionScheme = "none"', '        }']
        L.append('    }')
        if self.collider is not None:
            cp, cf = self.collider
            L += ['', '    def Mesh "Collider" (',
                  '        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]',
                  '    )', '    {',
                  f'        float3[] extent = [{_v3(cp.min(0))}, {_v3(cp.max(0))}]',
                  '        int[] faceVertexCounts = [' + ', '.join(str(len(f)) for f in cf) + ']',
                  '        int[] faceVertexIndices = [' + ', '.join(str(i) for f in cf for i in f) + ']',
                  '        uniform token physics:approximation = "convexHull"',
                  '        bool physics:collisionEnabled = 1',
                  '        point3f[] points = [' + ', '.join(_v3(p) for p in cp) + ']',
                  '        uniform token purpose = "guide"',
                  '        uniform token subdivisionScheme = "none"', '    }']
        L += ['}', '']
        path = out_dir / f"{s}.usda"
        path.write_text("\n".join(L))
        return path


def _f(v: float, nd: int = 4) -> str:
    s = f"{v:.{nd}f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "", "-") else s


def _v3(v, nd: int = 4) -> str:
    return f"({_f(v[0], nd)}, {_f(v[1], nd)}, {_f(v[2], nd)})"


# --------------------------------------------------------------------------- #
# shared pieces
# --------------------------------------------------------------------------- #
def ring_cap(center, T, N, B, R, fracs, sides, zoff, wobble, ang0=0.0, facing_end=True):
    """Concentric annuli closing a tube end (for growth rings).
    fracs: descending radius fractions, last ring then a centre vertex.
    zoff(k, ang) -> offset along T. Returns pts, faces, face_ring (annulus id)."""
    pts = []
    for k, q in enumerate(fracs):
        for j in range(sides):
            a = ang0 + TAU * j / sides
            r = R * q * (1.0 + wobble(k, a))
            pts.append(center + r * (math.cos(a) * N + math.sin(a) * B) + T * zoff(k, a))
    pts.append(center + T * zoff(len(fracs), 0.0))
    faces, fr = [], []
    for k in range(len(fracs) - 1):
        for j in range(sides):
            j1 = (j + 1) % sides
            a, b = k * sides + j, k * sides + j1
            c, d = (k + 1) * sides + j1, (k + 1) * sides + j
            faces.append((a, b, c, d) if facing_end else (d, c, b, a))
            fr.append(k)
    last = list(range((len(fracs) - 1) * sides, len(fracs) * sides))
    faces += cap(last, len(pts) - 1, facing_end)
    fr += [len(fracs) - 1] * sides
    return np.array(pts), faces, fr


def ring_mats(fr: list, outer: str = "bark_dark") -> list:
    out = []
    for k in fr:
        if k == 0:
            out.append(outer)
        elif k == 1:
            out.append("wood_light")
        else:
            out.append("wood_dark" if k % 2 else "wood_light")
    return out


def branch(asset, path, r0, r1, sides, seed, bark="bark", end_mat="wood_broken",
           cap_start=False, jag=0.012):
    """Tapered bark tube with a broken (jagged) tip cap."""
    rng = np.random.default_rng(seed)
    path = np.asarray(path, dtype=float)
    m = len(path)
    radii = np.linspace(r0, r1, m)
    nz = Noise(seed, 40.0)
    pts, faces, dirs, (T, _, _) = tube(path, radii, sides,
                                       lambda b, d: 1.0 + 0.08 * nz(b))
    asset.add(bark, pts, faces)
    # jagged broken tip
    ring = pts[(m - 1) * sides:m * sides]
    cp = [ring[j] + T[-1] * rng.uniform(0, jag) - dirs[-1, j] * radii[-1] * 0.25
          for j in range(sides)]
    cp = np.array(list(ring) + cp + [path[-1] + T[-1] * rng.uniform(0.3, 1.0) * jag])
    cf = grid_faces(2, sides) + cap(list(range(sides, 2 * sides)), 2 * sides, True)
    asset.add(end_mat, cp, cf)
    if cap_start:
        ring0 = pts[:sides]
        sp = np.array(list(ring0) + [path[0] - T[0] * radii[0] * 0.2])
        asset.add(end_mat, sp, cap(list(range(sides)), sides, False))


def bend_path(p0, d, length, n, curve=(0.0, 0.0, 0.0), wobble=0.0, seed=0):
    rng = np.random.default_rng(seed)
    d = _norm(np.asarray(d, dtype=float))
    t = np.linspace(0, 1, n)[:, None]
    p = np.asarray(p0, dtype=float) + d * length * t + np.asarray(curve) * (t ** 2)
    if wobble:
        p += rng.normal(scale=wobble, size=p.shape) * np.sin(np.pi * t)
    return p


# --------------------------------------------------------------------------- #
# log
# --------------------------------------------------------------------------- #
def make_log() -> Asset:
    a = Asset("log")
    rng = np.random.default_rng(11)
    M, S = 60, 28
    t = np.linspace(0.0, 1.0, M)
    x = -1.25 + t * 2.36
    R = 0.176 * (1.04 - 0.09 * t) * (1 + 0.04 * np.exp(-((t - 0.05) / 0.06) ** 2))
    path = np.stack([x, 0.035 * np.sin(np.pi * t * 1.3 + 0.4), R * 0.9 - 0.004 * np.sin(np.pi * t)], 1)
    furrow = Noise(21, 1.0)
    fine = fbm(22, 6.0)
    moss_n = fbm(23, 2.5)
    stretch = np.array([1.6, 30.0, 30.0])

    def mossmask(b, d):
        return np.clip(d[..., 2] * 1.3 + 0.9 * moss_n(b) - 0.35, 0.0, 1.0)

    def rf(b, d):
        fur = furrow(b * stretch)
        return 1.0 + 0.05 * np.tanh(2.0 * fur) + 0.025 * fine(b) + 0.07 * mossmask(b, d)

    pts, faces, dirs, (T, N, B) = tube(path, R, S, rf)
    flat_b = (path[:, None, :] + dirs * R[:, None, None]).reshape(-1, 3)
    flat_d = dirs.reshape(-1, 3)
    mm = mossmask(flat_b, flat_d)
    fv = furrow(flat_b * stretch)
    patch = Noise(24, 4.0)(flat_b)
    fm = []
    for f in faces:
        f = list(f)
        if mm[f].mean() > 0.26:
            fm.append("moss" if patch[f].mean() > -0.3 else "moss_dark")
        elif fv[f].mean() < -0.55:
            fm.append("bark_dark")
        else:
            fm.append("bark")
    a.add_split(pts, faces, fm)

    # -x end: old saw cut, weathered rings, rotten centre
    fr_q = [1.0, 0.93, 0.84, 0.74, 0.63, 0.52, 0.40, 0.27, 0.13]
    ring0 = pts[:S]
    cut = ring_cap(path[0], -T[0], N[0], B[0], R[0] * 0.98, fr_q, S,
                   zoff=lambda k, ang: -0.004 * k + (0.03 if k >= 7 else 0.0) * -1,
                   wobble=lambda k, ang: 0.03 * math.sin(3 * ang + k) if k else 0.0,
                   facing_end=False)  # winding follows N x B (= +T0); the cut faces -x
    cp, cf, cr = cut
    # stitch: replace ring 0 of the cap with the actual tube ring
    cp[:S] = ring0
    mats = ring_mats(cr)
    mats = ["wood_rot" if k >= 6 else m for k, m in zip(cr, mats)]
    a.add_split(cp, cf, mats)

    # +x end: splintered break
    endring = pts[(M - 1) * S:M * S]
    spl = rng.random(S) ** 2.2
    spl = 0.02 + 0.13 * np.maximum(spl, 0.6 * np.roll(spl, 1) * rng.random(S))
    ringA = np.array([path[-1] + dirs[-1, j] * R[-1] * 0.95 + T[-1] * (0.45 * spl[j]) for j in range(S)])
    ringB = np.array([path[-1] + dirs[-1, j] * R[-1] * (0.88 - 0.25 * spl[j] / 0.15) + T[-1] * spl[j] for j in range(S)])
    inner = rng.random(S) * 0.08
    ringC = np.array([path[-1] + dirs[-1, j] * R[-1] * 0.5 + T[-1] * inner[j] for j in range(S)])
    sp = np.concatenate([endring, ringA, ringB, ringC, [path[-1] + T[-1] * 0.03]])
    sf = grid_faces(4, S)
    smats = ["bark"] * S + ["wood_broken"] * (2 * S)
    # ringB -> ringC goes inward (faces the end), then fan
    sf += cap(list(range(3 * S, 4 * S)), 4 * S, True)
    smats += ["wood_broken"] * S
    a.add_split(sp, sf, smats)

    # branch stubs
    for k, (ti, ang, ln, lean) in enumerate([(14, 1.2, 0.30, 0.5), (27, 2.4, 0.16, -0.3),
                                              (40, 0.6, 0.24, 0.4), (49, 4.3, 0.13, 0.2)]):
        d0 = math.cos(ang) * N[ti] + math.sin(ang) * B[ti]
        if d0[2] < -0.3:
            d0 = d0 * np.array([1, 1, -1])
        start = path[ti] + d0 * R[ti] * 0.5
        dr = _norm(d0 + T[ti] * lean)
        p = bend_path(start, dr, R[ti] * 0.5 + ln, 6, curve=(0, 0, 0.04), seed=k)
        branch(a, p, 0.05, 0.03, 10, 300 + k, bark="bark")

    # bracket fungi along the shaded side
    for k, (ti, side) in enumerate([(20, 1), (23, 1), (33, -1), (35, -1), (44, 1)]):
        out = np.array([0.0, float(side), 0.0])
        base = path[ti] + out * R[ti] * 0.93 + UP * (0.02 * k % 0.05 - 0.01)
        w = 0.06 + 0.02 * (k % 3)
        h = 0.022
        th = np.linspace(-np.pi / 2, np.pi / 2, 9)
        rho = np.array([0.0, 0.4, 0.75, 1.0])
        top, bot = [], []
        for r_ in rho:
            for t_ in th:
                xy = base + out * (r_ * w * math.cos(t_)) + np.array([1.0, 0, 0]) * (r_ * w * 1.3 * math.sin(t_))
                top.append(xy + UP * (h * (1 - r_ ** 2) ** 0.6 * 1.0 + 0.004))
                bot.append(xy - UP * (0.3 * h * (1 - r_ ** 2)))
        n_t = len(th)
        tf = []
        for i in range(len(rho) - 1):
            for j in range(n_t - 1):
                tf.append((i * n_t + j, (i + 1) * n_t + j, (i + 1) * n_t + j + 1, i * n_t + j + 1))
        top = np.array(top)
        if vertex_normals(top, tf)[:, 2].mean() < 0:
            tf = [f[::-1] for f in tf]
        a.add("fungus_top", top, tf, double_sided=True)
        a.add("fungus_under", np.array(bot), [f[::-1] for f in tf], double_sided=True)
    return a


# --------------------------------------------------------------------------- #
# stump
# --------------------------------------------------------------------------- #
def make_stump() -> Asset:
    a = Asset("stump")
    rng = np.random.default_rng(31)
    S, M = 32, 15
    furrow = Noise(41, 1.0)
    fine = fbm(42, 7.0)
    moss_n = fbm(43, 3.0)
    stretch = np.array([30.0, 30.0, 1.6])
    ang = TAU * np.arange(S) / S
    z0 = -0.06
    nroot = 6
    root_th = [TAU * k / nroot + rng.uniform(-0.3, 0.3) for k in range(nroot)]
    root_ln = [rng.uniform(0.45, 0.75) for _ in range(nroot)]

    def lobes(th, z):
        acc = np.zeros_like(th)
        for rt in root_th:
            dth = np.angle(np.exp(1j * (th - rt)))
            acc += np.exp(-(dth ** 2) / 0.06)
        return 1.0 + (0.16 * np.exp(-(z - z0) / 0.12) + 0.03) * acc - 0.03

    def ztop(th):
        return 0.48 + 0.022 * np.cos(th - 0.7) + 0.006 * np.sin(3 * th + 1)

    def rad(z):
        return 0.27 + 0.13 * np.exp(-(z - z0) / 0.10)

    f = np.linspace(0, 1, M) ** 0.8
    P = np.zeros((M, S, 3))
    D = np.zeros((M, S, 3))
    for i in range(M):
        z = z0 + f[i] * (ztop(ang) - z0)
        d = np.stack([np.cos(ang), np.sin(ang), np.zeros(S)], 1)
        D[i] = d
        P[i] = d * (rad(z) * lobes(ang, z))[:, None] + np.stack([np.zeros(S), np.zeros(S), z], 1)
    mm = np.clip((-P[..., 0] * 0.6 + 0.4) * (1.0 - P[..., 2] / 0.5) + 0.8 * moss_n(P) - 0.2, 0, 1)
    sc = 1.0 + 0.05 * np.tanh(1.6 * furrow(P * stretch)) + 0.025 * fine(P) + 0.05 * mm
    sc[-1] = np.minimum(sc[-1], 1.0 + 0.02 * np.tanh(furrow(P[-1] * stretch)))
    pts = (P * np.concatenate([sc[..., None]] * 2 + [np.ones_like(sc[..., None])], -1)).reshape(-1, 3)
    faces = grid_faces(M, S)
    fp = P.reshape(-1, 3)
    mmf = mm.reshape(-1)
    fv = furrow(fp * stretch)
    fm = []
    for fc in faces:
        fc = list(fc)
        if mmf[fc].mean() > 0.45:
            fm.append("moss" if fp[fc, 2].mean() < 0.2 else "moss_dark")
        elif fv[fc].mean() < -0.5:
            fm.append("bark_dark")
        else:
            fm.append("bark")
    a.add_split(pts, faces, fm)

    # top: growth rings around an off-centre pith
    rim = pts[(M - 1) * S:]
    pith = np.array([0.035, -0.02, 0.0])
    qs = [1.0, 0.95, 0.90, 0.80, 0.70, 0.60, 0.50, 0.41, 0.32, 0.23, 0.14, 0.06]
    wob = Noise(44, 9.0)
    tp = []
    for k, q in enumerate(qs):
        for j in range(S):
            xy = pith + q * (rim[j] - pith) * np.array([1, 1, 0])
            xy = xy + (rim[j] - pith) * np.array([1, 1, 0]) * (0.02 * wob(xy * [1, 1, 0] + k) if 0 < k else 0.0)
            th = math.atan2(xy[1], xy[0])
            zz = ztop(np.array([th]))[0] * q + (0.48 + 0.0) * (1 - q)
            if k == 0:
                zz = rim[j, 2]
            elif k == 1:
                zz -= 0.012
            else:
                zz -= 0.008 + (0.002 if k % 2 else 0.0)
            tp.append([xy[0], xy[1], zz])
    tp.append([pith[0], pith[1], 0.468])
    tp = np.array(tp)
    tf, tr = [], []
    for k in range(len(qs) - 1):
        for j in range(S):
            j1 = (j + 1) % S
            tf.append((k * S + j, k * S + j1, (k + 1) * S + j1, (k + 1) * S + j))
            tr.append(k)
    tf += cap(list(range((len(qs) - 1) * S, len(qs) * S)), len(tp) - 1, True)
    tr += [len(qs) - 1] * S
    # a radial crack: darken a wedge of rings
    mats = ring_mats(tr)
    for i, fc in enumerate(tf):
        c = tp[list(fc)].mean(0)
        if abs(math.atan2(c[1] - pith[1], c[0] - pith[0]) - 2.2) < 0.06 and tr[i] < 8:
            mats[i] = "wood_rot"
    a.add_split(tp, tf, mats)

    # roots
    for k in range(nroot):
        th, ln = root_th[k], root_ln[k]
        s = np.linspace(0, 1, 12)
        rho = 0.12 + ln * s
        zz = 0.16 * (1 - s) ** 1.6 - 0.06 * s
        wig = 0.05 * np.sin(s * 5 + k) * s
        dirv = np.array([math.cos(th), math.sin(th), 0])
        perp = np.array([-math.sin(th), math.cos(th), 0])
        path = rho[:, None] * dirv + wig[:, None] * perp + zz[:, None] * UP
        radii = 0.095 * (1 - s) ** 0.9 + 0.014
        rn = Noise(50 + k, 25.0)
        rp, rfc, rd, _ = tube(path, radii, 10, lambda b, d: 1.0 + 0.07 * rn(b))
        rdf = rd.reshape(-1, 3)
        rmm = np.clip(rdf[:, 2] * 1.2 + 0.7 * moss_n(rp) - 0.3, 0, 1)
        a.add_split(rp, rfc, ["moss" if rmm[list(fc)].mean() > 0.5 else "bark" for fc in rfc])

    # mushrooms at the base
    for k in range(5):
        th = 3.6 + 0.22 * k + rng.uniform(-0.05, 0.05)
        rr = 0.40 + 0.04 * (k % 2) + rng.uniform(0, 0.03)
        c = np.array([rr * math.cos(th), rr * math.sin(th), 0.0])
        h = rng.uniform(0.035, 0.07)
        cr = rng.uniform(0.018, 0.03)
        sp, sf = lathe([(0.007, -0.01), (0.006, h * 0.5), (0.005, h)], 7, c)
        a.add("mush_stem", sp, sf)
        cp, cf = lathe([(0.0, h + 0.6 * cr), (0.5 * cr, h + 0.5 * cr), (0.9 * cr, h + 0.2 * cr),
                        (cr, h), (0.55 * cr, h - 0.002), (0.0, h - 0.001)], 11, c)
        a.add("mush_cap", cp, cf)
    return a


# --------------------------------------------------------------------------- #
# fern
# --------------------------------------------------------------------------- #
def make_fern() -> Asset:
    a = Asset("fern")
    rng = np.random.default_rng(61)
    nf = 15
    for k in range(nf):
        az = TAU * k / nf + rng.uniform(-0.15, 0.15)
        e0 = math.radians(rng.uniform(52, 78))
        e1 = math.radians(rng.uniform(-35, -10))
        L = rng.uniform(0.32, 0.42)
        old = k in (3, 11)
        M = 13
        s = np.linspace(0, 1, M)
        el = e0 + (e1 - e0) * s ** 1.3
        ds = L / (M - 1)
        h = np.concatenate([[0], np.cumsum(np.cos(el[:-1]) * ds)])
        v = np.concatenate([[0], np.cumsum(np.sin(el[:-1]) * ds)]) + 0.03
        if old:
            v = v * 0.55
        hd = np.array([math.cos(az), math.sin(az), 0.0])
        side_bend = rng.uniform(-0.04, 0.04) * s ** 2
        sv0 = np.array([-math.sin(az), math.cos(az), 0.0])
        path = h[:, None] * hd + v[:, None] * UP + side_bend[:, None] * sv0
        radii = np.linspace(0.006, 0.0015, M)
        sp, sfc, _, (T, _, _) = tube(path, radii, 3)
        a.add("fern_stem", sp, sfc)
        mat = "fern_old" if old else ("fern" if k % 2 else "fern_dark")
        # pinnae
        npair = 14
        for i in range(npair):
            u = 0.12 + 0.86 * i / (npair - 1)
            pos = np.array([np.interp(u, s, path[:, c]) for c in range(3)])
            ti = _norm(np.array([np.interp(u, s, T[:, c]) for c in range(3)]))
            sv = _norm(np.cross(ti, UP))
            pl = L * 0.30 * math.sin(math.pi * (0.12 + 0.82 * u)) ** 0.7 * (1 - 0.35 * u) + 0.012
            for sgn in (1, -1):
                d = _norm(sv * sgn * 0.82 + ti * 0.55 - UP * (0.18 + 0.25 * u))
                lp, lf = leaf5(pos, d, ti, pl, pl * 0.32, fold=0.35, droop=pl * 0.15)
                a.add(mat, lp, lf, double_sided=True)
    # fiddleheads
    for k in range(3):
        az = TAU * (k + 0.3) / 3
        hd = np.array([math.cos(az), math.sin(az), 0.0])
        th = np.linspace(0, 1, 18)
        stem_h = 0.16 + 0.04 * k
        coil_r = 0.025 * (1 - th[9:] * 0.6)
        pre = [hd * 0.02 * t_ + UP * (0.02 + stem_h * t_) for t_ in np.linspace(0, 1, 9)]
        top = UP * (0.02 + stem_h) + hd * 0.02
        coil = []
        for j, t_ in enumerate(np.linspace(0, 1.6 * math.pi, 9)):
            r_ = coil_r[j]
            coil.append(top + hd * (r_ * math.sin(t_)) + UP * (r_ * (1 - math.cos(t_))))
        path = np.array(pre + coil[1:] + [coil[-1] + 0.001])
        path = path[: len(path) - 1]
        radii = np.concatenate([np.linspace(0.006, 0.005, 9), np.linspace(0.008, 0.004, len(path) - 9)])
        p, fc, _, _ = tube(path, radii, 5)
        a.add("fern" if k else "fern_old", p, fc)
    # crown: mound of old frond bases
    cv, cf = icosphere(2)
    cn = Noise(62, 9.0)
    cv = cv * np.array([0.09, 0.09, 0.05]) * (1 + 0.25 * cn(cv * 3))[:, None]
    cv[:, 2] = np.maximum(cv[:, 2], -0.02)
    a.add("crown", cv, cf)
    return a


# --------------------------------------------------------------------------- #
# rock_big
# --------------------------------------------------------------------------- #
def make_rock() -> Asset:
    a = Asset("rock_big")
    rng = np.random.default_rng(71)
    v, faces = icosphere(4)
    low = fbm(72, 1.6, 3)
    hi = fbm(73, 7.0, 2)
    r = 1.0 + 0.10 * low(v) + 0.02 * hi(v)
    p = v * r[:, None] * np.array([0.66, 0.54, 0.50])
    # weathered cleavage facets: squash points beyond random planes
    for _ in range(11):
        n = _norm(rng.normal(size=3) * [1, 1, 0.7] + [0, 0, 0.3])
        support = (p @ n).max()
        dd = p @ n - support * rng.uniform(0.70, 0.86)
        p -= n * (np.maximum(dd, 0.0) * 0.85)[:, None]
    p += v * (0.012 * Noise(77, 22.0)(v))[:, None]
    p[:, 2] = np.where(p[:, 2] < -0.28, -0.28 + (p[:, 2] + 0.28) * 0.3, p[:, 2])
    p[:, 2] += 0.32
    nrm = vertex_normals(p, faces)
    mossn = fbm(74, 3.0, 3)
    lich = Noise(75, 18.0)
    crev = low(v * 2.3)
    mm = np.clip(nrm[:, 2] * 0.9 + 0.9 * mossn(p) - 0.85, 0, 1)
    p = p + nrm * (0.018 * mm)[:, None]
    nrm = vertex_normals(p, faces)
    li = lich(p)
    tone = Noise(76, 3.0)(p)
    fm = []
    for f in faces:
        f = list(f)
        if mm[f].mean() > 0.35:
            fm.append("moss" if mossn(p[f].mean(0) * 2)[()] > -0.2 else "moss_dark")
        elif li[f].mean() > 1.15 and nrm[f, 2].mean() > -0.3:
            fm.append("lichen")
        elif crev[f].mean() < -0.7:
            fm.append("rock_dark")
        elif tone[f].mean() > 0.45:
            fm.append("rock_light")
        else:
            fm.append("rock")
    a.add_split(p, faces, fm, nrm)
    # a few loose stones at the foot
    for k, (x, y, s) in enumerate([(0.62, -0.30, 0.09), (-0.55, 0.36, 0.07), (0.15, 0.52, 0.06)]):
        sv, sf = icosphere(1)
        sv = sv * (1 + 0.15 * Noise(80 + k, 3.0)(sv))[:, None] * np.array([s, s * 0.8, s * 0.55])
        sv += [x, y, s * 0.3]
        a.add("rock_dark" if k % 2 else "rock", sv, sf)
    a.fit(max_xy=1.25)
    return a


# --------------------------------------------------------------------------- #
# debris_pile
# --------------------------------------------------------------------------- #
HEAP_R = 0.70
HEAP_TOP = 0.22


def heap_height(x, y, wob=None):
    rho = np.hypot(x, y) / HEAP_R
    return HEAP_TOP * (1.0 - _smoothstep(0.45, 1.0, rho)) - 0.01 * _smoothstep(0.9, 1.0, rho)


def make_debris() -> Asset:
    a = Asset("debris_pile")
    rng = np.random.default_rng(91)
    S = 36
    fr = [0.0, 0.18, 0.34, 0.48, 0.60, 0.70, 0.79, 0.87, 0.94, 1.0]
    wobn = Noise(92, 2.0)
    hn = fbm(93, 9.0, 2)
    pts = [[0.0, 0.0, HEAP_TOP]]
    for q in fr[1:]:
        for j in range(S):
            th = TAU * j / S
            rr = HEAP_R * q * (1 + 0.06 * wobn(np.array([math.cos(th), math.sin(th), 0.0])))
            x, y = rr * math.cos(th), rr * math.sin(th)
            z = heap_height(x / (rr / (HEAP_R * q) if q else 1), y / (rr / (HEAP_R * q) if q else 1))
            z += 0.012 * hn(np.array([x, y, 0.0])) * (1 if q < 0.95 else 0.3)
            pts.append([x, y, z])
    pts = np.array(pts)
    # centre fan faces up; ring quads are wound tangent x radial, so flip them
    faces = [(0, 1 + j, 1 + (j + 1) % S) for j in range(S)]
    faces += [f[::-1] for f in grid_faces(len(fr) - 1, S, base=1)]
    tn = Noise(94, 6.0)(pts)
    a.add_split(pts, faces, ["litter_dark" if tn[list(f)].mean() < -0.4 else "litter" for f in faces])

    def surf(x, y):
        return heap_height(np.asarray(x), np.asarray(y)) + 0.006

    # branches laid crisscross on the flat top
    layer = 0
    for k in range(9):
        ang = rng.uniform(-0.5, 0.5) + (0 if k % 3 else math.pi / 2 * rng.choice([-1, 1]) * 0.7)
        ln = rng.uniform(0.75, 1.25)
        r0 = rng.uniform(0.022, 0.04)
        c = rng.uniform(-0.18, 0.18, 2)
        d = np.array([math.cos(ang), math.sin(ang), 0.0])
        n = 9
        t = np.linspace(-0.5, 0.5, n)
        xy = c[None, :] + t[:, None] * ln * d[None, :2]
        xy += np.array([-d[1], d[0]])[None, :] * (0.03 * np.sin(t * 3 + k))[:, None]
        rad = np.linspace(r0, r0 * 0.55, n)
        z = surf(xy[:, 0], xy[:, 1]) + rad * 0.9 + 0.012 * (layer % 3)
        z = np.maximum(z, rad * 0.8)
        layer += 1
        p = np.column_stack([xy, z])
        branch(a, p, r0, r0 * 0.55, 7, 900 + k, bark="bark_grey" if k % 2 else "bark",
               cap_start=True)
        # a side fork
        mid = p[n // 2 + (k % 3) - 1]
        fd = _norm(d + np.array([-d[1], d[0], 0]) * rng.choice([-1, 1]) * 1.1)
        fl = rng.uniform(0.18, 0.3)
        fp = bend_path(mid, fd, fl, 4, curve=(0, 0, -0.01))
        fp[:, 2] = np.maximum(fp[:, 2], surf(fp[:, 0], fp[:, 1]) + 0.012)
        branch(a, fp, r0 * 0.45, r0 * 0.25, 5, 950 + k, bark="bark")
    # twigs
    for k in range(18):
        ang = rng.uniform(0, TAU)
        c = rng.uniform(-0.42, 0.42, 2)
        ln = rng.uniform(0.18, 0.42)
        d = np.array([math.cos(ang), math.sin(ang), 0.0])
        t = np.linspace(-0.5, 0.5, 4)
        xy = c[None, :] + t[:, None] * ln * d[None, :2]
        z = surf(xy[:, 0], xy[:, 1]) + 0.01 + rng.uniform(0, 0.04)
        p = np.column_stack([xy, z])
        branch(a, p, rng.uniform(0.006, 0.01), 0.004, 4, 1000 + k, bark="bark_dark", jag=0.004)
    # stones partly embedded
    for k, (x, y, s) in enumerate([(0.46, 0.22, 0.07), (-0.38, -0.40, 0.06), (0.05, -0.55, 0.05),
                                   (-0.15, 0.30, 0.055), (0.20, -0.10, 0.045)]):
        sv, sf = icosphere(2 if k < 3 else 1)
        sv = sv * (1 + 0.18 * Noise(1100 + k, 2.5)(sv))[:, None] * np.array([s, s * 0.8, s * 0.6])
        sv += [x, y, float(surf(x, y)) + s * 0.25]
        a.add("stone" if k % 2 == 0 else "stone_dark", sv, sf)
    # fallen leaves over everything
    lmats = ["leaf_brown", "leaf_orange", "leaf_yellow", "leaf_red", "leaf_brown"]
    for k in range(160):
        rr = HEAP_R * 1.02 * math.sqrt(rng.random())
        th = rng.uniform(0, TAU)
        x, y = rr * math.cos(th), rr * math.sin(th)
        z = float(surf(x, y)) + rng.uniform(0.002, 0.03)
        ang = rng.uniform(0, TAU)
        d = np.array([math.cos(ang), math.sin(ang), rng.uniform(-0.15, 0.15)])
        side = np.array([-math.sin(ang), math.cos(ang), rng.uniform(-0.2, 0.2)])
        ln = rng.uniform(0.06, 0.11)
        lp, lf = leaf5([x, y, z], d, side, ln, ln * rng.uniform(0.45, 0.7), fold=0.15,
                       curl=rng.uniform(-0.01, 0.01))
        a.add(lmats[k % len(lmats)], lp, lf, double_sided=True)
    # collider: convex frustum matching the flat top
    cs = 16
    cp = []
    for z, r in ((0.0, HEAP_R * 0.98), (HEAP_TOP + 0.04, HEAP_R * 0.62)):
        for j in range(cs):
            th = TAU * j / cs
            cp.append([r * math.cos(th), r * math.sin(th), z])
    cp = np.array(cp)
    cf = grid_faces(2, cs)
    cf += [tuple(range(cs - 1, -1, -1)), tuple(range(cs, 2 * cs))]
    a.collider = (cp, cf)
    return a


# --------------------------------------------------------------------------- #
# bush_wild
# --------------------------------------------------------------------------- #
def make_bush() -> Asset:
    a = Asset("bush_wild")
    rng = np.random.default_rng(121)
    greens = ["leaf_green", "leaf_olive", "leaf_bluegreen", "leaf_green", "leaf_yellowgreen", "leaf_olive"]
    clumps = [(-0.35, 0.10, 0.38, 0.40), (0.25, -0.12, 0.34, 0.44), (0.05, 0.25, 0.48, 0.38),
              (0.48, 0.22, 0.26, 0.28), (-0.55, -0.22, 0.24, 0.27), (-0.05, -0.35, 0.22, 0.26),
              (0.0, 0.0, 0.66, 0.30)]
    surface_pts = []
    for k, (cx, cy, cz, r) in enumerate(clumps):
        v, f = icosphere(2)
        n1 = fbm(130 + k, 2.2, 3)
        n2 = Noise(140 + k, 9.0)
        rr = r * (1 + 0.26 * n1(v) + 0.045 * n2(v))
        p = v * rr[:, None] * np.array([1.0, 0.85, 0.9]) + [cx, cy, cz]
        p[:, 2] = np.where(p[:, 2] < 0.02, 0.02 + (p[:, 2] - 0.02) * 0.1, p[:, 2])
        sel = Noise(150 + k, 11.0)(v)
        g0, g1 = greens[k % 6], greens[(k + 1) % 6]
        a.add_split(p, f, [g0 if sel[list(fc)].mean() > -0.2 else g1 for fc in f])
        nrm = vertex_normals(p, f)
        up_ok = np.where(p[:, 2] > 0.12)[0]
        pick = rng.choice(up_ok, size=min(90, len(up_ok)), replace=False)
        surface_pts += [(p[i], nrm[i], k) for i in pick]
    # leaf cards breaking the silhouettes
    for i, (p, n, k) in enumerate(surface_pts):
        d = _norm(n + rng.normal(scale=0.6, size=3) + UP * 0.3)
        side = _norm(np.cross(d, rng.normal(size=3)))
        ln = rng.uniform(0.08, 0.14)
        base = p - d * 0.015
        m = base + d * ln * 0.45
        lp = np.array([base, m + side * ln * 0.28, base + d * ln - UP * ln * 0.15, m - side * ln * 0.28])
        a.add(greens[(k + i) % 6], lp, [(0, 1, 2), (0, 2, 3)], double_sided=True)
    # bramble canes arching out of the bush
    for k in range(9):
        th = TAU * k / 9 + rng.uniform(-0.25, 0.25)
        dirv = np.array([math.cos(th), math.sin(th), 0.0])
        r0 = rng.uniform(0.08, 0.22)
        reach = rng.uniform(0.35, 0.52)
        hgt = rng.uniform(0.75, 1.05)
        s = np.linspace(0, 1, 14)
        rho = r0 + reach * s
        zz = hgt * np.sin(np.pi * s * 0.78) - 0.25 * s ** 3
        zz = np.maximum(zz, 0.0) + 0.01
        path = rho[:, None] * dirv + zz[:, None] * UP
        path += np.array([-dirv[1], dirv[0], 0])[None, :] * (0.08 * np.sin(s * 4 + k))[:, None]
        radii = np.linspace(0.009, 0.0035, 14)
        cp, cfc, _, (T, _, _) = tube(path, radii, 4)
        a.add("cane", cp, cfc)
        for j in (4, 7, 10, 12):
            pos = path[j]
            for li, sa in enumerate((-1.0, 0.0, 1.0)):
                side = _norm(np.cross(T[j], UP))
                d = _norm(side * sa * 0.9 + T[j] * 0.6 + UP * 0.25)
                ln = 0.06 if sa == 0 else 0.045
                lp, lf = leaf5(pos, d, side, ln, ln * 0.6, fold=0.35, droop=0.01)
                a.add(greens[(k + li) % 6] if li != 1 else "leaf_green", lp, lf, double_sided=True)
        # berry cluster near the tip
        for b in range(2):
            bv = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
            bf = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
            bp = path[11 + b] + rng.normal(scale=0.012, size=3) - UP * 0.02
            a.add("berry_black" if (k + b) % 3 else "berry_red", bv * 0.012 + bp, bf)
    # grass tufts at the foot
    for t_ in range(7):
        th = TAU * t_ / 7 + 0.3
        c = np.array([0.62 * math.cos(th), 0.5 * math.sin(th), 0.0])
        for b in range(8):
            ba = rng.uniform(0, TAU)
            lean = np.array([math.cos(ba), math.sin(ba), 0.0])
            h = rng.uniform(0.18, 0.34)
            w = 0.008
            side = np.array([-lean[1], lean[0], 0.0]) * w
            p0 = c + lean * 0.01
            p1 = c + lean * h * 0.25 + UP * h * 0.55
            p2 = c + lean * h * 0.6 + UP * h * 0.95
            bp = np.array([p0 - side, p0 + side, p1 + side * 0.7, p1 - side * 0.7, p2])
            a.add("grass_dry" if (b + t_) % 4 == 0 else "grass", bp,
                  [(0, 1, 2, 3), (3, 2, 4)], double_sided=True)
    a.fit(max_xy=1.5)
    return a


BUILDERS = [make_log, make_stump, make_fern, make_rock, make_debris, make_bush]


def build(out_dir: pathlib.Path) -> dict:
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files, bbox, tris, roots = [], {}, {}, {}
    for fn in BUILDERS:
        asset = fn()
        path = asset.write(out_dir)
        lo, hi = asset.bbox()
        files.append(path.name)
        bbox[path.name] = [[round(float(c), 4) for c in lo], [round(float(c), 4) for c in hi]]
        tris[path.name] = asset.triangles()
        roots[path.name] = f"/{asset.stem}"
    return {
        "files": files,
        "bbox": bbox,
        "triangles": tris,
        "root_prims": roots,
        "colliders": {"debris_pile.usda": "/debris_pile/Collider (convexHull, purpose guide)"},
        "notes": "origins at footprint centre on the ground; log lies along local x",
    }


if __name__ == "__main__":
    default_out = pathlib.Path(__file__).resolve().parents[2] / "build" / "estate-assets"
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=pathlib.Path, default=default_out)
    args = ap.parse_args()
    print(json.dumps(build(args.out), indent=2))
