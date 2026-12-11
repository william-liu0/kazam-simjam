"""Generate estate garden furniture: bench, lamp post, urn and birdbath (.usda).

Files (all origins at the centre of the footprint, on the ground, Z up, metres):
  bench.usda      classic 1.6 m park bench, slatted teak seat and curved back on
                  cast-iron scroll ends; faces +x, width along local y.
  lamp_post.usda  3.2 m Victorian lamp post: moulded base, fluted column, ladder
                  bar, hexagonal lantern with warm emissive glass and bulb.
  urn.usda        stone campana urn with gadrooned bowl and scroll handles on a
                  moulded plinth (rim at 0.85 m), planted with a spike, flowers
                  and trailing ivy.
  birdbath.usda   0.8 m stone birdbath: baluster pedestal, shallow dish with
                  water, and a sparrow perched on the rim.

Pure scenery: no physics schemas. Every mesh carries a bound UsdPreviewSurface
material and a per-vertex primvars:displayColor (for viewers without material
support). Deterministic. Standard library + numpy only (no usdlib dependency).

Run on its own:
    uv run --with numpy python scripts/assets/gen_furniture.py [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib

import numpy as np

NAME = "furniture"
FILES = ("bench.usda", "lamp_post.usda", "urn.usda", "birdbath.usda")
TAU = 2.0 * math.pi


# --------------------------------------------------------------------------- #
# colour + formatting
# --------------------------------------------------------------------------- #
def _lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def lin3(rgb) -> np.ndarray:
    return np.array([_lin(float(v)) for v in rgb])


def _f(v: float) -> str:
    s = f"{v:.5f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "", "-") else s


def _v3(a) -> str:
    return f"({_f(a[0])}, {_f(a[1])}, {_f(a[2])})"


def _v3list(arr) -> str:
    return "[" + ", ".join(_v3(p) for p in arr) + "]"


def _ilist(arr) -> str:
    return "[" + ", ".join(str(int(i)) for i in arr) + "]"


# --------------------------------------------------------------------------- #
# deterministic noise
# --------------------------------------------------------------------------- #
def noise3(P: np.ndarray, freq: float, seed: int, octaves: int = 3) -> np.ndarray:
    """Smooth pseudo-noise in about [-1, 1] from summed random plane waves."""
    rng = np.random.RandomState(seed)
    P = np.asarray(P, float)
    out = np.zeros(len(P))
    amp, f, tot = 1.0, freq, 0.0
    for _ in range(octaves):
        for _ in range(4):
            w = rng.normal(size=3)
            w /= np.linalg.norm(w)
            out += amp * np.sin(P @ w * f + rng.uniform(0, TAU))
            tot += amp
        amp *= 0.5
        f *= 2.03
    return out / tot * 2.0


# --------------------------------------------------------------------------- #
# mesh parts
# --------------------------------------------------------------------------- #
class Part:
    """Points + polygons; flat faces get facet normals, others smooth."""

    def __init__(self, P, F, flat=False):
        self.P = np.asarray(P, float).reshape(-1, 3)
        self.F = [list(map(int, f)) for f in F]
        self.flat = [bool(flat)] * len(self.F) if isinstance(flat, bool) else list(flat)
        self.C = None  # per-vertex linear colour

    def color(self, srgb, amp=0.0, freq=9.0, seed=0):
        base = lin3(srgb)
        if amp > 0:
            n = noise3(self.P, freq, seed)
            self.C = np.clip(base[None, :] * (1.0 + amp * n)[:, None], 0, 1)
        else:
            self.C = np.tile(base, (len(self.P), 1))
        return self

    def xform(self, R=None, t=(0, 0, 0)):
        if R is not None:
            self.P = self.P @ np.asarray(R, float).T
        self.P = self.P + np.asarray(t, float)
        return self


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def lathe(profile, seg, phase=0.0, shape_n=None, rmod=None, flat=False, center=(0, 0, 0)):
    """Surface of revolution about +z.

    profile: list of (r, z) traversed counter-clockwise around the solid's
    half cross-section (bottom outward, up the outside, inward over the top).
    r == 0 gives a pole. A ``None`` entry duplicates the previous point to make
    a hard crease. shape_n: superellipse exponent for square-ish sections.
    rmod(theta_array, z) -> radius multipliers (flutes, gadroons).
    """
    th = phase + TAU * np.arange(seg) / seg
    c, s = np.cos(th), np.sin(th)
    if shape_n:
        e = 2.0 / shape_n
        c = np.sign(c) * np.abs(c) ** e
        s = np.sign(s) * np.abs(s) ** e
    P, F = [], []
    rings = []  # (kind, idx) kind 'pole' -> int, 'ring' -> array
    connect = []  # connect[i]: whether ring i joins ring i-1
    prev = None
    join = False
    for entry in profile:
        if entry is None:
            entry = prev
            join = False
        r, z = entry
        if r <= 1e-9:
            P.append((0.0, 0.0, z))
            rings.append(("pole", len(P) - 1))
        else:
            m = rmod(th, z) if rmod else 1.0
            base = len(P)
            for k in range(seg):
                rr = r * (m[k] if rmod else 1.0)
                P.append((rr * c[k], rr * s[k], z))
            rings.append(("ring", np.arange(base, base + seg)))
        connect.append(join)
        join = True
        prev = (r, z)
    for i in range(1, len(rings)):
        if not connect[i]:
            continue
        (ka, a), (kb, b) = rings[i - 1], rings[i]
        for k in range(seg):
            k1 = (k + 1) % seg
            if ka == "pole" and kb == "ring":
                F.append([a, b[k1], b[k]])
            elif ka == "ring" and kb == "pole":
                F.append([a[k], a[k1], b])
            elif ka == "ring" and kb == "ring":
                F.append([a[k], a[k1], b[k1], b[k]])
    part = Part(np.array(P) + np.asarray(center, float), F, flat)
    return part


def _tangents(path):
    T = np.gradient(path, axis=0)
    n = np.linalg.norm(T, axis=1, keepdims=True)
    return T / np.maximum(n, 1e-12)


def section(n, kind="round", sq=4.0):
    th = TAU * np.arange(n) / n + (math.pi / n if kind == "box" else 0.0)
    c, s = np.cos(th), np.sin(th)
    if kind in ("box", "super"):
        e = 2.0 / sq
        c = np.sign(c) * np.abs(c) ** e
        s = np.sign(s) * np.abs(s) ** e
    return np.stack([c, s], axis=1)


def sweep(path, sec, radii, binormal=None, caps=True):
    """Sweep a 2D section (ccw unit coords in (u, v)) along a 3D path.

    radii: scalar, (N,) or (N, 2) giving (ru, rv) scales. With ``binormal``
    the v axis stays close to that vector (planar curves); otherwise parallel
    transport is used.
    """
    path = np.asarray(path, float)
    N, M = len(path), len(sec)
    R = np.asarray(radii, float)
    if R.ndim == 0:
        R = np.full((N, 2), float(R))
    elif R.ndim == 1:
        R = np.stack([R, R], axis=1)
    T = _tangents(path)
    U = np.zeros_like(T)
    B = np.zeros_like(T)
    if binormal is not None:
        b = np.asarray(binormal, float)
        for i in range(N):
            bi = b - (b @ T[i]) * T[i]
            bi /= np.linalg.norm(bi)
            B[i] = bi
            U[i] = np.cross(bi, T[i])
    else:
        ref = np.array([0, 0, 1.0]) if abs(T[0][2]) < 0.9 else np.array([1.0, 0, 0])
        u = np.cross(ref, T[0])
        u /= np.linalg.norm(u)
        for i in range(N):
            u = u - (u @ T[i]) * T[i]
            u /= np.linalg.norm(u)
            U[i] = u
            B[i] = np.cross(T[i], u)
    P = []
    for i in range(N):
        for k in range(M):
            P.append(path[i] + sec[k, 0] * R[i, 0] * U[i] + sec[k, 1] * R[i, 1] * B[i])
    F, flat = [], []
    for i in range(N - 1):
        for k in range(M):
            k1 = (k + 1) % M
            F.append([i * M + k, i * M + k1, (i + 1) * M + k1, (i + 1) * M + k])
            flat.append(False)
    if caps:
        c0 = len(P)
        P.append(path[0])
        for k in range(M):
            F.append([c0, (k + 1) % M, k])
            flat.append(True)
        c1 = len(P)
        P.append(path[-1])
        o = (N - 1) * M
        for k in range(M):
            F.append([c1, o + k, o + (k + 1) % M])
            flat.append(True)
    return Part(np.array(P), F, flat)


_ICO = {}


def icosphere(sub):
    if sub in _ICO:
        return _ICO[sub]
    t = (1 + 5 ** 0.5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
         (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
         (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
         (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(sub):
        cache = {}

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = V[a] + V[b]
                V.append(m / np.linalg.norm(m))
                cache[key] = len(V) - 1
            return cache[key]

        NF = []
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            NF += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = NF
    V = np.array(V)
    # make every face outward
    F2 = []
    for a, b, c in F:
        n = np.cross(V[b] - V[a], V[c] - V[a])
        F2.append((a, b, c) if n @ (V[a] + V[b] + V[c]) > 0 else (a, c, b))
    _ICO[sub] = (V, F2)
    return V, F2


def blob(center, radii, sub=1, amp=0.0, freq=6.0, seed=0, R=None):
    V, F = icosphere(sub)
    P = V * np.asarray(radii, float)
    if amp > 0:
        P = P * (1.0 + amp * noise3(V, freq, seed))[:, None]
    if R is not None:
        P = P @ np.asarray(R, float).T
    return Part(P + np.asarray(center, float), F)


def catmull(pts, n=6):
    P = np.asarray(pts, float)
    if len(P) == 2:
        return np.array([P[0] + (P[1] - P[0]) * t for t in np.linspace(0, 1, n + 1)])
    ext = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(len(P) - 1):
        p0, p1, p2, p3 = ext[i:i + 4]
        for t in np.linspace(0, 1, n, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(P[-1])
    return np.array(out)


def spiral2d(start, a0, r0, turns, cw=False, n=12, shrink=0.72):
    """2D scroll curl beginning at ``start`` (on the circle at angle a0)."""
    start = np.asarray(start, float)
    c = start - r0 * np.array([math.cos(a0), math.sin(a0)])
    ts = np.linspace(0, 1, n)
    ang = a0 + (-1 if cw else 1) * turns * TAU * ts
    r = r0 * (1 - shrink * ts)
    return c + np.stack([r * np.cos(ang), r * np.sin(ang)], axis=1)


def xz_to_3d(pts2, y):
    pts2 = np.asarray(pts2, float)
    return np.stack([pts2[:, 0], np.full(len(pts2), y), pts2[:, 1]], axis=1)


# --------------------------------------------------------------------------- #
# USDA writer
# --------------------------------------------------------------------------- #
class Material:
    def __init__(self, name, srgb, rough=0.6, metal=0.0, opacity=1.0, emissive=None,
                 emissive_gain=1.0, ior=None, clearcoat=0.0):
        self.name, self.srgb, self.rough, self.metal = name, srgb, rough, metal
        self.opacity, self.emissive, self.gain = opacity, emissive, emissive_gain
        self.ior, self.clearcoat = ior, clearcoat

    def usda(self, root, ind):
        p = f"/{root}/Mtl/{self.name}"
        d = lin3(self.srgb)
        L = [f'{ind}def Material "{self.name}"', f"{ind}{{",
             f"{ind}    token outputs:surface.connect = <{p}/PBR.outputs:surface>",
             f'{ind}    def Shader "PBR"', f"{ind}    {{",
             f'{ind}        uniform token info:id = "UsdPreviewSurface"',
             f"{ind}        color3f inputs:diffuseColor = {_v3(d)}",
             f"{ind}        float inputs:roughness = {_f(self.rough)}",
             f"{ind}        float inputs:metallic = {_f(self.metal)}"]
        if self.opacity < 1.0:
            L.append(f"{ind}        float inputs:opacity = {_f(self.opacity)}")
        if self.emissive is not None:
            L.append(f"{ind}        color3f inputs:emissiveColor = {_v3(lin3(self.emissive) * self.gain)}")
        if self.ior is not None:
            L.append(f"{ind}        float inputs:ior = {_f(self.ior)}")
        if self.clearcoat > 0:
            L.append(f"{ind}        float inputs:clearcoat = {_f(self.clearcoat)}")
            L.append(f"{ind}        float inputs:clearcoatRoughness = 0.1")
        L += [f"{ind}        token outputs:surface", f"{ind}    }}", f"{ind}}}"]
        return L


def merge(parts):
    P, F, flat, C = [], [], [], []
    off = 0
    for p in parts:
        P.append(p.P)
        F += [[i + off for i in f] for f in p.F]
        flat += p.flat
        C.append(p.C if p.C is not None else np.full((len(p.P), 3), 0.5))
        off += len(p.P)
    return np.vstack(P), F, flat, np.vstack(C)


def face_normals(P, F):
    out = np.zeros((len(F), 3))
    for i, f in enumerate(F):
        v = P[f]
        n = np.zeros(3)
        for j in range(len(f)):  # Newell
            a, b = v[j], v[(j + 1) % len(f)]
            n += np.array([(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]),
                           (a[0] - b[0]) * (a[1] + b[1])])
        out[i] = n
    return out  # area-weighted (length = 2 * area)


def mesh_usda(name, root, mat, parts, ind, double_sided=False):
    P, F, flat, C = merge(parts)
    FN = face_normals(P, F)
    VN = np.zeros_like(P)
    for i, f in enumerate(F):
        if not flat[i]:
            VN[f] += FN[i]
    FNu = FN / np.maximum(np.linalg.norm(FN, axis=1, keepdims=True), 1e-12)
    VL = np.linalg.norm(VN, axis=1, keepdims=True)
    VNu = VN / np.maximum(VL, 1e-12)
    N = []
    for i, f in enumerate(F):
        for v in f:
            N.append(FNu[i] if (flat[i] or VL[v, 0] < 1e-12) else VNu[v])
    counts = [len(f) for f in F]
    idx = [v for f in F for v in f]
    tris = sum(c - 2 for c in counts)
    lo, hi = P.min(axis=0), P.max(axis=0)
    assert np.isfinite(P).all() and np.isfinite(np.array(N)).all()
    L = [f'{ind}def Mesh "{name}" (', f'{ind}    prepend apiSchemas = ["MaterialBindingAPI"]', f"{ind})",
         f"{ind}{{", f"{ind}    uniform bool doubleSided = {1 if double_sided else 0}",
         f"{ind}    float3[] extent = [{_v3(lo)}, {_v3(hi)}]",
         f"{ind}    int[] faceVertexCounts = {_ilist(counts)}",
         f"{ind}    int[] faceVertexIndices = {_ilist(idx)}",
         f"{ind}    rel material:binding = </{root}/Mtl/{mat}>",
         f"{ind}    normal3f[] normals = {_v3list(N)} (", f'{ind}        interpolation = "faceVarying"', f"{ind}    )",
         f"{ind}    point3f[] points = {_v3list(P)}",
         f"{ind}    color3f[] primvars:displayColor = {_v3list(C)} (", f'{ind}        interpolation = "vertex"',
         f"{ind}    )", f'{ind}    uniform token subdivisionScheme = "none"', f"{ind}}}"]
    return L, tris, lo, hi


def write_usda(path: pathlib.Path, root: str, doc: str, materials, groups):
    """groups: list of (mesh_name, material_name, parts, double_sided)."""
    L = ["#usda 1.0", "(", f'    defaultPrim = "{root}"', "    metersPerUnit = 1", '    upAxis = "Z"',
         f'    doc = "{doc}"', ")", "", f'def Xform "{root}" (', '    kind = "component"', ")", "{",
         '    def Scope "Mtl"', "    {"]
    used = {g[1] for g in groups}
    for m in materials:
        if m.name in used:
            L += m.usda(root, "        ")
    L.append("    }")
    total = 0
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for name, mat, parts, ds in groups:
        if not parts:
            continue
        ml, tris, a, b = mesh_usda(name, root, mat, parts, "    ", ds)
        L.append("")
        L += ml
        total += tris
        lo, hi = np.minimum(lo, a), np.maximum(hi, b)
    L += ["}", ""]
    path.write_text("\n".join(L))
    return total, [[round(float(v), 4) for v in lo], [round(float(v), 4) for v in hi]]


# --------------------------------------------------------------------------- #
# materials
# --------------------------------------------------------------------------- #
TEAK_A = (0.56, 0.37, 0.21)
TEAK_B = (0.49, 0.31, 0.17)
IRON = (0.07, 0.09, 0.08)
STONE = (0.80, 0.77, 0.70)
STONE_DARK = (0.70, 0.68, 0.62)

MATS = {
    "teak_a": Material("teak_a", TEAK_A, rough=0.62, clearcoat=0.15),
    "teak_b": Material("teak_b", TEAK_B, rough=0.66, clearcoat=0.15),
    "cast_iron": Material("cast_iron", IRON, rough=0.42, metal=0.55),
    "brass": Material("brass", (0.78, 0.62, 0.30), rough=0.32, metal=1.0),
    "glass_warm": Material("glass_warm", (1.0, 0.86, 0.60), rough=0.08, opacity=0.62,
                           emissive=(1.0, 0.70, 0.36), emissive_gain=1.6, ior=1.5),
    "bulb": Material("bulb", (1.0, 0.92, 0.75), rough=0.3, emissive=(1.0, 0.78, 0.45), emissive_gain=6.0),
    "stone": Material("stone", STONE, rough=0.88),
    "stone_dark": Material("stone_dark", STONE_DARK, rough=0.9),
    "moss": Material("moss", (0.36, 0.42, 0.25), rough=0.95),
    "soil": Material("soil", (0.24, 0.16, 0.10), rough=0.98),
    "leaf": Material("leaf", (0.20, 0.42, 0.15), rough=0.7),
    "leaf_dark": Material("leaf_dark", (0.13, 0.30, 0.12), rough=0.7),
    "spike": Material("spike", (0.42, 0.20, 0.30), rough=0.6),
    "petal_pink": Material("petal_pink", (0.96, 0.47, 0.62), rough=0.6),
    "petal_white": Material("petal_white", (0.97, 0.95, 0.90), rough=0.6),
    "petal_red": Material("petal_red", (0.85, 0.13, 0.16), rough=0.6),
    "flower_eye": Material("flower_eye", (0.98, 0.80, 0.20), rough=0.6),
    "water": Material("water", (0.30, 0.48, 0.52), rough=0.04, opacity=0.55, ior=1.33),
    "bird_brown": Material("bird_brown", (0.46, 0.31, 0.18), rough=0.8),
    "bird_cream": Material("bird_cream", (0.84, 0.72, 0.55), rough=0.8),
    "bird_dark": Material("bird_dark", (0.06, 0.05, 0.05), rough=0.3),
    "beak": Material("beak", (0.88, 0.62, 0.25), rough=0.5),
}


# --------------------------------------------------------------------------- #
# bench
# --------------------------------------------------------------------------- #
IRON_R = (0.017, 0.011)  # in-plane half width, half thickness along y
SEAT_RAIL = [(0.25, 0.425), (0.10, 0.413), (-0.05, 0.402), (-0.20, 0.392)]
UPRIGHT = [(-0.32, 0.035), (-0.27, 0.12), (-0.225, 0.26), (-0.205, 0.39), (-0.215, 0.50),
           (-0.245, 0.64), (-0.28, 0.78), (-0.30, 0.86)]


def _iron_tube(pts2, y, taper_from=None, sides=6, r=IRON_R):
    path = xz_to_3d(pts2, y)
    n = len(path)
    s = np.ones(n)
    if taper_from is not None:
        s[taper_from:] = np.linspace(1.0, 0.55, n - taper_from)
    R = np.stack([r[0] * s, r[1] * np.ones(n)], axis=1)
    return sweep(path, section(sides, "super", 3.0), R, binormal=(0, 1, 0))


def _bench_end(y, full=True):
    parts = []
    # rear leg + back upright, rear foot scroll (curls back) and top scroll (curls back)
    up = catmull(UPRIGHT, 3)
    if full:
        foot = spiral2d(UPRIGHT[0], 0.0, 0.035, 0.85, cw=True, n=8)[::-1]
        start = np.vstack([foot[:-1], up])
    else:
        up = up[up[:, 1] > 0.37]
        start = up
    top = spiral2d(UPRIGHT[-1], 0.0, 0.032, 0.95, cw=False, n=9)
    path = np.vstack([start, top[1:]])
    parts.append(_iron_tube(path, y, taper_from=len(start)))
    # seat rail
    parts.append(_iron_tube(catmull(SEAT_RAIL, 2), y))
    if not full:
        return parts
    # front leg with forward-curling foot scroll
    leg = catmull([(0.245, 0.43), (0.215, 0.33), (0.205, 0.20), (0.22, 0.09), (0.25, 0.053)], 3)
    foot = spiral2d((0.25, 0.053), math.pi, 0.035, 0.85, cw=False, n=8)
    parts.append(_iron_tube(np.vstack([leg, foot[1:]]), y, taper_from=len(leg)))
    # arm rest with a down-curling front scroll
    arm = catmull([(-0.245, 0.64), (-0.12, 0.66), (0.05, 0.665), (0.20, 0.645), (0.27, 0.615)], 3)
    curl = spiral2d((0.27, 0.615), math.pi / 2 - 0.35, 0.03, 0.9, cw=True, n=8)
    parts.append(_iron_tube(np.vstack([arm, curl[1:]]), y, taper_from=len(arm)))
    # S-shaped arm support
    parts.append(_iron_tube(catmull([(0.235, 0.42), (0.265, 0.48), (0.235, 0.545), (0.255, 0.60)], 2), y,
                            r=(0.012, 0.010)))
    # decorative arch under the seat with small inner curls
    arch = catmull([(0.205, 0.20), (0.10, 0.27), (0.0, 0.29), (-0.11, 0.27), (-0.225, 0.22)], 2)
    parts.append(_iron_tube(arch, y, r=(0.011, 0.009), sides=5))
    for sx, a0, cw in ((0.06, -math.pi / 2, False), (-0.06, -math.pi / 2, True)):
        c = spiral2d((sx, 0.285), a0, 0.03, 0.9, cw=cw, n=8)
        parts.append(_iron_tube(c, y, taper_from=0, r=(0.008, 0.008), sides=5))
    return parts


def _rail_z(x):
    xs = [p[0] for p in SEAT_RAIL][::-1]
    zs = [p[1] for p in SEAT_RAIL][::-1]
    return float(np.interp(x, xs, zs))


def build_bench(out_dir: pathlib.Path):
    half = 0.80
    iron, wood_a, wood_b, bolts = [], [], [], []
    for y in (-0.70, 0.70):
        iron += _bench_end(y)
    iron += _bench_end(0.0, full=False)
    for p in iron:
        p.color(IRON, 0.06, 12, 3)
    sec = section(12, "super", 4.0)
    # seat slats (along y) sitting on the rails
    seat_x = [0.215, 0.135, 0.055, -0.025, -0.105, -0.180]
    for i, x in enumerate(seat_x):
        h = 0.014
        z = _rail_z(x) + IRON_R[0] + h
        w = 0.034 if i else 0.030
        path = np.array([[x, -half, z], [x, half, z]])
        part = sweep(path, sec, (w, h), binormal=(0, 0, 1))
        (wood_a if i % 2 == 0 else wood_b).append(part.color(TEAK_A if i % 2 == 0 else TEAK_B, 0.07, 7, 10 + i))
        for y in (-0.70, 0.0, 0.70):
            bolts.append(lathe([(0, z + h - 0.001), (0.008, z + h - 0.001), (0.0055, z + h + 0.0035),
                                (0, z + h + 0.0045)], 6, center=(x, y, 0)).color((0.10, 0.10, 0.10)))
    # back slats follow the curved upright, offset towards the sitter (+x)
    up = catmull(UPRIGHT, 8)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(up, axis=0), axis=1))])
    for i, z_target in enumerate([0.52, 0.605, 0.69, 0.775]):
        j = int(np.argmin(np.abs(up[:, 1] - z_target)))
        p = up[j]
        t = up[min(j + 1, len(up) - 1)] - up[max(j - 1, 0)]
        t /= np.linalg.norm(t)
        nrm = np.array([-t[1], t[0]])  # left normal of an upward curve = towards -x
        if nrm[0] < 0:
            nrm = -nrm
        h = 0.012
        c = p + nrm * (IRON_R[0] + h)
        d = np.array([t[0], 0, t[1]])
        path = np.array([[c[0], -half, c[1]], [c[0], half, c[1]]])
        part = sweep(path, sec, (h, 0.036), binormal=d)
        (wood_b if i % 2 == 0 else wood_a).append(part.color(TEAK_B if i % 2 == 0 else TEAK_A, 0.07, 7, 20 + i))
    _ = s
    groups = [("cast_iron_frame", "cast_iron", iron, False), ("slats_a", "teak_a", wood_a, False),
              ("slats_b", "teak_b", wood_b, False), ("bolts", "cast_iron", bolts, False)]
    return write_usda(out_dir / "bench.usda", "bench",
                      "Kazam estate park bench, 1.6 m, faces +x. Generated by gen_furniture.py",
                      MATS.values(), groups)


# --------------------------------------------------------------------------- #
# lamp post
# --------------------------------------------------------------------------- #
def build_lamp_post(out_dir: pathlib.Path):
    iron, brass, glass, bulb = [], [], [], []
    base = [(0, 0), (0.19, 0), (0.19, 0.04), None, (0.175, 0.05), (0.17, 0.075), (0.155, 0.095),
            (0.15, 0.11), None, (0.14, 0.12), (0.13, 0.20), (0.117, 0.32), (0.10, 0.45),
            (0.092, 0.52), None, (0.112, 0.535), (0.118, 0.555), (0.112, 0.575), None, (0.09, 0.59),
            (0.08, 0.63), (0.074, 0.70), (0, 0.70)]
    iron.append(lathe(base, 28))

    def flutes(th, z):
        return 1.0 - 0.07 * np.abs(np.sin(6 * th)) ** 0.6

    col = [(0, 0.69), (0.068, 0.69)] + [(0.068 - 0.011 * t, 0.69 + 1.62 * t) for t in np.linspace(0, 1, 6)] + [(0, 2.31)]
    iron.append(lathe(col, 48, rmod=flutes))
    cap = [(0, 2.30), (0.064, 2.30), (0.075, 2.32), (0.082, 2.345), (0.082, 2.365), None, (0.07, 2.375),
           (0.058, 2.40), (0.05, 2.44), (0.046, 2.50), (0.05, 2.53), (0.062, 2.545), (0.062, 2.565),
           (0.048, 2.58), (0.04, 2.62), (0.045, 2.64), (0, 2.645)]
    iron.append(lathe(cap, 24))
    # ladder bar with ball finials and scroll braces (y-z plane)
    bar_z = 2.50
    iron.append(sweep(np.array([[0, -0.33, bar_z], [0, 0.33, bar_z]]), section(10), 0.014))
    for sy in (-1, 1):
        brass.append(lathe([(0, -0.025), (0.012, -0.021), (0.022, -0.01), (0.025, 0.002), (0.02, 0.016),
                            (0.01, 0.024), (0.004, 0.032), (0, 0.04)], 12, center=(0, sy * 0.355, bar_z)))
        brace = catmull([(0.05 * sy, 2.36), (0.12 * sy, 2.40), (0.20 * sy, 2.445), (0.26 * sy, 2.49)], 3)
        curl = spiral2d((0.05 * sy, 2.36), math.pi / 2 if sy > 0 else math.pi / 2, 0.025, 0.85,
                        cw=sy < 0, n=9)[::-1]
        path2 = np.vstack([curl[:-1], brace])
        path = np.stack([np.zeros(len(path2)), path2[:, 0], path2[:, 1]], axis=1)
        n = len(path)
        r = np.stack([np.r_[np.linspace(0.55, 1, len(curl) - 1), np.ones(len(brace))] * 0.008,
                      np.full(n, 0.007)], axis=1)
        iron.append(sweep(path, section(6), r, binormal=(1, 0, 0)))
    # lantern: hexagonal cup, glass, corner posts, flared roof, finial
    ph = 0.0
    cup = [(0, 2.62), (0.03, 2.625), (0.06, 2.66), (0.11, 2.735), (0.145, 2.775), None, (0.15, 2.78),
           (0.15, 2.80), None, (0.13, 2.80), (0, 2.80)]
    iron.append(lathe(cup, 6, phase=ph, flat=True))
    iron.append(lathe([(0, 2.58), (0.012, 2.58), (0.018, 2.60), (0.02, 2.63), (0, 2.63)], 10))
    g_lo, g_hi = (0.132, 2.80), (0.172, 3.02)
    glass.append(lathe([g_lo, g_hi], 6, phase=ph, flat=True))
    for k in range(6):
        a = ph + TAU * k / 6
        d = np.array([math.cos(a), math.sin(a), 0])
        path = np.array([d * g_lo[0] + [0, 0, g_lo[1]], d * g_hi[0] + [0, 0, g_hi[1]]])
        iron.append(sweep(path, section(5), 0.009, caps=True))
    iron.append(lathe([(0.168, 3.0), (0.18, 3.0), (0.18, 3.03), (0.168, 3.03)], 6, phase=ph, flat=True))
    roof = [(0, 3.02), (0.205, 3.02), (0.212, 3.03), None, (0.205, 3.045), (0.17, 3.065), (0.12, 3.10),
            (0.07, 3.135), (0.04, 3.155), (0, 3.158)]
    iron.append(lathe(roof, 6, phase=ph, flat=True))
    brass.append(lathe([(0, 3.15), (0.022, 3.15), (0.016, 3.165), (0.012, 3.17), (0.02, 3.178),
                        (0.024, 3.185), (0.02, 3.193), (0.008, 3.198), (0, 3.20)], 12))
    # bulb + holder inside the glass
    iron.append(lathe([(0, 2.80), (0.016, 2.80), (0.014, 2.84), (0.016, 2.86), (0, 2.86)], 8))
    bulb.append(lathe([(0, 2.855), (0.018, 2.865), (0.034, 2.89), (0.04, 2.92), (0.034, 2.955),
                       (0.02, 2.975), (0, 2.98)], 12))
    for p in iron:
        p.color(IRON, 0.05, 10, 4)
    for p in brass:
        p.color((0.78, 0.62, 0.30))
    for p in glass:
        p.color((1.0, 0.86, 0.60))
    for p in bulb:
        p.color((1.0, 0.92, 0.75))
    groups = [("iron", "cast_iron", iron, False), ("brass", "brass", brass, False),
              ("lantern_glass", "glass_warm", glass, True), ("lantern_bulb", "bulb", bulb, False)]
    return write_usda(out_dir / "lamp_post.usda", "lamp_post",
                      "Kazam estate Victorian lamp post, 3.2 m. Generated by gen_furniture.py",
                      MATS.values(), groups)


# --------------------------------------------------------------------------- #
# plants (urn)
# --------------------------------------------------------------------------- #
def _frame(n):
    n = n / np.linalg.norm(n)
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.8 else np.array([0, 1.0, 0])
    t1 = np.cross(n, a)
    t1 /= np.linalg.norm(t1)
    return t1, np.cross(n, t1), n


def flower(c, n, r, rot):
    t1, t2, n = _frame(np.asarray(n, float))
    P = [np.asarray(c, float)]
    F = []
    for k in range(5):
        a = rot + TAU * k / 5
        pts = []
        for da, rr, lift in ((-0.55, 0.45, 0.10), (0.0, 1.0, 0.28), (0.55, 0.45, 0.10)):
            d = math.cos(a + da) * t1 + math.sin(a + da) * t2
            pts.append(c + r * rr * d + r * lift * n)
        b = len(P)
        P += pts
        F.append([0, b, b + 1, b + 2])
    petals = Part(np.array(P), F)
    ec = np.asarray(c) + n * r * 0.14
    e = r * 0.24
    P = [ec + t1 * e, ec + t2 * e, ec - t1 * e, ec - t2 * e, ec + n * e * 0.8, ec - n * e * 0.5]
    F = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [1, 0, 5], [2, 1, 5], [3, 2, 5], [0, 3, 5]]
    return petals, Part(np.array(P), F)


def build_urn(out_dir: pathlib.Path):
    stone, stone_d, soil = [], [], []
    plinth = [(0, 0), (0.205, 0), (0.205, 0.035), None, (0.19, 0.045), (0.182, 0.055), (0.17, 0.07),
              None, (0.162, 0.075), (0.162, 0.25), None, (0.17, 0.258), (0.185, 0.272), (0.197, 0.29),
              (0.197, 0.315), None, (0.185, 0.32), (0, 0.32)]
    stone_d.append(lathe(plinth, 24, phase=0.0, shape_n=7.0))

    def gadroon(th, z):
        w = np.clip((z - 0.47) / 0.04, 0, 1) * np.clip((0.63 - z) / 0.03, 0, 1)
        lobe = np.abs(np.cos(4 * th)) ** 0.45
        return 1.0 - 0.10 * w * (1.0 - lobe)

    body = [(0, 0.32), (0.135, 0.32), (0.135, 0.342), (0.12, 0.357), (0.10, 0.368), (0.072, 0.39),
            (0.056, 0.425), None, (0.075, 0.44), (0.075, 0.458), None,
            (0.10, 0.49), (0.15, 0.53), (0.185, 0.575), (0.198, 0.615), (0.195, 0.64), None,
            (0.21, 0.645), (0.212, 0.665), (0.198, 0.675), (0.212, 0.75), (0.24, 0.80),
            (0.268, 0.835), (0.258, 0.852), (0.24, 0.85), (0.212, 0.80), (0.205, 0.775), (0, 0.775)]
    stone.append(lathe(body, 32, rmod=gadroon))
    # scroll handles at +-y
    for sy in (-1, 1):
        pts2 = catmull([(0.192, 0.60), (0.24, 0.625), (0.272, 0.68), (0.27, 0.74), (0.255, 0.78)], 3)
        curl = spiral2d((0.255, 0.78), 0.0, 0.022, 0.8, cw=False, n=7)
        p2 = np.vstack([pts2, curl[1:]])
        path = np.stack([np.zeros(len(p2)), sy * p2[:, 0], p2[:, 1]], axis=1)
        n = len(path)
        r = np.r_[np.ones(len(pts2)), np.linspace(1, 0.6, len(curl) - 1)] * 0.013
        stone.append(sweep(path, section(6), r))
    for p in stone:
        p.color(STONE, 0.08, 8, 31)
    for p in stone_d:
        p.color(STONE_DARK, 0.08, 8, 32)
    # soil
    sprof = [(0, 0.806), (0.07, 0.804), (0.15, 0.798), (0.218, 0.785)]
    soil.append(lathe(sprof[::-1][::-1], 20).color((0.24, 0.16, 0.10), 0.1, 30, 33))
    soil[0].F = [f[::-1] for f in soil[0].F]  # profile runs outward along the top: flip to face up
    # plant: filler mound (blobs), thriller spike, spiller ivy, flowers
    rng = np.random.RandomState(7)
    leaf, leaf_d, spike = [], [], []
    mound = [((0.0, 0.0, 0.88), (0.12, 0.12, 0.09)), ((0.10, 0.05, 0.85), (0.09, 0.09, 0.07)),
             ((-0.09, 0.07, 0.85), (0.09, 0.09, 0.07)), ((0.06, -0.10, 0.85), (0.09, 0.09, 0.07)),
             ((-0.07, -0.09, 0.85), (0.085, 0.085, 0.065)), ((0.13, -0.06, 0.835), (0.07, 0.07, 0.05)),
             ((-0.13, -0.02, 0.835), (0.07, 0.07, 0.05))]
    for i, (c, r) in enumerate(mound):
        b = blob(c, r, sub=1, amp=0.3, freq=11, seed=40 + i)
        (leaf if i % 2 == 0 else leaf_d).append(b.color((0.20, 0.42, 0.15) if i % 2 == 0 else (0.13, 0.30, 0.12),
                                                        0.15, 20, 50 + i))
    for k in range(9):
        a = TAU * k / 9 + rng.uniform(-0.2, 0.2)
        tilt = rng.uniform(0.15, 0.45)
        L = rng.uniform(0.22, 0.32)
        d = np.array([math.cos(a) * math.sin(tilt), math.sin(a) * math.sin(tilt), math.cos(tilt)])
        side = np.array([-math.sin(a), math.cos(a), 0.0]) * 0.014
        base = np.array([0, 0, 0.90])
        P, F = [], []
        for j, t in enumerate(np.linspace(0, 1, 4)):
            c = base + d * L * t + np.array([0, 0, -0.08 * t * t])  # arch over
            w = (1 - t) ** 0.8 + 0.02
            P += [c - side * w, c + side * w]
        for j in range(3):
            F.append([2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 2])
        spike.append(Part(np.array(P), F).color((0.42, 0.20, 0.30)))
    for k in range(5):  # trailing ivy over the rim
        a = TAU * k / 5 + 0.3
        rim = np.array([math.cos(a), math.sin(a), 0])
        pts = [rim * 0.19 + [0, 0, 0.855], rim * 0.27 + [0, 0, 0.872], rim * 0.282 + [0, 0, 0.81],
               rim * 0.236 + [0, 0, 0.73], rim * 0.222 + [0, 0, 0.66], rim * 0.226 + [0, 0, 0.59]]
        curve = catmull(pts, 2)[1:]
        stem = sweep(curve, section(3), np.linspace(0.0035, 0.002, len(curve)), caps=False)
        leaf_d.append(stem.color((0.16, 0.26, 0.10)))
        side0 = np.cross([0, 0, 1], rim)
        for j, c in enumerate(curve):
            sgn = 1 if j % 2 else -1
            nxt = curve[min(j + 1, len(curve) - 1)] - curve[max(j - 1, 0)]
            down = nxt / np.linalg.norm(nxt)
            side = side0 * sgn
            nn = np.cross(down, side0)  # roughly outward
            if nn @ rim < 0:
                nn = -nn
            ctr = c + side * 0.012 + nn * 0.003
            tip = ctr + side * 0.026 + down * 0.014
            P = [ctr - down * 0.004 - side * 0.008, ctr - down * 0.016 + side * 0.01 + nn * 0.003, tip + nn * 0.005,
                 ctr + down * 0.016 + side * 0.008 + nn * 0.003]
            leaf_d.append(Part(np.array(P), [[0, 1, 2, 3]]).color((0.13, 0.30, 0.12), 0.1, 10, 60 + j))
    petals = {"petal_pink": [], "petal_white": [], "petal_red": []}
    eyes = []
    names = list(petals)
    for k in range(18):
        i = k % len(mound)
        c, r = mound[i]
        u = rng.uniform(0, TAU)
        v = rng.uniform(0.15, 0.95)
        n = np.array([math.cos(u) * math.sin(v * 1.2), math.sin(u) * math.sin(v * 1.2), math.cos(v * 1.2)])
        pos = np.asarray(c) + n * np.asarray(r) * 1.05
        pt, eye = flower(pos, n + np.array([0, 0, 0.6]), 0.034, rng.uniform(0, TAU))
        nm = names[k % 3]
        petals[nm].append(pt.color(MATS[nm].srgb))
        eyes.append(eye.color((0.98, 0.80, 0.20)))
    groups = [("plinth", "stone_dark", stone_d, False), ("urn", "stone", stone, False),
              ("soil", "soil", soil, False), ("foliage", "leaf", leaf, False),
              ("foliage_dark", "leaf_dark", leaf_d, True), ("spike_leaves", "spike", spike, True)]
    groups += [(f"flowers_{nm.split('_')[1]}", nm, petals[nm], True) for nm in names]
    groups.append(("flower_eyes", "flower_eye", eyes, False))
    return write_usda(out_dir / "urn.usda", "urn",
                      "Kazam estate stone urn on plinth with planting. Generated by gen_furniture.py",
                      MATS.values(), groups)


# --------------------------------------------------------------------------- #
# birdbath
# --------------------------------------------------------------------------- #
def build_birdbath(out_dir: pathlib.Path):
    stone, moss, water = [], [], []
    ped = [(0, 0), (0.20, 0), (0.20, 0.028), None, (0.19, 0.04), (0.175, 0.048), None, (0.17, 0.05),
           (0.15, 0.075), (0.125, 0.10), (0.11, 0.12), (0.095, 0.135), None, (0.085, 0.14), (0.075, 0.165),
           (0.066, 0.22), (0.072, 0.29), (0.088, 0.36), (0.088, 0.42), (0.072, 0.48), (0.058, 0.53),
           (0.054, 0.555), None, (0.068, 0.565), (0.068, 0.585), None, (0.06, 0.59), (0.075, 0.615),
           (0.11, 0.65), (0.15, 0.675), (0.16, 0.685), (0, 0.69)]
    stone.append(lathe(ped, 28))
    dish = [(0, 0.678), (0.12, 0.682), (0.21, 0.70), (0.27, 0.725), (0.30, 0.748), None, (0.31, 0.755),
            (0.318, 0.772), (0.316, 0.788), (0.306, 0.797), (0.29, 0.80), (0.276, 0.795), (0.268, 0.787),
            (0.24, 0.768), (0.18, 0.752), (0.09, 0.744), (0, 0.742)]
    stone.append(lathe(dish, 36))
    for p in stone:
        p.color(STONE, 0.08, 7, 71)
        # weathering: darker and greener near the ground and in the dish
        low = np.clip(1.0 - p.P[:, 2] / 0.12, 0, 1)
        p.C = p.C * (1 - 0.35 * low)[:, None] + np.outer(low, lin3((0.30, 0.36, 0.20))) * 0.35
    # moss patches at the foot of the base
    rng = np.random.RandomState(11)
    for k in range(4):
        a = TAU * k / 4 + rng.uniform(-0.4, 0.4)
        c = (0.20 * math.cos(a), 0.20 * math.sin(a), 0.004)
        moss.append(blob(c, (0.022, 0.05, 0.012), sub=1, amp=0.35, freq=45, seed=80 + k,
                         R=rot_z(a)).color((0.36, 0.42, 0.25), 0.15, 30, 90 + k))
    # water surface with a faint ripple
    wprof = [(0, 0.776)] + [(r, 0.776) for r in np.linspace(0.08, 0.262, 3)]
    wpart = lathe(wprof, 36)
    rr = np.linalg.norm(wpart.P[:, :2], axis=1)
    wpart.P[:, 2] += 0.0012 * np.sin(rr * 90.0) * (rr > 0.05) * (rr < 0.25)
    wpart.F = [f[::-1] for f in wpart.F]  # profile runs outward along the top: flip to face up
    water.append(wpart.color((0.30, 0.48, 0.52)))
    # sparrow perched on the rim, facing the water
    a = math.radians(35.0)
    rim = np.array([0.297 * math.cos(a), 0.297 * math.sin(a), 0.799])
    Rb = rot_z(a + math.pi / 2 + 0.5)  # side-on to the outside, head turned a little to the water
    bird = {"bird_brown": [], "bird_cream": [], "bird_dark": [], "beak": []}

    def add(key, part):
        part.xform(Rb, rim)
        bird[key].append(part.color(MATS[key].srgb, 0.06, 40, 100))

    add("bird_brown", blob((0.0, 0, 0.040), (0.050, 0.030, 0.030), sub=2, amp=0.03, seed=5, R=rot_y(-0.30)))
    add("bird_cream", blob((0.012, 0, 0.032), (0.036, 0.024, 0.024), sub=1, R=rot_y(-0.2)))
    add("bird_brown", blob((0.044, 0, 0.072), (0.022, 0.021, 0.021), sub=1, amp=0.02))
    add("bird_cream", blob((0.052, 0, 0.064), (0.013, 0.015, 0.012), sub=1))
    for sy in (-1, 1):
        add("bird_brown", blob((-0.005, sy * 0.024, 0.047), (0.038, 0.008, 0.017), sub=1, R=rot_y(-0.35)))
        add("bird_dark", blob((0.059, sy * 0.0135, 0.077), (0.0042, 0.0042, 0.0042), sub=0))
        add("bird_dark", sweep(np.array([[0.005, sy * 0.009, 0.016], [0.007, sy * 0.010, 0.0]]),
                               section(4), 0.0022))
    add("beak", lathe([(0, -0.001), (0.006, 0.0), (0.0, 0.017)], 6).xform(rot_y(math.pi / 2), (0.062, 0, 0.069)))
    tail = Part(np.array([[-0.035, -0.010, 0.046], [-0.035, 0.010, 0.046], [-0.095, 0.019, 0.064],
                          [-0.098, 0.0, 0.062], [-0.095, -0.019, 0.064]]), [[0, 1, 2, 3, 4]])
    add("bird_brown", tail)
    groups = [("birdbath", "stone", stone, False), ("moss", "moss", moss, False),
              ("water", "water", water, False)]
    groups += [(f"sparrow_{k}", k, v, k == "bird_brown") for k, v in bird.items()]
    return write_usda(out_dir / "birdbath.usda", "birdbath",
                      "Kazam estate stone birdbath with water and a sparrow. Generated by gen_furniture.py",
                      MATS.values(), groups)


# --------------------------------------------------------------------------- #
# entry points
# --------------------------------------------------------------------------- #
def build(out_dir: pathlib.Path) -> dict:
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    builders = {"bench.usda": build_bench, "lamp_post.usda": build_lamp_post,
                "urn.usda": build_urn, "birdbath.usda": build_birdbath}
    man = {"files": [], "bbox": {}, "triangles": {}, "root_prims": {}, "static": True,
           "notes": "Pure scenery, no physics. Origin centre of footprint on the ground; bench faces +x."}
    for fname, fn in builders.items():
        tris, bbox = fn(out_dir)
        man["files"].append(fname)
        man["bbox"][fname] = bbox
        man["triangles"][fname] = int(tris)
        man["root_prims"][fname] = "/" + fname[:-5]
    return man


def main() -> None:
    repo = pathlib.Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=pathlib.Path, default=repo / "build" / "estate-assets")
    args = ap.parse_args()
    print(json.dumps(build(args.out), indent=2))


if __name__ == "__main__":
    main()
