"""Generate the estate's shrubs, hedges and beds as USD ASCII.

Files (all origins at the centre of the footprint on the ground, Z up, metres):
    hedge_segment.usda    clipped boxwood hedge, 1.0 (x) x 0.6 (y) x 1.0 (z), tiles end to end
    shrub_round.usda      natural rounded shrub, 1.2 m across
    shrub_flowering.usda  1.3 m hydrangea with pink / white / blue blossom clusters
    topiary_cone.usda     1.8 m spiral topiary in a lathed stone urn
    flower_bed.usda       2.0 x 1.0 m mulch bed, edging stones, ~60 small flowers
    planter_box.usda      brick planter 5.0 (x) x 0.8 x 0.6 m, stone coping, soil top

Everything is procedural (numpy, fixed seeds). Each mesh carries per-vertex
primvars:displayColor and is bound to a UsdPreviewSurface whose diffuseColor
reads that primvar through a UsdPrimvarReader_float3, so the colour variation
survives in a ray tracer. Colours are written linear (authored here in sRGB).
No physics: pure scenery for estate.usda to reference.

Run on its own:
    uv run --with numpy python scripts/assets/gen_shrubs.py [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib

import numpy as np

NAME = "shrubs"

TAU = 2.0 * math.pi

# --------------------------------------------------------------------------- #
# materials (sRGB fallback colour, roughness)
# --------------------------------------------------------------------------- #
MATERIALS = {
    "Foliage": ((0.22, 0.38, 0.15), 0.9),
    "Leaves": ((0.25, 0.42, 0.16), 0.72),
    "Blossom": ((0.90, 0.62, 0.78), 0.7),
    "Petals": ((0.92, 0.40, 0.40), 0.6),
    "Bark": ((0.30, 0.22, 0.15), 0.90),
    "Stone": ((0.68, 0.65, 0.60), 0.85),
    "Mulch": ((0.20, 0.13, 0.08), 0.97),
    "Soil": ((0.22, 0.15, 0.10), 0.97),
    "Brick": ((0.58, 0.28, 0.20), 0.86),
    "Mortar": ((0.62, 0.60, 0.56), 0.95),
}


# --------------------------------------------------------------------------- #
# small numeric helpers
# --------------------------------------------------------------------------- #
def _srgb_to_lin(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, float), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _norm(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def _vertex_normals(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    n = np.zeros_like(p)
    for k in range(3):
        np.add.at(n, t[:, k], fn)
    bad = np.linalg.norm(n, axis=1) < 1e-14
    n[bad] = (0.0, 0.0, 1.0)
    return _norm(n)


def _face_normals(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])


def make_noise(seed: int, n: int = 18, freq: float = 4.0, spread: float = 2.0,
               period_x: float | None = None):
    """Sum of random plane-wave sines: smooth, deterministic, std ~ 1.

    freq is in radians per metre; the components span freq .. freq*2**spread.
    With period_x the x wavenumbers are snapped so f(x + period_x) == f(x).
    """
    rng = np.random.default_rng(seed)
    dirs = _norm(rng.normal(size=(n, 3)))
    f = freq * 2.0 ** rng.uniform(0.0, spread, n)
    k = dirs * f[:, None]
    if period_x:
        step = TAU / period_x
        k[:, 0] = np.round(k[:, 0] / step) * step
    phase = rng.uniform(0.0, TAU, n)
    amp = 1.0 / f
    amp = amp / math.sqrt(float(np.sum(amp ** 2)) / 2.0)

    def fn(p):
        p = np.asarray(p, float)
        return np.sin(p @ k.T + phase) @ amp

    return fn


def grid_tris(rows: int, cols: int, wrap: bool = False, flip: bool = False) -> np.ndarray:
    """Triangles of a rows x cols vertex grid (index = r*cols + c).

    Triangle (r,c),(r,c+1),(r+1,c+1) has normal (col direction) x (row direction).
    """
    cmax = cols if wrap else cols - 1
    r, c = np.meshgrid(np.arange(rows - 1), np.arange(cmax), indexing="ij")
    r = r.ravel()
    c = c.ravel()
    c1 = (c + 1) % cols
    a = r * cols + c
    b = r * cols + c1
    cc = (r + 1) * cols + c1
    d = (r + 1) * cols + c
    t = np.concatenate([np.stack([a, b, cc], 1), np.stack([a, cc, d], 1)])
    if flip:
        t = t[:, ::-1]
    return t


_ICO_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def icosphere(level: int) -> tuple[np.ndarray, np.ndarray]:
    if level in _ICO_CACHE:
        v, f = _ICO_CACHE[level]
        return v.copy(), f.copy()
    t = (1.0 + 5.0 ** 0.5) / 2.0
    verts = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
             (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
             (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
             (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    verts = [np.array(v, float) / np.linalg.norm(v) for v in verts]
    for _ in range(level):
        cache: dict[tuple[int, int], int] = {}

        def mid(i, j):
            key = (min(i, j), max(i, j))
            if key not in cache:
                m = verts[i] + verts[j]
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]

        nf = []
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = nf
    v = np.array(verts)
    f = np.array(faces, int)
    fn = _face_normals(v, f)
    cen = v[f].mean(axis=1)
    if np.mean(np.sum(fn * cen, axis=1)) < 0:
        f = f[:, ::-1]
    _ICO_CACHE[level] = (v, f)
    return v.copy(), f.copy()


def tube(path: np.ndarray, radii, sides: int):
    """Tube along a polyline; returns points, tris (outward), radial dirs."""
    path = np.asarray(path, float)
    radii = np.broadcast_to(np.asarray(radii, float), (len(path),))
    T = _norm(np.gradient(path, axis=0))
    ref = np.array([0.0, 0.0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    N = [_norm(np.cross(T[0], ref))]
    for k in range(1, len(path)):
        n = N[-1] - T[k] * np.dot(N[-1], T[k])
        N.append(_norm(n))
    N = np.array(N)
    B = np.cross(T, N)
    ang = TAU * np.arange(sides) / sides
    rad = (np.cos(ang)[None, :, None] * N[:, None, :] + np.sin(ang)[None, :, None] * B[:, None, :])
    pts = path[:, None, :] + radii[:, None, None] * rad
    tris = grid_tris(len(path), sides, wrap=True)
    return pts.reshape(-1, 3), tris, rad.reshape(-1, 3)


def lathe(profile, segs: int):
    """Revolve (r, z) profile about +z. Profile order outer-up, over, inner-down."""
    prof = np.asarray(profile, float)
    ang = TAU * np.arange(segs) / segs
    pts = np.stack([prof[:, None, 0] * np.cos(ang)[None, :],
                    prof[:, None, 0] * np.sin(ang)[None, :],
                    np.repeat(prof[:, None, 1], segs, axis=1)], axis=-1)
    return pts.reshape(-1, 3), grid_tris(len(prof), segs, wrap=True)


def sample_surface(rng, p, t, n, vn=None):
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    idx = rng.choice(len(t), size=n, p=area / area.sum())
    r1 = np.sqrt(rng.random(n))[:, None]
    r2 = rng.random(n)[:, None]
    w0, w1, w2 = 1 - r1, r1 * (1 - r2), r1 * r2
    pos = w0 * a[idx] + w1 * b[idx] + w2 * c[idx]
    if vn is None:
        nrm = _norm(np.cross(b - a, c - a))[idx]
    else:
        nrm = _norm(w0 * vn[t[idx, 0]] + w1 * vn[t[idx, 1]] + w2 * vn[t[idx, 2]])
    return pos, nrm


def leaf_cards(rng, pos, nrm, length, width_ratio, tilt, radial=None, lift=0.002, fold=0.15):
    """Kite-shaped leaf cards (4 verts, 2 tris), front face toward the surface normal."""
    N = len(pos)
    n = _norm(nrm)
    rnd = rng.normal(size=(N, 3))
    t1 = _norm(rnd - n * np.sum(rnd * n, axis=1, keepdims=True))
    tl = np.broadcast_to(np.asarray(tilt, float), (N,))[:, None]
    axis = t1 * np.cos(tl) + n * np.sin(tl)
    w = _norm(np.cross(axis, n))
    cn = _norm(np.cross(w, axis))
    L = np.broadcast_to(np.asarray(length, float), (N,))[:, None]
    W = L * width_ratio
    base = pos + n * lift - axis * L * 0.15
    v0 = base
    v1 = base + axis * 0.45 * L + w * 0.5 * W + cn * fold * W
    v2 = base + axis * L - cn * 0.05 * L
    v3 = base + axis * 0.45 * L - w * 0.5 * W + cn * fold * W
    pts = np.stack([v0, v1, v2, v3], axis=1).reshape(-1, 3)
    k = np.arange(N)[:, None] * 4
    tris = np.concatenate([k + np.array([0, 1, 2]), k + np.array([0, 2, 3])])
    rdir = n if radial is None else _norm(radial)
    vn = _norm(0.35 * cn + 0.65 * rdir)
    vn = np.repeat(vn, 4, axis=0)
    return pts, tris, vn


# --------------------------------------------------------------------------- #
# mesh accumulator and USDA writer
# --------------------------------------------------------------------------- #
class MeshBuf:
    def __init__(self, name: str, material: str, double_sided: bool = False):
        self.name, self.material, self.double_sided = name, material, double_sided
        self.p, self.t, self.c, self.n = [], [], [], []
        self.count = 0

    def add(self, pts, tris, cols, nrm=None):
        pts = np.asarray(pts, float)
        tris = np.asarray(tris, int)
        if nrm is None:
            nrm = _vertex_normals(pts, tris)
        cols = np.array(np.broadcast_to(np.asarray(cols, float), pts.shape))
        self.p.append(pts)
        self.t.append(tris + self.count)
        self.c.append(cols)
        self.n.append(np.asarray(nrm, float))
        self.count += len(pts)

    def arrays(self):
        return (np.concatenate(self.p), np.concatenate(self.t),
                np.concatenate(self.c), np.concatenate(self.n))


def _f(v: float, prec: int) -> str:
    s = f"{v:.{prec}f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0", "-") else s


def _vec(arr, prec) -> str:
    return "[" + ", ".join("(" + ", ".join(_f(x, prec) for x in row) + ")" for row in arr) + "]"


def _write_usda(path: pathlib.Path, root: str, meshes: list[MeshBuf]) -> dict:
    used = []
    for m in meshes:
        if m.material not in used:
            used.append(m.material)
    out = ["#usda 1.0", "(", f'    defaultPrim = "{root}"', "    metersPerUnit = 1",
           '    upAxis = "Z"', ")", "", f'def Xform "{root}" (', '    kind = "component"', ")",
           "{", '    def Scope "Looks"', "    {"]
    for mat in used:
        col, rough = MATERIALS[mat]
        lin = _srgb_to_lin(col)
        lc = "(" + ", ".join(_f(x, 4) for x in lin) + ")"
        base = f"/{root}/Looks/{mat}"
        out += [f'        def Material "{mat}"', "        {",
                f"            token outputs:surface.connect = <{base}/PreviewSurface.outputs:surface>",
                "", '            def Shader "PreviewSurface"', "            {",
                '                uniform token info:id = "UsdPreviewSurface"',
                f"                color3f inputs:diffuseColor = {lc}",
                f"                color3f inputs:diffuseColor.connect = <{base}/VertexColor.outputs:result>",
                "                float inputs:metallic = 0",
                f"                float inputs:roughness = {rough}",
                "                token outputs:surface", "            }", "",
                '            def Shader "VertexColor"', "            {",
                '                uniform token info:id = "UsdPrimvarReader_float3"',
                f"                float3 inputs:fallback = {lc}",
                '                string inputs:varname = "displayColor"',
                "                float3 outputs:result", "            }", "        }"]
    out += ["    }"]
    lo_all, hi_all, tri_total = None, None, 0
    for m in meshes:
        p, t, c, n = m.arrays()
        assert np.all(np.isfinite(p)) and np.all(np.isfinite(n)) and np.all(np.isfinite(c)), m.name
        lo, hi = p.min(axis=0), p.max(axis=0)
        lo_all = lo if lo_all is None else np.minimum(lo_all, lo)
        hi_all = hi if hi_all is None else np.maximum(hi_all, hi)
        tri_total += len(t)
        out += ["", f'    def Mesh "{m.name}" (', '        prepend apiSchemas = ["MaterialBindingAPI"]',
                "    )", "    {",
                f"        uniform bool doubleSided = {1 if m.double_sided else 0}",
                f"        float3[] extent = {_vec([lo, hi], 4)}",
                "        int[] faceVertexCounts = [" + ", ".join(["3"] * len(t)) + "]",
                "        int[] faceVertexIndices = [" + ", ".join(str(int(i)) for i in t.ravel()) + "]",
                f"        rel material:binding = </{root}/Looks/{m.material}>",
                f"        normal3f[] normals = {_vec(n, 3)} (", '            interpolation = "vertex"', "        )",
                '        uniform token orientation = "rightHanded"',
                f"        point3f[] points = {_vec(p, 4)}",
                f"        color3f[] primvars:displayColor = {_vec(_srgb_to_lin(c), 4)} (",
                '            interpolation = "vertex"', "        )",
                '        uniform token subdivisionScheme = "none"', "    }"]
    out += ["}", ""]
    path.write_text("\n".join(out))
    return {"bbox": [[round(float(x), 4) for x in lo_all], [round(float(x), 4) for x in hi_all]],
            "triangles": int(tri_total)}


def _jitter(rng, base, n, amt):
    base = np.asarray(base, float)
    return np.clip(base[None, :] * (1.0 + rng.uniform(-amt, amt, (n, 1)))
                   + rng.uniform(-amt * 0.3, amt * 0.3, (n, 3)) * base.mean(), 0, 1)


def _mix(a, b, t):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    t = np.asarray(t, float)[..., None]
    return a * (1 - t) + b * t


# --------------------------------------------------------------------------- #
# shared bush body
# --------------------------------------------------------------------------- #
def _bush_body(rng, seed, lobes, centre, level, radius_xy, height, amp, freq):
    """Union of lobe spheres (smooth max of ray exits) + noise, flattened base."""
    v, f = icosphere(level)
    centre = np.asarray(centre, float)
    lc = np.array([l[0] for l in lobes], float)
    lr = np.array([l[1] for l in lobes], float)
    oc = centre[None, :] - lc  # (L,3)
    b = v @ oc.T  # (V,L)
    cterm = np.sum(oc ** 2, axis=1) - lr ** 2
    disc = b ** 2 - cterm[None, :]
    tex = np.where(disc > 0, -b + np.sqrt(np.maximum(disc, 0.0)), -1.0)
    k = 22.0
    r = np.log(np.sum(np.exp(k * np.maximum(tex, 0.0)), axis=1)) / k
    p0 = centre + v * r[:, None]
    n1 = make_noise(seed, 20, freq, 1.6)
    n2 = make_noise(seed + 1, 20, freq * 3.2, 1.2)
    d = n1(p0) * 0.7 + n2(p0) * 0.3
    p = p0 + v * (amp * d)[:, None]
    # normalise to the requested size
    rxy = np.max(np.hypot(p[:, 0], p[:, 1]))
    p[:, 0] *= radius_xy / rxy
    p[:, 1] *= radius_xy / rxy
    p[:, 2] *= height / p[:, 2].max()
    h = 0.06
    low = p[:, 2] < h
    p[low, 2] = h * np.exp((p[low, 2] - h) / h)
    vn = _vertex_normals(p, f)
    return p, f, vn, d


def _stems(rng, n, spread, top_r, top_z, r0=0.018, r1=0.009):
    pts_all, tri_all, off = [], [], 0
    for i in range(n):
        a = TAU * i / n + rng.uniform(-0.4, 0.4)
        rr = spread * rng.uniform(0.3, 1.0)
        base = np.array([rr * math.cos(a), rr * math.sin(a), -0.01])
        top = np.array([top_r * math.cos(a + 0.3), top_r * math.sin(a + 0.3), top_z * rng.uniform(0.8, 1.1)])
        s = np.linspace(0, 1, 4)[:, None]
        path = base * (1 - s) + top * s
        path[:, :2] += rng.normal(0, 0.01, (4, 2))
        p, t, _ = tube(path, np.linspace(r0, r1, 4), 5)
        pts_all.append(p)
        tri_all.append(t + off)
        off += len(p)
    return np.concatenate(pts_all), np.concatenate(tri_all)


# --------------------------------------------------------------------------- #
# 1. hedge_segment
# --------------------------------------------------------------------------- #
def _hedge_segment() -> list[MeshBuf]:
    rng = np.random.default_rng(1101)
    L, H = 1.0, 0.975
    hw_b, hw_t, rc = 0.285, 0.265, 0.13
    # dense profile in (y, z): left bottom -> up -> over top -> down right
    pts2 = []
    for z in np.linspace(0.0, H - rc, 60):
        hw = hw_b + (hw_t - hw_b) * z / (H - rc)
        foot = 0.03 * max(0.0, 1.0 - z / 0.12) ** 2
        pts2.append((-(hw - foot), z))
    for a in np.linspace(math.pi, math.pi / 2, 30)[1:]:
        pts2.append((-hw_t + rc + rc * math.cos(a), H - rc + rc * math.sin(a)))
    for y in np.linspace(-hw_t + rc, hw_t - rc, 30)[1:]:
        pts2.append((y, H))
    right = [(-y, z) for (y, z) in reversed(pts2[:-29])]
    pts2 = pts2 + right[1:]
    pts2 = np.array(pts2)
    seg = np.linalg.norm(np.diff(pts2, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    M = 50
    st = np.linspace(0, s[-1], M)
    prof = np.stack([np.interp(st, s, pts2[:, 0]), np.interp(st, s, pts2[:, 1])], 1)
    tang = np.gradient(prof, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    pn = np.stack([-tang[:, 1], tang[:, 0]], 1)  # rotate: outward for this order
    # ensure outward at the top point (normal should be +z)
    if pn[M // 2, 1] < 0:
        pn = -pn
    NX = 25
    xs = np.linspace(-L / 2, L / 2, NX)
    n1 = make_noise(11, 16, 9.0, 1.3, period_x=L)
    n2 = make_noise(12, 18, 30.0, 1.0, period_x=L)
    Y = prof[:, None, 0] + 0.0 * xs[None, :]
    Z = prof[:, None, 1] + 0.0 * xs[None, :]
    X = np.broadcast_to(xs[None, :], Y.shape)
    base = np.stack([X, Y, Z], -1).reshape(-1, 3)
    n3 = make_noise(13, 18, 20.0, 1.0, period_x=L)
    d = 0.014 * n1(base) + 0.016 * np.abs(n3(base)) + 0.006 * n2(base)
    zb = base[:, 2]
    d = d * np.clip(zb / 0.05, 0, 1)  # keep the foot on the ground line
    nrm2 = np.repeat(pn[:, None, :], NX, axis=1).reshape(-1, 2)
    body = base.copy()
    body[:, 1] += nrm2[:, 0] * d
    body[:, 2] += nrm2[:, 1] * d
    body[:, 2] = np.minimum(body[:, 2], H + 0.02)
    tris = grid_tris(M, NX, wrap=False)
    fn = _face_normals(body, tris)
    if np.mean(fn[:, 2][tris[:, 0] // NX == M // 2]) < 0:
        tris = tris[:, ::-1]
    vn = _vertex_normals(body, tris)
    # colours: AO from displacement, darker at the foot, fresh growth on top
    dark = np.array([0.10, 0.21, 0.07])
    mid = np.array([0.19, 0.34, 0.12])
    light = np.array([0.33, 0.47, 0.18])
    dn = np.clip(0.5 + d / 0.04, 0, 1)
    col = _mix(dark, mid, dn)
    col = _mix(col, light, np.clip((zb - 0.75) / 0.3, 0, 1) * 0.5 * dn)
    col *= (0.75 + 0.25 * np.clip(zb / 0.35, 0, 1))[:, None]
    mott = make_noise(14, 20, 60.0, 1.0, period_x=L)(base)
    col *= (0.85 + 0.15 * np.clip(mott, -1, 1))[:, None]
    foliage = MeshBuf("foliage", "Foliage")
    foliage.add(body, tris, col, vn)
    # end caps (flat, coincide back to back when tiled)
    for side, x in ((-1, -L / 2), (1, L / 2)):
        ring = body.reshape(M, NX, 3)[:, 0 if side < 0 else NX - 1, :]
        cen = np.array([x, 0.0, 0.45])
        cp = np.vstack([cen, ring])
        idx = np.arange(1, M + 1)
        nxt = np.roll(idx, -1)
        ct = np.stack([np.zeros(M, int), idx, nxt], 1)
        if np.mean(_face_normals(cp, ct)[:, 0]) * side < 0:
            ct = ct[:, ::-1]
        cn = np.tile([float(side), 0.0, 0.0], (M + 1, 1))
        ccol = np.vstack([dark * 0.8, col.reshape(M, NX, 3)[:, 0 if side < 0 else NX - 1, :] * 0.85])
        foliage.add(cp, ct, ccol, cn)
    # leaf cards: flat-lying boxwood leaves plus sprigs poking out
    nleaf = 2650
    pos, nrm = sample_surface(rng, body, tris, nleaf * 2, vn)
    keep = (np.abs(pos[:, 0]) < 0.49) & (pos[:, 2] > 0.05)
    pos, nrm = pos[keep][:nleaf - 250], nrm[keep][:nleaf - 250]
    # a few flat-lying leaves on the end faces (hidden inside the neighbour when tiled)
    ncap = 250
    cs = np.where(rng.random(ncap) < 0.5, -1.0, 1.0)
    cy = rng.uniform(-0.24, 0.24, ncap)
    cz = rng.uniform(0.06, H - 0.06, ncap)
    cpos = np.column_stack([cs * (L / 2), cy, cz])
    cnrm = np.column_stack([cs, np.zeros(ncap), np.zeros(ncap)])
    pos, nrm = np.vstack([pos, cpos]), np.vstack([nrm, cnrm])
    nleaf = len(pos)
    sprig = (rng.random(nleaf) < 0.16) & (np.abs(pos[:, 0]) < 0.46)
    length = np.where(sprig, rng.uniform(0.04, 0.06, nleaf), rng.uniform(0.026, 0.04, nleaf))
    tilt = np.where(sprig, rng.uniform(0.7, 1.1, nleaf), rng.uniform(0.1, 0.5, nleaf))
    lp, lt, ln = leaf_cards(rng, pos, nrm, length, 0.58, tilt, lift=rng.uniform(0.0, 0.012, nleaf)[:, None])
    lc = _mix(np.array([0.15, 0.30, 0.10]), np.array([0.36, 0.52, 0.20]),
              np.clip(rng.uniform(0, 1, nleaf) * 0.7 + (pos[:, 2] - 0.4) * 0.6 + sprig * 0.3, 0, 1))
    lc = np.repeat(lc, 4, axis=0)
    lc[2::4] *= 1.12
    leaves = MeshBuf("leaves", "Leaves", double_sided=True)
    leaves.add(lp, lt, lc, ln)
    return [foliage, leaves]


# --------------------------------------------------------------------------- #
# 2. shrub_round
# --------------------------------------------------------------------------- #
def _shrub_round() -> list[MeshBuf]:
    rng = np.random.default_rng(2202)
    lobes = [((0.0, 0.0, 0.45), 0.45), ((0.04, -0.05, 0.68), 0.30)]
    for i in range(6):
        a = TAU * i / 6 + rng.uniform(-0.25, 0.25)
        lobes.append(((0.28 * math.cos(a), 0.28 * math.sin(a), rng.uniform(0.33, 0.50)),
                      rng.uniform(0.29, 0.36)))
    H = 0.93
    p, f, vn, d = _bush_body(rng, 21, lobes, (0, 0, 0.42), 3, 0.58, H, 0.09, 6.0)
    zf = p[:, 2] / H
    dark = np.array([0.09, 0.20, 0.07])
    mid = np.array([0.18, 0.34, 0.11])
    sun = np.array([0.32, 0.46, 0.16])
    dn = np.clip(0.5 + 0.45 * d, 0, 1)
    col = _mix(dark, mid, dn)
    col = _mix(col, sun, np.clip(vn[:, 2], 0, 1) * zf * 0.6 * dn)
    col *= (0.65 + 0.35 * np.clip(zf * 2.0, 0, 1))[:, None]
    body = MeshBuf("foliage", "Foliage")
    body.add(p, f, col, vn)
    nleaf = 2750
    pos, nrm = sample_surface(rng, p, f, nleaf * 2, vn)
    keep = pos[:, 2] > 0.08
    pos, nrm = pos[keep][:nleaf], nrm[keep][:nleaf]
    n = len(pos)
    radial = pos - np.array([0, 0, 0.35])
    lp, lt, ln = leaf_cards(rng, pos, nrm, rng.uniform(0.04, 0.068, n), 0.5,
                            rng.uniform(0.2, 1.0, n), radial=radial, lift=rng.uniform(0.0, 0.03, n)[:, None])
    tone = np.clip(rng.uniform(0, 1, n) * 0.6 + np.clip(nrm[:, 2], 0, 1) * 0.4 * pos[:, 2] / H, 0, 1)
    lc = _mix(np.array([0.13, 0.27, 0.09]), np.array([0.38, 0.54, 0.19]), tone)
    yellow = rng.random(n) < 0.04
    lc[yellow] = (0.52, 0.55, 0.18)
    lc = np.repeat(lc, 4, axis=0)
    lc[2::4] *= 1.1
    leaves = MeshBuf("leaves", "Leaves", double_sided=True)
    leaves.add(lp, lt, lc, ln)
    sp, st = _stems(rng, 5, 0.12, 0.25, 0.30)
    bark = MeshBuf("stems", "Bark")
    bark.add(sp, st, _jitter(rng, (0.30, 0.22, 0.15), len(sp), 0.15))
    return [body, leaves, bark]


# --------------------------------------------------------------------------- #
# 3. shrub_flowering (hydrangea)
# --------------------------------------------------------------------------- #
def _shrub_flowering() -> list[MeshBuf]:
    rng = np.random.default_rng(3303)
    lobes = [((0.0, 0.0, 0.48), 0.50)]
    for i in range(7):
        a = TAU * i / 7 + rng.uniform(-0.2, 0.2)
        lobes.append(((0.32 * math.cos(a), 0.32 * math.sin(a), rng.uniform(0.40, 0.60)),
                      rng.uniform(0.30, 0.38)))
    H = 1.02
    p, f, vn, d = _bush_body(rng, 31, lobes, (0, 0, 0.45), 3, 0.58, H, 0.06, 5.0)
    zf = p[:, 2] / H
    dn = np.clip(0.5 + 0.45 * d, 0, 1)
    col = _mix(np.array([0.10, 0.22, 0.08]), np.array([0.22, 0.40, 0.14]), dn)
    col *= (0.65 + 0.35 * np.clip(zf * 2.0, 0, 1))[:, None]
    body = MeshBuf("foliage", "Foliage")
    body.add(p, f, col, vn)
    # big hydrangea leaves
    nleaf = 600
    pos, nrm = sample_surface(rng, p, f, nleaf * 2, vn)
    keep = pos[:, 2] > 0.08
    pos, nrm = pos[keep][:nleaf], nrm[keep][:nleaf]
    n = len(pos)
    lp, lt, ln = leaf_cards(rng, pos, nrm, rng.uniform(0.08, 0.13, n), 0.62,
                            rng.uniform(0.15, 0.7, n), radial=pos - np.array([0, 0, 0.4]), lift=0.006)
    lc = _mix(np.array([0.14, 0.30, 0.10]), np.array([0.34, 0.52, 0.18]), rng.uniform(0, 1, n))
    lc = np.repeat(lc, 4, axis=0)
    lc[2::4] *= 1.1
    leaves = MeshBuf("leaves", "Leaves", double_sided=True)
    leaves.add(lp, lt, lc, ln)
    # blossom clusters on the upper / outer surface, spaced apart
    cand, cn = sample_surface(rng, p, f, 900, vn)
    ok = (cand[:, 2] > 0.32 * H) & (cn[:, 2] > -0.15)
    cand, cn = cand[ok], cn[ok]
    chosen = []
    for i in range(len(cand)):
        if all(np.linalg.norm(cand[i] - cand[j]) > 0.15 for j in chosen):
            chosen.append(i)
        if len(chosen) >= 44:
            break
    pink = np.array([0.94, 0.56, 0.74])
    deep = np.array([0.84, 0.38, 0.60])
    white = np.array([0.96, 0.95, 0.91])
    blue = np.array([0.48, 0.62, 0.94])
    lav = np.array([0.70, 0.60, 0.90])
    bn = make_noise(33, 10, 3.0, 1.0)
    blossom = MeshBuf("blossoms", "Blossom")
    florets = MeshBuf("florets", "Blossom", double_sided=True)
    iv, it = icosphere(1)
    for ci, i in enumerate(chosen):
        c0, n0 = cand[i], cn[i]
        rc = rng.uniform(0.065, 0.095)
        cen = c0 + n0 * rc * 0.45
        roll = rng.random()
        if roll < 0.18:
            base = white
        else:
            t = 0.5 + 0.5 * math.tanh(3.0 * cen[0] / 0.6 + 1.2 * float(bn(cen[None])[0]))
            base = _mix(_mix(pink, lav, min(1.0, 2 * t)), blue, max(0.0, 2 * t - 1))
            if rng.random() < 0.25:
                base = _mix(base, deep, 0.6) if t < 0.5 else _mix(base, lav, 0.5)
        lump = 1.0 + 0.26 * rng.uniform(-1, 1, len(iv))
        cp = cen + iv * (rc * lump)[:, None]
        # slightly flattened toward the bush (dome)
        along = (cp - cen) @ n0
        cp -= np.outer(np.minimum(along, 0) * 0.35, n0)
        ccol = np.clip(base[None, :] * rng.uniform(0.82, 1.08, (len(iv), 1)), 0, 1)
        ccol = _mix(ccol, np.array([0.55, 0.62, 0.35]), np.clip(-along / rc, 0, 1) * 0.35)
        blossom.add(cp, it, ccol)
        # four-petal floret cards over the top of the cluster
        nf = 14
        dirs = _norm(n0[None, :] + rng.normal(0, 0.75, (nf, 3)))
        fpos = cen + dirs * rc * 1.0
        fp, ft, fnn = leaf_cards(rng, fpos, dirs, rng.uniform(0.03, 0.042, nf), 1.0,
                                 rng.uniform(0.0, 0.25, nf), lift=0.002, fold=-0.1)
        fc = np.clip(np.repeat(_jitter(rng, np.clip(base * 1.04, 0, 1), nf, 0.14), 4, axis=0), 0, 1)
        florets.add(fp, ft, fc, fnn)
    sp, st = _stems(rng, 6, 0.14, 0.28, 0.32)
    bark = MeshBuf("stems", "Bark")
    bark.add(sp, st, _jitter(rng, (0.33, 0.25, 0.17), len(sp), 0.15))
    return [body, leaves, blossom, florets, bark]


# --------------------------------------------------------------------------- #
# 4. topiary_cone (spiral topiary in a stone urn)
# --------------------------------------------------------------------------- #
def _topiary_cone() -> list[MeshBuf]:
    rng = np.random.default_rng(4404)
    prof = [(0.0, 0.0), (0.17, 0.0), (0.19, 0.0), (0.197, 0.012), (0.195, 0.03), (0.185, 0.042),
            (0.165, 0.052), (0.158, 0.066), (0.168, 0.085), (0.19, 0.115), (0.215, 0.16),
            (0.236, 0.22), (0.25, 0.28), (0.256, 0.33), (0.25, 0.348), (0.262, 0.356),
            (0.282, 0.368), (0.293, 0.385), (0.293, 0.405), (0.285, 0.424), (0.272, 0.433),
            (0.256, 0.432), (0.248, 0.42), (0.246, 0.395)]
    pp, pt = lathe(prof, 32)
    # tiny weathering bumps (keep the axis vertex fixed)
    wn = make_noise(41, 14, 25.0, 1.5)
    rr = np.hypot(pp[:, 0], pp[:, 1])
    radial = np.stack([pp[:, 0], pp[:, 1], np.zeros(len(pp))], 1) / np.maximum(rr, 1e-9)[:, None]
    pp = pp + radial * (0.0025 * wn(pp))[:, None] * (rr > 1e-6)[:, None]
    lich = make_noise(42, 12, 9.0, 1.2)(pp)
    stone_c = _mix(np.array([0.74, 0.71, 0.64]), np.array([0.52, 0.53, 0.45]), np.clip(lich * 0.45, 0, 1))
    groove = np.isin(np.arange(len(pp)) // 32, [5, 6, 7, 14, 15])
    stone_c[groove] *= 0.82
    stone = MeshBuf("pot", "Stone")
    stone.add(pp, pt, stone_c)
    # soil disc
    sa = TAU * np.arange(24) / 24
    sp = np.vstack([[0, 0, 0.405], np.stack([0.248 * np.cos(sa), 0.248 * np.sin(sa), np.full(24, 0.396)], 1)])
    stt = np.stack([np.zeros(24, int), np.arange(1, 25), np.roll(np.arange(1, 25), -1)], 1)
    soil = MeshBuf("soil", "Soil")
    soil.add(sp, stt, _jitter(rng, (0.20, 0.14, 0.09), 25, 0.2), np.tile([0, 0, 1.0], (25, 1)))
    # trunk
    tz = np.linspace(0.39, 1.70, 8)
    tpath = np.stack([0.006 * np.sin(tz * 7), 0.006 * np.cos(tz * 5), tz], 1)
    trp, trt, _ = tube(tpath, np.linspace(0.03, 0.012, 8), 8)
    bark = MeshBuf("trunk", "Bark")
    bark.add(trp, trt, _jitter(rng, (0.32, 0.23, 0.15), len(trp), 0.12))
    # spiral foliage tube
    NS, SIDES = 110, 12
    s = np.linspace(0, 1, NS)
    turns, z0, z1 = 3.0, 0.56, 1.64
    R = 0.24 + (0.05 - 0.24) * s
    r = 0.13 + (0.05 - 0.13) * s
    phi = TAU * turns * s
    path = np.stack([R * np.cos(phi), R * np.sin(phi), z0 + (z1 - z0) * s], 1)
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    de = np.minimum(arc, arc[-1] - arc)
    endf = 0.85 + 0.15 * np.clip(de / r, 0, 1)
    hp, ht, hr = tube(path, r * endf, SIDES)
    hn1 = make_noise(43, 18, 14.0, 1.2)
    hn2 = make_noise(44, 18, 40.0, 0.8)
    hd = 0.014 * hn1(hp) + 0.006 * hn2(hp)
    hp = hp + hr * hd[:, None] * np.repeat(endf, SIDES)[:, None]
    # top tuft
    iv, it = icosphere(2)
    tuft_c = np.array([0.0, 0.0, 1.725])
    tp = tuft_c + iv * 0.075 * (1 + 0.12 * make_noise(45, 12, 30.0, 1.0)(iv * 0.075 + tuft_c))[:, None]
    foliage = MeshBuf("foliage", "Foliage")
    hvn = _vertex_normals(hp, ht)
    hcol = _mix(np.array([0.10, 0.22, 0.08]), np.array([0.22, 0.38, 0.13]), np.clip(0.5 + hd / 0.03, 0, 1))
    upward = np.clip(hvn[:, 2], 0, 1)
    hcol = _mix(hcol, np.array([0.33, 0.47, 0.17]), upward * 0.35)
    foliage.add(hp, ht, hcol, hvn)
    foliage.add(tp, it, _jitter(rng, (0.20, 0.36, 0.13), len(tp), 0.12))
    allp, allt = [hp, tp], [ht, it + len(hp)]
    nb = len(hp) + len(tp)
    ev, et = icosphere(1)
    for k in (0, NS - 1):
        er = r[k] * endf[k] * 1.1
        ec = path[k]
        ep = ec + ev * er * (1 + 0.1 * make_noise(46 + k, 10, 20.0, 1.0)(ev * er + ec))[:, None]
        foliage.add(ep, et, _jitter(rng, (0.17, 0.32, 0.11), len(ep), 0.12))
        allp.append(ep)
        allt.append(et + nb)
        nb += len(ep)
    # leaf cards
    allp = np.vstack(allp)
    allt = np.vstack(allt)
    allvn = _vertex_normals(allp, allt)
    nleaf = 1500
    pos, nrm = sample_surface(rng, allp, allt, nleaf, allvn)
    lp, lt, ln = leaf_cards(rng, pos, nrm, rng.uniform(0.026, 0.04, nleaf), 0.58,
                            rng.uniform(0.15, 0.9, nleaf), lift=rng.uniform(0.0, 0.012, nleaf)[:, None])
    lc = _mix(np.array([0.14, 0.29, 0.10]), np.array([0.36, 0.52, 0.20]),
              np.clip(rng.uniform(0, 1, nleaf) * 0.7 + np.clip(nrm[:, 2], 0, 1) * 0.3, 0, 1))
    lc = np.repeat(lc, 4, axis=0)
    leaves = MeshBuf("leaves", "Leaves", double_sided=True)
    leaves.add(lp, lt, lc, ln)
    return [stone, soil, bark, foliage, leaves]


# --------------------------------------------------------------------------- #
# 5. flower_bed
# --------------------------------------------------------------------------- #
_SE_P = 5.0


def _se_point(theta, hx, hy, p=_SE_P):
    c, s = np.cos(theta), np.sin(theta)
    return (hx * np.sign(c) * np.abs(c) ** (2 / p), hy * np.sign(s) * np.abs(s) ** (2 / p))


def _flower_bed() -> list[MeshBuf]:
    rng = np.random.default_rng(5505)
    HX, HY = 0.93, 0.43
    mn = make_noise(51, 16, 14.0, 1.4)
    chunk = make_noise(52, 16, 45.0, 1.0)

    def mulch_z(x, y):
        s = (np.abs(x / HX) ** _SE_P + np.abs(y / HY) ** _SE_P) ** (1 / _SE_P)
        q = np.stack([x, y, np.zeros_like(x)], -1)
        return 0.02 + 0.045 * np.clip(1 - s ** 3, 0, 1) + 0.006 * mn(q)

    # mulch: polar rings following the rounded-rectangle outline
    K, MM = 14, 64
    th = TAU * np.arange(MM) / MM
    bx, by = _se_point(th, HX, HY)
    rings = [np.array([[0.0, 0.0]])]
    for k in range(1, K + 1):
        sk = k / K
        rings.append(np.stack([bx * sk, by * sk], 1))
    xy = np.vstack(rings)
    mz = mulch_z(xy[:, 0], xy[:, 1])
    mp = np.column_stack([xy, mz])
    fan = np.stack([np.zeros(MM, int), 1 + np.arange(MM), 1 + (np.arange(MM) + 1) % MM], 1)
    rest = grid_tris(K, MM, wrap=True, flip=True) + 1
    mt = np.vstack([fan, rest])
    if np.mean(_face_normals(mp, mt)[:, 2]) < 0:
        mt = mt[:, ::-1]
    cv = chunk(mp)
    mcol = _mix(np.array([0.16, 0.10, 0.06]), np.array([0.34, 0.20, 0.11]), np.clip(0.5 + 0.5 * cv, 0, 1) ** 2)
    mulch = MeshBuf("mulch", "Mulch")
    mulch.add(mp, mt, mcol)
    # edging stones along the outline
    dense = np.linspace(0, TAU, 2000, endpoint=False)
    dx, dy = _se_point(dense, HX + 0.005, HY + 0.005)
    d2 = np.stack([dx, dy], 1)
    seglen = np.linalg.norm(np.roll(d2, -1, axis=0) - d2, axis=1)
    cum = np.concatenate([[0], np.cumsum(seglen)])
    nst = int(round(cum[-1] / 0.158))
    targets = np.arange(nst) * cum[-1] / nst
    iv, it = icosphere(1)
    stones = MeshBuf("edging_stones", "Stone")
    palette = np.array([(0.56, 0.54, 0.51), (0.63, 0.59, 0.53), (0.48, 0.47, 0.46),
                        (0.67, 0.64, 0.58), (0.58, 0.52, 0.45)])
    for i, tgt in enumerate(targets):
        j = int(np.searchsorted(cum, tgt)) % 2000
        c = d2[j]
        tvec = d2[(j + 3) % 2000] - d2[(j - 3) % 2000]
        tvec = tvec / np.linalg.norm(tvec)
        nvec = np.array([-tvec[1], tvec[0]])
        sx, sy, sz = rng.uniform(0.078, 0.092), rng.uniform(0.048, 0.06), rng.uniform(0.045, 0.06)
        lv = iv * np.array([sx, sy, sz])
        lv *= (1 + 0.18 * make_noise(600 + i, 10, 8.0, 1.0)(iv))[:, None]
        world = np.column_stack([c[0] + lv[:, 0] * tvec[0] + lv[:, 1] * nvec[0],
                                 c[1] + lv[:, 0] * tvec[1] + lv[:, 1] * nvec[1],
                                 np.maximum(lv[:, 2] + 0.018, 0.0)])
        base = palette[rng.integers(len(palette))]
        scol = np.clip(base[None, :] * rng.uniform(0.85, 1.1, (len(iv), 1)), 0, 1)
        scol[world[:, 2] < 0.012] *= 0.7
        stones.add(world, it, scol)
    # flowers: jittered grid of 60
    cols_x, rows_y = 12, 5
    gx = np.linspace(-0.76, 0.76, cols_x)
    gy = np.linspace(-0.27, 0.27, rows_y)
    fxy = np.array([(x + rng.uniform(-0.045, 0.045), y + rng.uniform(-0.035, 0.035)) for x in gx for y in gy])
    palette_f = {
        "red": (0.86, 0.12, 0.12), "yellow": (0.98, 0.82, 0.16), "purple": (0.52, 0.26, 0.76),
        "white": (0.96, 0.95, 0.92), "orange": (0.98, 0.52, 0.12), "pink": (0.95, 0.50, 0.70),
        "blue": (0.36, 0.46, 0.92),
    }
    names = list(palette_f)
    drift = make_noise(53, 8, 4.0, 1.0)
    stems = MeshBuf("stems", "Leaves", double_sided=True)
    petals = MeshBuf("petals", "Petals", double_sided=True)
    centres = MeshBuf("flower_centres", "Petals")
    for i, (x, y) in enumerate(fxy):
        zg = float(mulch_z(np.array([x]), np.array([y]))[0])
        h = rng.uniform(0.08, 0.19)
        top = np.array([x + rng.uniform(-0.025, 0.025), y + rng.uniform(-0.025, 0.025), zg + h])
        basep = np.array([x, y, zg - 0.01])
        mid = (basep + top) / 2 + np.array([rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01), 0])
        sp, st, _ = tube(np.array([basep, mid, top]), np.array([0.0045, 0.004, 0.0035]), 3)
        stems.add(sp, st, _jitter(rng, (0.24, 0.44, 0.15), len(sp), 0.1))
        # two leaves on the stem
        lpos = np.array([basep + np.array([0, 0, 0.012])] * 4 + [basep + (top - basep) * 0.45])
        lp, lt, ln = leaf_cards(rng, lpos, np.tile([0, 0, 1.0], (5, 1)),
                                np.r_[rng.uniform(0.06, 0.09, 4), rng.uniform(0.04, 0.06, 1)], 0.4,
                                np.r_[rng.uniform(0.15, 0.5, 4), rng.uniform(0.4, 0.8, 1)], lift=0.0, fold=0.2)
        stems.add(lp, lt, np.repeat(_jitter(rng, (0.22, 0.42, 0.14), 5, 0.15), 4, axis=0), ln)
        # bloom
        key = names[int((drift(np.array([[x, y, 0.0]]))[0] * 0.5 + 0.5 + rng.uniform(-0.25, 0.25)) * len(names)) % len(names)]
        pc = np.array(palette_f[key])
        P = int(rng.choice([5, 6, 8]))
        R = rng.uniform(0.042, 0.062)
        up = _norm(np.array([rng.uniform(-0.35, 0.35), rng.uniform(-0.35, 0.35), 1.0]))
        t1 = _norm(np.cross(up, [1.0, 0.0, 0.0]))
        t2 = np.cross(up, t1)
        ang = np.arange(2 * P) * math.pi / P + rng.uniform(0, TAU)
        rad = np.where(np.arange(2 * P) % 2 == 0, R, 0.32 * R)
        cup = np.where(np.arange(2 * P) % 2 == 0, 0.3 * R, 0.08 * R)
        ring = top + (np.cos(ang) * rad)[:, None] * t1 + (np.sin(ang) * rad)[:, None] * t2 + cup[:, None] * up
        bp = np.vstack([top, ring])
        bt = np.stack([np.zeros(2 * P, int), 1 + np.arange(2 * P), 1 + (np.arange(2 * P) + 1) % (2 * P)], 1)
        if np.dot(_face_normals(bp, bt).mean(axis=0), up) < 0:
            bt = bt[:, ::-1]
        bcol = np.vstack([pc * 0.7, np.repeat(pc[None, :], 2 * P, axis=0)])
        bcol[1::2] = np.clip(pc * 1.08, 0, 1)
        bn_ = np.repeat(up[None, :], len(bp), axis=0)
        petals.add(bp, bt, bcol, bn_)
        # raised centre disc
        ca = np.arange(5) * TAU / 5
        cr = 0.28 * R
        cring = top + (np.cos(ca) * cr)[:, None] * t1 + (np.sin(ca) * cr)[:, None] * t2 + up * 0.1 * R
        cpk = np.vstack([top + up * 0.32 * R, cring])
        ctt = np.stack([np.zeros(5, int), 1 + np.arange(5), 1 + (np.arange(5) + 1) % 5], 1)
        if np.dot(_face_normals(cpk, ctt).mean(axis=0), up) < 0:
            ctt = ctt[:, ::-1]
        ccol = (0.35, 0.22, 0.08) if key in ("yellow", "orange") else (0.95, 0.78, 0.15)
        centres.add(cpk, ctt, ccol)
    return [mulch, stones, stems, petals, centres]


# --------------------------------------------------------------------------- #
# 6. planter_box
# --------------------------------------------------------------------------- #
def _planter_box() -> list[MeshBuf]:
    rng = np.random.default_rng(6606)
    HXW, HYW = 2.48, 0.38  # outer brick faces
    COURSE, BRICK_L, JOINT = 0.075, 0.225, 0.010
    NC = 7
    BEV, DEPTH = 0.007, 0.010
    zhat = np.array([0.0, 0.0, 1.0])
    faces = [(np.array([0, 1.0, 0]), HYW, HXW, 0.0), (np.array([0, -1.0, 0]), HYW, HXW, 0.11),
             (np.array([1.0, 0, 0]), HXW, HYW, 0.05), (np.array([-1.0, 0, 0]), HXW, HYW, 0.16)]
    brick_pal = np.array([(0.56, 0.25, 0.18), (0.63, 0.31, 0.21), (0.49, 0.22, 0.16),
                          (0.67, 0.39, 0.27), (0.58, 0.29, 0.19), (0.42, 0.20, 0.15)])
    bricks = MeshBuf("bricks", "Brick")
    mortar = MeshBuf("mortar", "Mortar")
    bp_all, bt_all, bc_all, bn_all = [], [], [], []
    off = 0
    for n, dist, half, phase in faces:
        u = np.cross(zhat, n)
        c0 = n * dist

        def P(a, z, o):
            return c0 + u * a + zhat * z + n * o

        q = np.array([P(-half, 0, -0.002), P(half, 0, -0.002), P(half, NC * COURSE + 0.01, -0.002),
                      P(-half, NC * COURSE + 0.01, -0.002)])
        mortar.add(q, np.array([[0, 1, 2], [0, 2, 3]]),
                   _jitter(rng, (0.62, 0.60, 0.56), 4, 0.05), np.tile(n, (4, 1)))
        for cc in range(NC):
            z0 = cc * COURSE
            shift = ((cc % 2) * 0.5 + phase) * BRICK_L
            a = -half - shift
            while a < half:
                a0, a1 = max(a, -half), min(a + BRICK_L, half)
                a += BRICK_L
                if a1 - a0 < 0.045:
                    continue
                ba0, ba1 = a0 + JOINT / 2, a1 - JOINT / 2
                bz0, bz1 = z0 + JOINT / 2, z0 + COURSE - JOINT / 2
                B = [P(ba0, bz0, 0), P(ba1, bz0, 0), P(ba1, bz1, 0), P(ba0, bz1, 0)]
                F = [P(ba0 + BEV, bz0 + BEV, DEPTH), P(ba1 - BEV, bz0 + BEV, DEPTH),
                     P(ba1 - BEV, bz1 - BEV, DEPTH), P(ba0 + BEV, bz1 - BEV, DEPTH)]
                quads = [F, [B[0], B[1], F[1], F[0]], [B[1], B[2], F[2], F[1]],
                         [B[2], B[3], F[3], F[2]], [B[3], B[0], F[0], F[3]]]
                base = brick_pal[rng.integers(len(brick_pal))] * rng.uniform(0.9, 1.08)
                if cc == 0:
                    base = base * 0.8
                for qd in quads:
                    qd = np.array(qd)
                    fnq = _norm(np.cross(qd[1] - qd[0], qd[2] - qd[0]))
                    bp_all.append(qd)
                    bt_all.append(np.array([[0, 1, 2], [0, 2, 3]]) + off)
                    bc_all.append(np.clip(base[None, :] * rng.uniform(0.94, 1.04, (4, 1)), 0, 1))
                    bn_all.append(np.tile(fnq, (4, 1)))
                    off += 4
    bricks.add(np.vstack(bp_all), np.vstack(bt_all), np.vstack(bc_all), np.vstack(bn_all))
    # stone coping: bullnose profile, slabs with thin joints
    ztop, zbot = 0.60, NC * COURSE
    prof = np.array([(0.255, zbot), (0.255, 0.588), (0.259, 0.596), (0.268, 0.600), (0.386, 0.600),
                     (0.395, 0.597), (0.400, 0.589), (0.401, 0.545), (0.398, 0.533), (0.389, zbot)])
    prof[:, 1] = np.where(prof[:, 1] > 0.59, prof[:, 1] - 0.6 + ztop, prof[:, 1])
    coping = MeshBuf("coping", "Stone")
    lime = np.array([0.76, 0.72, 0.65])
    speck = make_noise(61, 14, 30.0, 1.2)
    nprof = len(prof)

    def slab(a0, a1, frame):
        # frame(a, w, z) -> world; w is the profile's horizontal coordinate
        NA = 5
        aa = np.linspace(a0, a1, NA)
        pts = np.array([frame(a, w, z) for (w, z) in prof for a in aa])
        tris = grid_tris(nprof, NA, wrap=False)
        # close the profile loop (bottom face)
        last = (nprof - 1) * NA
        close = np.array([[last + i, last + i + 1, i + 1] for i in range(NA - 1)] +
                         [[last + i, i + 1, i] for i in range(NA - 1)])
        tris = np.vstack([tris, close])
        cen_w = prof[:, 0].mean()
        cen_z = prof[:, 1].mean()
        fc = pts[tris].mean(axis=1)
        fnn = _face_normals(pts, tris)
        ref = np.array([frame(0.0, cen_w, cen_z)])
        axis_dir = _norm(frame(1.0, cen_w, cen_z) - ref[0])
        rel = fc - ref
        rel -= np.outer(rel @ axis_dir, axis_dir)
        flipm = np.sum(fnn * rel, axis=1) < 0
        tris[flipm] = tris[flipm][:, ::-1]
        # end caps
        caps = []
        for end, sgn in ((0, -1), (NA - 1, 1)):
            ring = pts[np.arange(nprof) * NA + end]
            cc = ring.mean(axis=0)
            cp = np.vstack([cc, ring])
            idx = np.arange(1, nprof + 1)
            ct = np.stack([np.zeros(nprof, int), idx, np.roll(idx, -1)], 1)
            if np.dot(_face_normals(cp, ct).mean(axis=0), axis_dir * sgn) < 0:
                ct = ct[:, ::-1]
            caps.append((cp, ct))
        col = np.clip(lime * rng.uniform(0.9, 1.05) * (1 + 0.06 * speck(pts))[:, None], 0, 1)
        coping.add(pts, tris, col)
        for cp, ct in caps:
            coping.add(cp, ct, np.clip(lime * 0.92 * (1 + 0.05 * speck(cp))[:, None], 0, 1))

    gap = 0.003
    for side in (1.0, -1.0):
        edges = np.linspace(-2.5, 2.5, 7)
        for k in range(6):
            slab(edges[k] + gap, edges[k + 1] - gap,
                 lambda a, w, z, s=side: np.array([a, s * w, z]))
    inner = 0.255 - gap
    for side in (1.0, -1.0):
        slab(-inner, inner, lambda a, w, z, s=side: np.array([s * (w + 2.10), a, z]))
    # soil top
    NXs, NYs = 61, 7
    xs = np.linspace(-2.38, 2.38, NXs)
    ys = np.linspace(-0.275, 0.275, NYs)
    X, Y = np.meshgrid(xs, ys)
    sn = make_noise(62, 16, 18.0, 1.3)
    q = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1)
    Z = 0.552 + 0.012 * (1 - (Y.ravel() / 0.275) ** 2) + 0.006 * sn(q)
    spt = np.column_stack([X.ravel(), Y.ravel(), Z])
    stri = grid_tris(NYs, NXs, wrap=False)
    if np.mean(_face_normals(spt, stri)[:, 2]) < 0:
        stri = stri[:, ::-1]
    scol = _mix(np.array([0.15, 0.10, 0.07]), np.array([0.28, 0.19, 0.12]),
                np.clip(0.5 + 0.5 * make_noise(63, 14, 40.0, 1.0)(spt), 0, 1))
    soil = MeshBuf("soil", "Soil")
    soil.add(spt, stri, scol)
    return [bricks, mortar, coping, soil]


# --------------------------------------------------------------------------- #
BUILDERS = [
    ("hedge_segment", _hedge_segment),
    ("shrub_round", _shrub_round),
    ("shrub_flowering", _shrub_flowering),
    ("topiary_cone", _topiary_cone),
    ("flower_bed", _flower_bed),
    ("planter_box", _planter_box),
]


def build(out_dir: pathlib.Path) -> dict:
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"files": [], "bbox": {}, "triangles": {}, "root_prims": {},
                      "origin": "centre of footprint on the ground (z=0); +x along the long side"}
    for stem, fn in BUILDERS:
        fname = f"{stem}.usda"
        info = _write_usda(out_dir / fname, stem, fn())
        manifest["files"].append(fname)
        manifest["bbox"][fname] = info["bbox"]
        manifest["triangles"][fname] = info["triangles"]
        manifest["root_prims"][fname] = f"/{stem}"
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=pathlib.Path,
                    default=pathlib.Path(__file__).resolve().parents[2] / "build" / "estate-assets")
    args = ap.parse_args()
    print(json.dumps(build(args.out), indent=2))
