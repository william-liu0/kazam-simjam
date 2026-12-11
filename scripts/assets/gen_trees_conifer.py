"""Generate tree_pine.usda and tree_spruce.usda: two conifers for the Kazam estate.

tree_pine   13 m mature pine. Bare, plated, reddish-brown trunk for the lower
            5 m (orange-brown higher up), a few broken snags, then an irregular
            layered crown: upward-curving limbs that end in clumpy needle pads.
            Each pad is a dark noise-displaced core blob wrapped in serrated,
            upturned needle sprays (lighter tips).
tree_spruce 12 m spruce. Conical crown of ~18 whorls of drooping boughs down to
            about 1.5 m above the ground; every bough is a serrated, V-folded
            needle spray with hanging side sprays, over a dark jagged core cone,
            dark blue-green with glaucous lighter tips.

No foliage is a smooth cone or a box: everything is tapered serrated strips,
tapered tubes with bark ridges and displaced blobs. Colour variation comes from
several foliage meshes (dark / mid / light / tip), each bound to its own
UsdPreviewSurface, so it shades the same in Storm and RTX.

Origin: base of the trunk on the ground (z = 0); the trunk sinks 0.15 m below
z = 0 so it never floats on uneven terrain. Units metres, Z up. No physics (the
composer may add a collider). Deterministic (fixed seeds).

Run on its own:
    uv run --with numpy python scripts/assets/gen_trees_conifer.py [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib

import numpy as np

NAME = "trees_conifer"
PINE_HEIGHT = 13.0
SPRUCE_HEIGHT = 12.0
ZUP = np.array([0.0, 0.0, 1.0])


# --------------------------------------------------------------------------
# small USDA helpers (private: usdlib was not available when this was written)
# --------------------------------------------------------------------------
def srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def normalize(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


class Buf:
    """Triangle mesh accumulator (points, vertex normals, triangle indices)."""

    def __init__(self):
        self.P, self.N, self.F, self.n = [], [], [], 0

    def add(self, P, N, F, orient=True):
        P = np.asarray(P, float).reshape(-1, 3)
        N = np.asarray(N, float).reshape(-1, 3)
        F = np.asarray(F, np.int64).reshape(-1, 3)
        if len(F) == 0:
            return
        if orient:  # wind every triangle so its face normal agrees with the vertex normals
            a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
            fn = np.cross(b - a, c - a)
            vn = N[F[:, 0]] + N[F[:, 1]] + N[F[:, 2]]
            flip = (fn * vn).sum(1) < 0
            F = F.copy()
            F[flip] = F[flip][:, [0, 2, 1]]
        self.P.append(P)
        self.N.append(N)
        self.F.append(F + self.n)
        self.n += len(P)

    def arrays(self):
        return (np.concatenate(self.P), normalize(np.concatenate(self.N)),
                np.concatenate(self.F))

    def tris(self):
        return int(sum(len(f) for f in self.F))


def _v3(a, d=3):
    fmt = "(%.{0}f,%.{0}f,%.{0}f)".format(d)
    return ",".join(fmt % tuple(r) for r in a.tolist())


def write_usda(path: pathlib.Path, root: str, meshes, materials, scale=1.0):
    """meshes: list of (prim name, Buf, material name); materials: name -> (srgb, roughness)."""
    lines = [
        "#usda 1.0",
        "(",
        f'    defaultPrim = "{root}"',
        "    metersPerUnit = 1",
        '    upAxis = "Z"',
        ")",
        "",
        f'def Xform "{root}"',
        "{",
        '    def Scope "Looks"',
        "    {",
    ]
    for mname, (srgb, rough) in materials.items():
        lin = srgb_to_linear(srgb)
        lines += [
            f'        def Material "{mname}"',
            "        {",
            f"            token outputs:surface.connect = </{root}/Looks/{mname}/Shader.outputs:surface>",
            '            def Shader "Shader"',
            "            {",
            '                uniform token info:id = "UsdPreviewSurface"',
            "                color3f inputs:diffuseColor = (%.4f, %.4f, %.4f)" % tuple(lin),
            "                float inputs:metallic = 0",
            "                float inputs:roughness = %.2f" % rough,
            "                token outputs:surface",
            "            }",
            "        }",
        ]
    lines += ["    }", ""]
    bbox_min = np.full(3, np.inf)
    bbox_max = np.full(3, -np.inf)
    ntri = 0
    for prim, buf, mname in meshes:
        P, N, F = buf.arrays()
        P = P * scale
        if not (np.isfinite(P).all() and np.isfinite(N).all()):
            raise ValueError(f"non-finite geometry in {prim}")
        lo, hi = P.min(0), P.max(0)
        bbox_min, bbox_max = np.minimum(bbox_min, lo), np.maximum(bbox_max, hi)
        ntri += len(F)
        lin = srgb_to_linear(materials[mname][0])
        lines += [
            f'    def Mesh "{prim}" (',
            '        prepend apiSchemas = ["MaterialBindingAPI"]',
            "    )",
            "    {",
            "        uniform bool doubleSided = 1",
            "        float3[] extent = [%s]" % _v3(np.stack([lo, hi]), 3),
            "        int[] faceVertexCounts = [%s]" % ",".join(["3"] * len(F)),
            "        int[] faceVertexIndices = [%s]" % ",".join(map(str, F.ravel().tolist())),
            f"        rel material:binding = </{root}/Looks/{mname}>",
            "        normal3f[] normals = [%s] (" % _v3(N, 3),
            '            interpolation = "vertex"',
            "        )",
            "        point3f[] points = [%s]" % _v3(P, 3),
            "        color3f[] primvars:displayColor = [(%.4f,%.4f,%.4f)] (" % tuple(lin),
            '            interpolation = "constant"',
            "        )",
            '        uniform token subdivisionScheme = "none"',
            "    }",
            "",
        ]
    lines += ["}", ""]
    path.write_text("\n".join(lines))
    return [bbox_min.round(3).tolist(), bbox_max.round(3).tolist()], ntri


# --------------------------------------------------------------------------
# geometry primitives
# --------------------------------------------------------------------------
def frames(mid, roll=0.0):
    """Tangent, side (left) and up vectors along a polyline."""
    T = normalize(np.gradient(mid, axis=0))
    S = np.cross(ZUP, T)
    bad = np.linalg.norm(S, axis=1) < 1e-6
    if bad.any():
        S[bad] = np.cross(np.array([1.0, 0.0, 0.0]), T[bad])
    S = normalize(S)
    U = np.cross(T, S)
    if roll:
        c, s = math.cos(roll), math.sin(roll)
        S, U = S * c + U * s, U * c - S * s
    return T, S, U


def _emit_strip(buf, st, Ust, tip, tipU, normal_fn):
    """st: (m, 3, 3) stations of [left, mid, right]; optional tip vertex closes the strip."""
    m = len(st)
    P = st.reshape(-1, 3)
    Uv = np.repeat(Ust, 3, axis=0)
    F = []
    for i in range(m - 1):
        L0, M0, R0, L1, M1, R1 = 3 * i, 3 * i + 1, 3 * i + 2, 3 * i + 3, 3 * i + 4, 3 * i + 5
        F += [(M0, L0, L1), (M0, L1, M1), (M0, M1, R1), (M0, R1, R0)]
    if tip is not None:
        t = 3 * m
        L, M, R = 3 * (m - 1), 3 * (m - 1) + 1, 3 * (m - 1) + 2
        F += [(L, M, t), (M, R, t)]
        P = np.vstack([P, tip[None]])
        Uv = np.vstack([Uv, tipU[None]])
    N = normalize(0.45 * Uv + normal_fn(P))
    buf.add(P, N, F)


def spray(mid, T, S, U, w, fold, serr, skew, normal_fn, buf_in, buf_tip, split=0.55):
    """A needle spray: a V-folded strip with saw-tooth edges whose teeth lean towards the tip.

    The inner part goes to buf_in, the outer part (fresh growth) to buf_tip.
    """
    n = len(mid) - 1
    k = np.where(np.arange(n + 1) % 2 == 1, 1.0, serr)
    k[0] = 0.7
    ww = (w * k)[:, None]
    L = mid + S * ww - U * (fold * ww) + T * (skew * ww)
    R = mid - S * ww - U * (fold * ww) + T * (skew * ww)
    st = np.stack([L, mid, R], 1)
    ks = max(1, min(n - 1, int(round(n * split))))
    _emit_strip(buf_in, st[: ks + 1], U[: ks + 1], None, None, normal_fn)
    _emit_strip(buf_tip, st[ks:n], U[ks:n], mid[n], U[n], normal_fn)


def tube(buf, axis, radii, sides, noise=None, cap_top=True, cap_bottom=False):
    """Tapered tube along a polyline (parallel-transport frames), optional bark noise(z, theta)."""
    axis = np.asarray(axis, float)
    m = len(axis)
    T = normalize(np.gradient(axis, axis=0))
    ref = np.array([1.0, 0.0, 0.0]) if abs(T[0, 2]) > 0.9 else ZUP
    Nf = np.zeros_like(axis)
    Nf[0] = normalize(np.cross(T[0], ref))
    for j in range(1, m):
        v = Nf[j - 1] - T[j] * (T[j] @ Nf[j - 1])
        Nf[j] = normalize(v)
    B = np.cross(T, Nf)
    th = 2 * np.pi * np.arange(sides) / sides
    dirs = np.cos(th)[None, :, None] * Nf[:, None, :] + np.sin(th)[None, :, None] * B[:, None, :]
    r = np.repeat(np.asarray(radii, float)[:, None], sides, 1)
    if noise is not None:
        r = r * (1.0 + noise(axis[:, 2][:, None], th[None, :]))
    P = axis[:, None, :] + dirs * r[..., None]
    N = dirs.copy()
    P = P.reshape(-1, 3)
    N = N.reshape(-1, 3)
    F = []
    for j in range(m - 1):
        for s in range(sides):
            a = j * sides + s
            b = j * sides + (s + 1) % sides
            c, d = a + sides, b + sides
            F += [(a, b, d), (a, d, c)]
    extra_P, extra_N = [], []
    if cap_top:
        t = len(P)
        extra_P.append(axis[-1] + T[-1] * radii[-1] * 0.9)
        extra_N.append(T[-1])
        base = (m - 1) * sides
        F += [(base + s, base + (s + 1) % sides, t) for s in range(sides)]
    if cap_bottom:
        t = len(P) + len(extra_P)
        extra_P.append(axis[0] - T[0] * radii[0] * 0.9)
        extra_N.append(-T[0])
        F += [((s + 1) % sides, s, t) for s in range(sides)]
    if extra_P:
        P = np.vstack([P, extra_P])
        N = np.vstack([N, extra_N])
    buf.add(P, N, F)


def _icosphere(sub=1):
    t = (1 + 5 ** 0.5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
         (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
         (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
         (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(sub):
        cache, F2 = {}, []

        def mid(i, j):
            key = (min(i, j), max(i, j))
            if key not in cache:
                cache[key] = len(V)
                V.append(normalize(V[i] + V[j]))
            return cache[key]

        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            F2 += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = F2
    return np.array(V), np.array(F)


ICO_V, ICO_F = _icosphere(1)


def blob(buf, center, radii, rng, amp=0.22):
    """Noise-displaced ellipsoid (dark foliage core)."""
    V = ICO_V
    a1, a2 = normalize(rng.normal(size=3)), normalize(rng.normal(size=3))
    p1, p2 = rng.uniform(0, 6.3, 2)
    disp = 1 + amp * np.sin(3.1 * V @ a1 + p1) + 0.6 * amp * np.sin(5.3 * V @ a2 + p2)
    radii = np.asarray(radii, float)
    P = center + V * disp[:, None] * radii
    N = normalize(V / radii + np.array([0, 0, 0.3]) / radii.mean())
    buf.add(P, N, ICO_F)


# --------------------------------------------------------------------------
# pine
# --------------------------------------------------------------------------
def build_pine():
    rng = np.random.default_rng(1311)
    mats = {
        "BarkLower": ((0.40, 0.24, 0.16), 0.93),
        "BarkUpper": ((0.64, 0.38, 0.23), 0.88),
        "NeedleCore": ((0.11, 0.21, 0.09), 0.95),
        "NeedleDark": ((0.15, 0.27, 0.12), 0.80),
        "NeedleMid": ((0.22, 0.36, 0.15), 0.78),
        "NeedleLight": ((0.30, 0.44, 0.18), 0.75),
        "NeedleTip": ((0.44, 0.56, 0.25), 0.72),
    }
    bufs = {k: Buf() for k in mats}

    # trunk: slight lean and S-curve, root flare, plated bark ridges
    z = np.linspace(-0.15, 12.35, 32)
    zc = np.maximum(z, 0)
    ax = 0.24 * np.sin(zc / 12.3 * np.pi * 0.85) + 0.05 * np.sin(zc * 0.9)
    ay = 0.11 * np.sin(zc * 0.38 + 0.7) - 0.11 * math.sin(0.7)
    axis = np.stack([ax, ay, z], 1)
    radii = np.maximum(0.26 * (1 - zc / 13.6) ** 0.8 + 0.14 * np.exp(-zc / 0.35), 0.035)

    def bark(Z, TH):
        a = np.clip(1.0 - Z / 14.0, 0.25, 1.0)
        return a * (0.07 * np.sin(6 * TH + 0.9 * Z) + 0.045 * np.sin(11 * TH - 1.7 * Z + 1.0)
                    + 0.03 * np.sin(17 * TH + 2.3 * Z + 2.0)) + 0.06 * np.exp(-np.maximum(Z, 0) / 0.3) * np.sin(5 * TH)

    ksplit = int(np.searchsorted(z, 5.6))
    tube(bufs["BarkLower"], axis[: ksplit + 1], radii[: ksplit + 1], 18, bark, cap_top=False)
    tube(bufs["BarkUpper"], axis[ksplit:], radii[ksplit:], 14, bark, cap_top=True)

    def trunk_at(h):
        return np.array([np.interp(h, z, ax), np.interp(h, z, ay), h]), float(np.interp(h, z, radii))

    # broken snags on the bare lower trunk
    for h, az, ln in ((2.2, 0.6, 0.30), (3.4, 2.9, 0.22), (4.5, 4.6, 0.38), (4.9, 1.7, 0.18)):
        c, r = trunk_at(h)
        d = np.array([math.cos(az), math.sin(az), -0.15])
        pts = c + np.outer(np.linspace(0.0, r + ln, 3), normalize(d))
        tube(bufs["BarkLower"], pts, [0.05, 0.04, 0.022], 6, None, cap_top=True)

    def pad(C, R, up_n=4):
        """Clumpy needle pad: dark core blob + radiating upturned serrated sprays."""
        tier_in = bufs["NeedleDark"] if rng.random() < 0.55 else bufs["NeedleMid"]
        tier_tip = bufs["NeedleTip"] if rng.random() < 0.6 else bufs["NeedleLight"]
        scl = np.array([R, R, 0.55 * R])

        def nfn(P):
            return normalize((P - C) / scl + np.array([0, 0, 0.5]))

        blob(bufs["NeedleCore"], C + np.array([0, 0, 0.02 * R]), [0.4 * R, 0.38 * R, 0.24 * R], rng, amp=0.32)
        m = int(rng.integers(7, 9))
        az0 = rng.uniform(0, 2 * np.pi)
        for i in range(m):
            az = az0 + 2 * np.pi * i / m + rng.uniform(-0.25, 0.25)
            pitch = rng.uniform(-0.3, 0.75)
            hd = np.array([math.cos(az) * math.cos(pitch), math.sin(az) * math.cos(pitch), math.sin(pitch)])
            lb = R * rng.uniform(0.8, 1.15)
            n = 6
            t = np.linspace(0, 1, n + 1)
            p0 = C + hd * 0.1 * R + np.array([0, 0, rng.uniform(-0.1, 0.1) * R])
            mid = p0 + np.outer(t * lb, hd) + np.outer(lb * 0.32 * t ** 2, ZUP)
            T, S, U = frames(mid, roll=rng.normal(0, 0.2))
            W = 0.32 * lb
            w = W * (1 - t) ** 0.5 * (0.5 + 0.5 * np.minimum(1, 3 * t))
            spray(mid, T, S, U, w, -0.12, 0.25, 1.0, nfn, tier_in, tier_tip)
        for i in range(up_n):  # upward tufts on top of the pad
            az = rng.uniform(0, 2 * np.pi)
            pitch = rng.uniform(0.75, 1.15)
            d = np.array([math.cos(az) * math.cos(pitch), math.sin(az) * math.cos(pitch), math.sin(pitch)])
            lb = R * rng.uniform(0.5, 0.7)
            n = 5
            t = np.linspace(0, 1, n + 1)
            p0 = C + rng.uniform(-0.25, 0.25, 3) * np.array([R, R, 0.1 * R])
            mid = p0 + np.outer(t * lb, d)
            T, S, U = frames(mid, roll=rng.uniform(0, np.pi))
            w = 0.26 * lb * (1 - t) ** 0.5 * (0.5 + 0.5 * np.minimum(1, 3 * t))
            spray(mid, T, S, U, w, -0.1, 0.2, 1.0, nfn, tier_in, tier_tip)

    # limbs in irregular whorls, each ending in pads
    whorls = [5.5, 6.2, 6.9, 7.55, 8.25, 8.9, 9.55, 10.2, 10.8, 11.35, 11.85]
    counts = [2, 3, 2, 3, 3, 2, 3, 2, 3, 2, 2]
    golden = np.pi * (3 - 5 ** 0.5)
    for wi, (h0, cnt) in enumerate(zip(whorls, counts)):
        az0 = wi * golden * 1.7 + rng.uniform(0, 0.6)
        for b in range(cnt):
            if rng.random() < 0.12:
                continue  # missing limb: irregular crown
            h = h0 + rng.uniform(-0.15, 0.15)
            rel = (h - 5.5) / (12.0 - 5.5)
            L = (0.7 + 2.5 * (1 - rel) ** 0.8) * rng.uniform(0.8, 1.15)
            az = az0 + 2 * np.pi * b / cnt + rng.uniform(-0.35, 0.35)
            pitch = math.radians(4 + 32 * rel + rng.uniform(-5, 5))
            c, r = trunk_at(h)
            hd = np.array([math.cos(az), math.sin(az), 0.0])
            side = np.cross(ZUP, hd)
            bend = rng.normal(0, 0.12)
            t = np.linspace(0, 1, 6)
            limb = (c + np.outer(t * L * math.cos(pitch), hd) + np.outer(bend * L * t ** 2, side)
                    + np.outer(L * (math.sin(pitch) * t + 0.22 * t ** 2), ZUP))
            r0 = 0.03 + 0.03 * L / 3.0
            tube(bufs["BarkUpper"], limb, np.linspace(r0, 0.018, 6), 7, None, cap_top=True)
            R = 0.48 + 0.26 * L
            pad(limb[-1] + np.array([0, 0, 0.08]), R)
            if L > 1.5:
                pm = 0.5 * (limb[2] + limb[3]) + np.array([0, 0, 0.12]) + side * rng.uniform(-0.2, 0.2)
                pad(pm, 0.68 * R, up_n=3)
            if L > 2.4:
                pad(limb[4] + side * 0.45 * R * (1 if rng.random() < 0.5 else -1) + np.array([0, 0, 0.05]),
                    0.6 * R, up_n=2)

    # crown top
    top, _ = trunk_at(12.3)
    for k in range(3):
        a = k * 2 * np.pi / 3 + 0.4
        pad(top + np.array([0.38 * math.cos(a), 0.38 * math.sin(a), -0.05]), 0.62)
    pad(top + np.array([0, 0, 0.3]), 0.55, up_n=4)

    order = ["BarkLower", "BarkUpper", "NeedleCore", "NeedleDark", "NeedleMid", "NeedleLight", "NeedleTip"]
    names = {"BarkLower": "TrunkLower", "BarkUpper": "TrunkUpper", "NeedleCore": "CrownCore",
             "NeedleDark": "NeedlesDark", "NeedleMid": "NeedlesMid", "NeedleLight": "NeedlesLight",
             "NeedleTip": "NeedlesTip"}
    meshes = [(names[k], bufs[k], k) for k in order if bufs[k].n]
    return meshes, mats


# --------------------------------------------------------------------------
# spruce
# --------------------------------------------------------------------------
def build_spruce():
    rng = np.random.default_rng(2207)
    mats = {
        "Bark": ((0.33, 0.26, 0.21), 0.92),
        "NeedleCore": ((0.05, 0.11, 0.09), 0.95),
        "NeedleDark": ((0.10, 0.21, 0.18), 0.80),
        "NeedleMid": ((0.14, 0.27, 0.24), 0.78),
        "NeedleLight": ((0.19, 0.33, 0.30), 0.75),
        "NeedleTip": ((0.34, 0.48, 0.43), 0.70),
    }
    bufs = {k: Buf() for k in mats}

    ztop = 11.7
    z = np.linspace(-0.15, ztop, 24)
    zc = np.maximum(z, 0)
    ax = 0.03 * np.sin(zc * 0.6)
    ay = 0.025 * np.sin(zc * 0.45 + 1.3) - 0.025 * math.sin(1.3)
    axis = np.stack([ax, ay, z], 1)
    radii = np.maximum(0.22 * (1 - zc / 12.2) ** 0.85 + 0.11 * np.exp(-zc / 0.3), 0.015)

    def bark(Z, TH):
        return (0.05 * np.sin(7 * TH + 0.8 * Z) + 0.03 * np.sin(12 * TH - 1.3 * Z + 2.0)
                + 0.07 * np.exp(-np.maximum(Z, 0) / 0.3) * np.sin(5 * TH + 0.5))

    tube(bufs["Bark"], axis, radii, 14, bark, cap_top=True)

    H0, H1 = 2.45, 11.25
    crown_top = 11.6

    def blen(h):
        rel = np.clip((h - H0) / (crown_top - H0), 0, 1)
        return 0.22 + 2.3 * (1 - rel) ** 0.92

    def nfn(P):
        d = P.copy()
        d[:, 2] = 0.0
        return normalize(normalize(d) + np.array([0, 0, 0.55]))

    def bough(h, az, L, rel, base):
        n = int(np.clip(round(4 + 8 * L / 2.4), 4, 12))
        t = np.linspace(0, 1, n + 1)
        bend = rng.normal(0, 0.15)
        azt = az + bend * t ** 2
        dist = 0.05 + L * t
        sag = 0.10 + 0.30 * (1 - rel)
        rise = 0.16 - 0.07 * (1 - rel)
        zt = h + L * (rise * t - sag * t ** 2 + 0.9 * np.clip(t - 0.72, 0, None) ** 2)
        mid = np.stack([base[0] + dist * np.cos(azt), base[1] + dist * np.sin(azt), zt], 1)
        T, S, U = frames(mid, roll=rng.normal(0, 0.15))
        W = min(0.55, 0.10 + 0.20 * L)
        w = W * (1 - t) ** 0.55 * (0.45 + 0.55 * np.minimum(1, 3 * t))
        tin = bufs["NeedleDark"] if rng.random() < 0.5 else bufs["NeedleMid"]
        ttip = bufs["NeedleTip"] if rng.random() < 0.55 else bufs["NeedleLight"]
        spray(mid, T, S, U, w, 0.38, 0.45, 0.55, nfn, tin, ttip)
        if L > 1.6:
            tl = (0.16, 0.28, 0.40, 0.52, 0.64, 0.76)
        elif L > 1.0:
            tl = (0.22, 0.38, 0.54, 0.70)
        elif L > 0.5:
            tl = (0.32, 0.58)
        else:
            tl = ()
        for j, tj in enumerate(tl):
            sgn = 1.0 if j % 2 == 0 else -1.0
            p0 = np.array([np.interp(tj, t, mid[:, c]) for c in range(3)])
            Tj = normalize(np.array([np.interp(tj, t, T[:, c]) for c in range(3)]))
            Sj = normalize(np.cross(ZUP, Tj))
            ang = math.radians(rng.uniform(42, 62))
            d = normalize(Tj * math.cos(ang) + sgn * Sj * math.sin(ang))
            ll = 0.45 * L * (1 - 0.5 * tj) * rng.uniform(0.85, 1.1)
            nl = max(3, n // 2)
            s = np.linspace(0, 1, nl + 1)
            lm = p0 + np.outer(s * ll, d) - np.outer(ll * (0.22 * s + 0.38 * s ** 2), ZUP)
            Tl, Sl, Ul = frames(lm, roll=rng.normal(0, 0.2))
            wl = 0.7 * W * (1 - s) ** 0.55 * (0.45 + 0.55 * np.minimum(1, 3 * s))
            spray(lm, Tl, Sl, Ul, wl, 0.3, 0.45, 0.55, nfn, tin, ttip)

    whorls = []
    h = H0
    while h < H1:
        whorls.append(h)
        h += 0.50 + rng.uniform(-0.07, 0.07)
    golden = np.pi * (3 - 5 ** 0.5)
    for wi, h in enumerate(whorls):
        rel = (h - H0) / (crown_top - H0)
        cnt = int(round(7 - 2.5 * rel))
        az0 = wi * golden + rng.uniform(0, 0.5)
        base = np.array([np.interp(h, z, ax), np.interp(h, z, ay)])
        for b in range(cnt):
            az = az0 + 2 * np.pi * b / cnt + rng.uniform(-0.25, 0.25)
            bough(h, az, blen(h) * rng.uniform(0.85, 1.12), rel, base)
        # one short internodal bough between whorls fills gaps
        if wi < len(whorls) - 1:
            hm = h + 0.25
            bough(hm, rng.uniform(0, 2 * np.pi), 0.6 * blen(hm), rel, base)

    # dark jagged core cone hides see-through gaps between tiers
    zcore = np.linspace(H0 - 0.55, crown_top - 0.3, 26)
    rcore = 0.30 * blen(zcore) + 0.05
    rcore[0] = 0.12
    rcore[1] *= 0.7
    core_axis = np.stack([np.interp(zcore, z, ax), np.interp(zcore, z, ay), zcore - 0.25], 1)

    def jag(Z, TH):
        return 0.16 * np.sin(9 * TH + 3.1 * Z) + 0.1 * np.sin(5 * TH - 2.2 * Z + 1.0)

    tube(bufs["NeedleCore"], core_axis, rcore, 20, jag, cap_top=True, cap_bottom=True)

    # leader: upward tufts at the top
    top = np.array([np.interp(11.35, z, ax), np.interp(11.35, z, ay), 11.35])
    for k in range(5):
        az = k * 2 * np.pi / 5 + rng.uniform(-0.2, 0.2)
        pitch = math.radians(rng.uniform(35, 55))
        d = np.array([math.cos(az) * math.cos(pitch), math.sin(az) * math.cos(pitch), math.sin(pitch)])
        lb = rng.uniform(0.35, 0.5)
        t = np.linspace(0, 1, 6)
        mid = top + np.array([0, 0, rng.uniform(-0.1, 0.1)]) + np.outer(t * lb, d)
        T, S, U = frames(mid)
        w = 0.14 * (1 - t) ** 0.55 * (0.45 + 0.55 * np.minimum(1, 3 * t))
        spray(mid, T, S, U, w, 0.3, 0.45, 0.55, nfn, bufs["NeedleMid"], bufs["NeedleTip"])
    for roll in (0.0, np.pi / 2):  # crossed vertical leader
        t = np.linspace(0, 1, 7)
        mid = top + np.outer(t * 0.75, np.array([0.02, 0.0, 1.0]))
        T, S, U = frames(mid, roll=roll)
        w = 0.13 * (1 - t) ** 0.6 * (0.5 + 0.5 * np.minimum(1, 3 * t))
        spray(mid, T, S, U, w, 0.0, 0.45, 0.5, nfn, bufs["NeedleMid"], bufs["NeedleTip"])

    names = {"Bark": "Trunk", "NeedleCore": "CrownCore", "NeedleDark": "NeedlesDark",
             "NeedleMid": "NeedlesMid", "NeedleLight": "NeedlesLight", "NeedleTip": "NeedlesTip"}
    meshes = [(names[k], bufs[k], k) for k in mats if bufs[k].n]
    return meshes, mats


# --------------------------------------------------------------------------
def _height(meshes):
    return max(b.arrays()[0][:, 2].max() for _, b, _ in meshes)


def build(out_dir: pathlib.Path) -> dict:
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"files": [], "bbox": {}, "triangles": {}, "root_prims": {}, "origin": {}}
    for fname, builder, height in (("tree_pine.usda", build_pine, PINE_HEIGHT),
                                   ("tree_spruce.usda", build_spruce, SPRUCE_HEIGHT)):
        meshes, mats = builder()
        scale = height / _height(meshes)  # exact nominal height (uniform scale, ~1)
        root = fname[:-5]
        bbox, ntri = write_usda(out_dir / fname, root, meshes, mats, scale=scale)
        manifest["files"].append(fname)
        manifest["bbox"][fname] = bbox
        manifest["triangles"][fname] = ntri
        manifest["root_prims"][fname] = "/" + root
        manifest["origin"][fname] = "trunk base on the ground (z=0); trunk sinks to z=-0.15"
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=pathlib.Path,
                    default=pathlib.Path(__file__).resolve().parents[2] / "build" / "estate-assets")
    args = ap.parse_args()
    print(json.dumps(build(args.out), indent=1))
