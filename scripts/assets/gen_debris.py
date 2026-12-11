#!/usr/bin/env python3
"""Generate the natural debris props: a fallen stick and a field stone.

Outputs (flat directory):
  stick.usda        fallen branch, 0.55 m along local x, crooked, two side twigs,
                    bark texture, pale broken ends. Origin at bbox centre.
  stone.usda        irregular rounded field stone 0.18 x 0.14 x 0.09 m, grey with
                    speckles and moss on top. Origin at bbox centre.
  debris_bark.png   tileable bark texture (u around the branch, v along it)
  debris_stone.png  speckled granite with moss (spherical mapping, v = up)

Both roots are dynamic rigid bodies (PhysicsRigidBodyAPI + PhysicsMassAPI) with
ONE box collider child (Cube, purpose guide, PhysicsCollisionAPI) and a physics
material (friction 1.0 / 1.0, restitution 0).

Standard library + numpy only. Deterministic (fixed seeds).
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

NAME = "debris"

STICK_SIZE = (0.55, 0.07, 0.04)   # collider box, metres
STONE_SIZE = (0.18, 0.14, 0.09)
STICK_MASS = 0.3
STONE_MASS = 2.0
BARK_PNG = f"{NAME}_bark.png"
STONE_PNG = f"{NAME}_stone.png"


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def srgb_to_linear(c):
    c = np.asarray(c, dtype=float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _f(x: float) -> str:
    v = float(x)
    if abs(v) < 5e-9:
        v = 0.0
    return f"{v:.6g}"


def _v3(a) -> str:
    return "[" + ", ".join(f"({_f(p[0])}, {_f(p[1])}, {_f(p[2])})" for p in a) + "]"


def _v2(a) -> str:
    return "[" + ", ".join(f"({_f(p[0])}, {_f(p[1])})" for p in a) + "]"


def _ints(a) -> str:
    return "[" + ", ".join(str(int(i)) for i in a) + "]"


def _col(c) -> str:
    return f"({_f(c[0])}, {_f(c[1])}, {_f(c[2])})"


def write_png(path: Path, rgb: np.ndarray) -> None:
    """Write an RGB uint8 array (h, w, 3) as PNG with zlib only."""
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9))
           + chunk(b"IEND", b""))
    path.write_bytes(png)


def tile_noise(rng, h, w, sy, sx):
    """Periodic (tileable) Gaussian-filtered noise, zero mean, unit std.

    sy, sx: feature size in pixels along rows / columns."""
    white = rng.standard_normal((h, w))
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    filt = np.exp(-2.0 * math.pi ** 2 * ((fy * sy) ** 2 + (fx * sx) ** 2))
    n = np.fft.ifft2(np.fft.fft2(white) * filt).real
    return (n - n.mean()) / (n.std() + 1e-12)


def fbm(rng, h, w, sy, sx, octaves=4):
    out = np.zeros((h, w))
    amp, tot = 1.0, 0.0
    for _ in range(octaves):
        out += amp * tile_noise(rng, h, w, max(sy, 0.5), max(sx, 0.5))
        tot += amp
        amp *= 0.5
        sy *= 0.5
        sx *= 0.5
    return out / tot


def sample_tex(img: np.ndarray, st: np.ndarray) -> np.ndarray:
    """Nearest sample of an sRGB uint8 image at USD st (t = 0 is the bottom row)."""
    h, w, _ = img.shape
    s = np.mod(st[:, 0], 1.0)
    t = np.mod(st[:, 1], 1.0)
    cols = np.clip((s * w).astype(int), 0, w - 1)
    rows = np.clip(((1.0 - t) * h).astype(int), 0, h - 1)
    return img[rows, cols].astype(float) / 255.0


def face_normals(pts, tris):
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    return np.cross(b - a, c - a)


def vertex_normals(pts, tris):
    fn = face_normals(pts, tris)
    vn = np.zeros_like(pts)
    for k in range(3):
        np.add.at(vn, tris[:, k], fn)
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    ln[ln < 1e-15] = 1.0
    return vn / ln


def orient_outward(pts, tris, ref_pts):
    """Flip any triangle whose normal points toward its reference point."""
    fn = face_normals(pts, tris)
    cen = pts[tris].mean(axis=1)
    bad = np.einsum("ij,ij->i", fn, cen - ref_pts) < 0
    tris = tris.copy()
    tris[bad] = tris[bad][:, [0, 2, 1]]
    return tris, int(bad.sum())


def fv_uv_fix(uv_tri):
    """uv per face corner (n, 3, 2): unwrap u across the seam (texture repeats)."""
    uv = uv_tri.copy()
    u = uv[:, :, 0]
    span = u.max(axis=1) - u.min(axis=1)
    wrap = span > 0.5
    uw = u[wrap]
    uw[uw < 0.5] += 1.0
    u[wrap] = uw
    uv[:, :, 0] = u
    return uv


# --------------------------------------------------------------------------
# USDA writing
# --------------------------------------------------------------------------
class Mesh:
    def __init__(self, name, pts, tris, material, st=None, colors=None):
        self.name = name
        self.pts = np.asarray(pts, float)
        self.tris = np.asarray(tris, int)
        self.material = material      # material prim name under Looks
        self.st = st                  # faceVarying (ntri*3, 2) or None
        self.colors = colors          # faceVarying (ntri*3, 3) linear, or None

    def text(self, root, display_color, ind="        "):
        n = vertex_normals(self.pts, self.tris)
        lo, hi = self.pts.min(axis=0), self.pts.max(axis=0)
        idx = self.tris.reshape(-1)
        L = [f'{ind}def Mesh "{self.name}" (',
             f'{ind}    prepend apiSchemas = ["MaterialBindingAPI"]',
             f'{ind})',
             f'{ind}{{',
             f'{ind}    uniform bool doubleSided = 0',
             f'{ind}    float3[] extent = [{_col(lo)}, {_col(hi)}]',
             f'{ind}    int[] faceVertexCounts = {_ints([3] * len(self.tris))}',
             f'{ind}    int[] faceVertexIndices = {_ints(idx)}',
             f'{ind}    point3f[] points = {_v3(self.pts)}',
             f'{ind}    normal3f[] normals = {_v3(n)} (',
             f'{ind}        interpolation = "vertex"',
             f'{ind}    )']
        if self.colors is not None:
            L += [f'{ind}    color3f[] primvars:displayColor = {_v3(self.colors)} (',
                  f'{ind}        interpolation = "faceVarying"',
                  f'{ind}    )']
        else:
            L += [f'{ind}    color3f[] primvars:displayColor = [{_col(display_color)}] (',
                  f'{ind}        interpolation = "constant"',
                  f'{ind}    )']
        if self.st is not None:
            L += [f'{ind}    texCoord2f[] primvars:st = {_v2(self.st)} (',
                  f'{ind}        interpolation = "faceVarying"',
                  f'{ind}    )']
        L += [f'{ind}    uniform token subdivisionScheme = "none"',
              f'{ind}    rel material:binding = </{root}/Looks/{self.material}>',
              f'{ind}}}']
        return "\n".join(L)


def material_text(root, name, diffuse_lin, roughness, metallic=0.0, texture=None,
                  ind="        "):
    p = f"/{root}/Looks/{name}"
    L = [f'{ind}def Material "{name}"',
         f'{ind}{{',
         f'{ind}    token outputs:surface.connect = <{p}/PBR.outputs:surface>',
         f'{ind}    def Shader "PBR"',
         f'{ind}    {{',
         f'{ind}        uniform token info:id = "UsdPreviewSurface"',
         f'{ind}        color3f inputs:diffuseColor = {_col(diffuse_lin)}']
    if texture:
        L.append(f'{ind}        color3f inputs:diffuseColor.connect = <{p}/Tex.outputs:rgb>')
    L += [f'{ind}        float inputs:roughness = {_f(roughness)}',
          f'{ind}        float inputs:metallic = {_f(metallic)}',
          f'{ind}        float inputs:opacity = 1',
          f'{ind}        token outputs:surface',
          f'{ind}    }}']
    if texture:
        L += [f'{ind}    def Shader "Tex"',
              f'{ind}    {{',
              f'{ind}        uniform token info:id = "UsdUVTexture"',
              f'{ind}        asset inputs:file = @./{texture}@',
              f'{ind}        float2 inputs:st.connect = <{p}/St.outputs:result>',
              f'{ind}        token inputs:sourceColorSpace = "sRGB"',
              f'{ind}        token inputs:wrapS = "repeat"',
              f'{ind}        token inputs:wrapT = "repeat"',
              f'{ind}        float3 outputs:rgb',
              f'{ind}    }}',
              f'{ind}    def Shader "St"',
              f'{ind}    {{',
              f'{ind}        uniform token info:id = "UsdPrimvarReader_float2"',
              f'{ind}        string inputs:varname = "st"',
              f'{ind}        float2 outputs:result',
              f'{ind}    }}']
    L.append(f'{ind}}}')
    return "\n".join(L)


def write_prop_usda(path: Path, root: str, meshes, materials, mass, box,
                    doc: str) -> None:
    """materials: list of (name, diffuse_srgb, roughness, texture-or-None)."""
    mat_txt = []
    disp = {}
    for (mname, srgb, rough, tex) in materials:
        lin = srgb_to_linear(srgb)
        disp[mname] = lin
        mat_txt.append(material_text(root, mname, lin, rough, 0.0, tex))
    half = [b / 2 for b in box]
    out = [
        "#usda 1.0",
        "(",
        f'    defaultPrim = "{root}"',
        f'    doc = "{doc}"',
        "    metersPerUnit = 1",
        '    upAxis = "Z"',
        ")",
        "",
        f'def Xform "{root}" (',
        '    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]',
        '    kind = "component"',
        ")",
        "{",
        "    bool physics:rigidBodyEnabled = 1",
        "    bool physics:kinematicEnabled = 0",
        f"    float physics:mass = {_f(mass)}",
        "",
        '    def Scope "Looks"',
        "    {",
        "\n".join(mat_txt),
        '        def Material "PhysicsMaterial" (',
        '            prepend apiSchemas = ["PhysicsMaterialAPI"]',
        "        )",
        "        {",
        "            float physics:staticFriction = 1",
        "            float physics:dynamicFriction = 1",
        "            float physics:restitution = 0",
        "        }",
        "    }",
        "",
        '    def Xform "Geom"',
        "    {",
        "\n".join(m.text(root, disp[m.material]) for m in meshes),
        "    }",
        "",
        '    def Cube "Collider" (',
        '        prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]',
        "    )",
        "    {",
        "        double size = 1",
        "        float3[] extent = [(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)]",
        '        uniform token purpose = "guide"',
        "        bool physics:collisionEnabled = 1",
        f"        rel material:binding:physics = </{root}/Looks/PhysicsMaterial> (",
        '            bindMaterialAs = "weakerThanDescendants"',
        "        )",
        f"        float3 xformOp:scale = ({_f(box[0])}, {_f(box[1])}, {_f(box[2])})",
        '        uniform token[] xformOpOrder = ["xformOp:scale"]',
        "    }",
        "}",
        "",
    ]
    path.write_text("\n".join(out))
    _ = half


# --------------------------------------------------------------------------
# textures
# --------------------------------------------------------------------------
def make_bark_texture(seed=11, h=256, w=256):
    rng = np.random.default_rng(seed)
    # rows = along the branch (t), columns = around it (s): long streaks
    streak = fbm(rng, h, w, 22.0, 2.6, 4)
    broad = tile_noise(rng, h, w, 40.0, 30.0)
    fine = tile_noise(rng, h, w, 1.2, 0.8)
    crack = np.exp(-(tile_noise(rng, h, w, 16.0, 1.4) ** 2) / 0.04)  # thin dark fissures
    t = np.clip(0.5 + 0.22 * streak + 0.10 * broad + 0.06 * fine, 0, 1)
    dark = np.array([0.20, 0.15, 0.11])
    light = np.array([0.50, 0.42, 0.33])
    col = dark + (light - dark) * t[..., None]
    col *= (1.0 - 0.55 * crack)[..., None]
    # grey-green lichen flecks
    lich = tile_noise(rng, h, w, 3.0, 3.0) + 0.6 * tile_noise(rng, h, w, 14.0, 14.0)
    lm = 0.55 * np.clip((lich - 2.0) / 0.3, 0, 1)[..., None]
    col = col * (1 - lm) + np.array([0.52, 0.56, 0.44]) * lm
    return np.clip(col * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _sph_dirs(h, w):
    """Unit direction of every pixel centre for the stone's spherical mapping:
    s = atan2(y, x) / 2pi + 0.5, t = acos(-z) / pi (t = 1 at the top, row 0)."""
    t = 1.0 - (np.arange(h) + 0.5) / h
    s = (np.arange(w) + 0.5) / w
    th = t[:, None] * math.pi
    ph = (s[None, :] - 0.5) * 2 * math.pi
    d = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph),
                  -np.cos(th) * np.ones_like(ph)], axis=-1)
    return d


def _wave_noise(rng, d, n, kmin, kmax):
    """Sum of random plane waves evaluated on directions d (..., 3): seamless on
    the sphere, so the texture has no seam or pole mismatch."""
    U = rng.standard_normal((3, n))
    U /= np.linalg.norm(U, axis=0, keepdims=True)
    k = rng.uniform(kmin, kmax, n)
    ph = rng.uniform(0, 2 * math.pi, n)
    a = 1.0 / k
    v = np.cos((d @ U) * k + ph) @ a
    return (v - v.mean()) / (v.std() + 1e-12)


def make_stone_texture(seed=23, h=512, w=1024):
    rng = np.random.default_rng(seed)
    d = _sph_dirs(h, w)
    base = _wave_noise(rng, d, 48, 2.0, 14.0)
    fine = _wave_noise(rng, d, 64, 18.0, 40.0)
    g = np.clip(0.5 + 0.26 * base + 0.08 * fine, 0, 1)[..., None]
    c0 = np.array([0.40, 0.40, 0.39])
    c1 = np.array([0.63, 0.61, 0.57])
    col = c0 + (c1 - c0) * g
    warm = _wave_noise(rng, d, 16, 1.5, 5.0)
    col += (0.03 * warm)[..., None] * np.array([1.0, 0.7, 0.2])
    # moss on the upper cap only
    mn = _wave_noise(rng, d, 48, 6.0, 26.0)
    moss = np.clip((0.9 * mn + 3.0 * (d[..., 2] - 0.74) - 0.32) / 0.3, 0, 1)
    mshade = np.clip(0.5 + 0.35 * _wave_noise(rng, d, 48, 25.0, 60.0), 0, 1)[..., None]
    mcol = np.array([0.33, 0.43, 0.15]) * (1 - mshade) + np.array([0.20, 0.28, 0.09]) * mshade
    col = col * (1 - moss[..., None]) + mcol * moss[..., None]
    # mineral speckles painted as small round spots (aspect-corrected)
    for count, tone, ang, k in ((2200, (0.17, 0.17, 0.18), 0.009, 0.7),
                                (900, (0.80, 0.79, 0.76), 0.007, 0.5)):
        P = rng.standard_normal((count, 3))
        P /= np.linalg.norm(P, axis=1, keepdims=True)
        tone = np.array(tone)
        for pt in P:
            if pt[2] > 0.74 and rng.random() < 0.7:
                continue                      # fewer speckles under the moss
            th = math.acos(max(-1.0, min(1.0, -pt[2])))
            sc = math.atan2(pt[1], pt[0]) / (2 * math.pi) + 0.5
            rc = (1.0 - th / math.pi) * h - 0.5
            cc = sc * w - 0.5
            a = ang * rng.uniform(0.6, 1.4)
            hr = max(0.6, a / math.pi * h)
            hc = min(w / 4, max(0.6, a / max(math.sin(th), 0.02) / (2 * math.pi) * w))
            rows = np.arange(int(math.floor(rc - hr)), int(math.ceil(rc + hr)) + 1)
            rows = rows[(rows >= 0) & (rows < h)]
            cols = np.arange(int(math.floor(cc - hc)), int(math.ceil(cc + hc)) + 1)
            if len(rows) == 0:
                continue
            m = (((cols[None, :] - cc) / hc) ** 2 + ((rows[:, None] - rc) / hr) ** 2) <= 1.0
            rr, cc_i = np.nonzero(m)
            ri, ci = rows[rr], np.mod(cols[cc_i], w)
            col[ri, ci] = col[ri, ci] * (1 - k) + tone * k
    return np.clip(col * 255.0 + 0.5, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# stick
# --------------------------------------------------------------------------
def _frames(c):
    """Tangent / lateral / up frames along a mostly horizontal polyline."""
    T = np.gradient(c, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    Z = np.array([0.0, 0.0, 1.0])
    B = np.cross(Z, T)
    B /= np.linalg.norm(B, axis=1, keepdims=True)
    N = np.cross(T, B)
    return T, B, N


def _tube(c, r, sides, rng, ridge=0.0, jag_ends=(False, False), twist=0.0):
    """Ring points of a tube along centreline c (n,3) with radii r (n,)."""
    T, B, N = _frames(c)
    n = len(c)
    th = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    rings = np.zeros((n, sides, 3))
    s_len = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    for i in range(n):
        ph = twist * s_len[i]
        rr = r[i] * (1.0 + ridge * np.cos(5 * th + ph + 0.7 * math.sin(40 * s_len[i]))
                     + 0.5 * ridge * rng.standard_normal(sides))
        ring = c[i] + rr[:, None] * (np.cos(th)[:, None] * B[i] + np.sin(th)[:, None] * N[i])
        rings[i] = ring
    for e, flag in zip((0, n - 1), jag_ends):
        if flag:
            sgn = -1.0 if e == 0 else 1.0
            jag = rng.uniform(-0.0045, 0.0045, sides)
            rings[e] += (sgn * jag)[:, None] * T[e]
    return rings, T, s_len


def _tube_faces(n, sides, offset=0):
    tris = []
    for i in range(n - 1):
        for j in range(sides):
            j1 = (j + 1) % sides
            v00 = offset + i * sides + j
            v01 = offset + i * sides + j1
            v10 = offset + (i + 1) * sides + j
            v11 = offset + (i + 1) * sides + j1
            tris.append((v00, v01, v11))
            tris.append((v00, v11, v10))
    return tris


def build_stick(out_dir: Path, bark_img: np.ndarray):
    rng = np.random.default_rng(5)
    # ---- main branch centreline: crooked, gentle kink near +0.08 m
    nseg = 24
    xs = np.linspace(-0.275, 0.275, nseg + 1)
    y = (0.0035 * np.sin(xs * 9.0 + 0.6) + 0.0015 * np.sin(xs * 23.0 + 1.1)
         + 0.0065 * np.tanh((xs - 0.08) / 0.025))
    z = 0.0012 * np.sin(xs * 7.0 + 2.0)
    c = np.stack([xs, y, z], axis=1)
    s01 = (xs - xs[0]) / (xs[-1] - xs[0])
    r = 0.0205 * (1.0 - 0.18 * s01)
    r += 0.0022 * np.exp(-((xs + 0.11) / 0.02) ** 2)      # knot bulge
    r += 0.0012 * np.exp(-((xs - 0.14) / 0.015) ** 2)
    sides = 12
    rings, T, s_len = _tube(c, r, sides, rng, ridge=0.045, jag_ends=(True, True), twist=6.0)
    bark_pts = [rings.reshape(-1, 3)]
    bark_tris = _tube_faces(nseg + 1, sides)
    ref = [np.repeat(c, sides, axis=0)]   # per-vertex centreline (for orientation)
    uv = []                               # per-vertex (u, v) before seam fix
    th_u = np.arange(sides) / sides
    vv = s_len / (2 * math.pi * 0.02) * 0.5
    uv.append(np.stack([np.tile(th_u, nseg + 1), np.repeat(vv, sides)], axis=1))

    # ---- side twigs (horizontal plane, both on +y within the width budget)
    zmin_main = (c[:, 2] - r).min()
    twig_specs = [
        # (main x of base, heading deg, length, base r, tip r)
        (-0.07, -27.0, 0.100, 0.0066, 0.0022),
        (0.16, -152.0, 0.082, 0.0056, 0.0020),
    ]
    off = len(bark_pts[0])
    ends = []  # tip info
    for k, (bx, hd, ln, r0, r1) in enumerate(twig_specs):
        i0 = int(np.argmin(np.abs(xs - bx)))
        base = c[i0].copy()
        ang = math.radians(hd)
        ts = np.linspace(0.0, 1.0, 8)
        bend = math.radians(14.0) * (-1 if k == 0 else 1)
        pts_c = []
        p = base.copy()
        for j, t in enumerate(ts):
            if j == 0:
                pts_c.append(p.copy())
                continue
            a = ang + bend * t
            p = p + (ln / (len(ts) - 1)) * np.array([math.cos(a), math.sin(a), 0.0])
            pts_c.append(p.copy())
        tc = np.array(pts_c)
        rt = r0 + (r1 - r0) * ts
        sm = np.clip(ts / 0.45, 0, 1)
        sm = sm * sm * (3 - 2 * sm)
        tc[:, 2] = base[2] * (1 - sm) + (zmin_main + rt + 0.003) * sm
        tsides = 6
        trings, tT, ts_len = _tube(tc, rt, tsides, rng, ridge=0.03)
        npts = trings.reshape(-1, 3)
        tip = tc[-1] + tT[-1] * (r1 * 1.6)
        tris = _tube_faces(len(tc), tsides, offset=off)
        last = off + (len(tc) - 1) * tsides
        tip_idx = off + len(npts)
        for j in range(tsides):
            tris.append((last + j, last + (j + 1) % tsides, tip_idx))
        bark_pts.append(npts)
        bark_pts.append(tip[None, :])
        bark_tris += tris
        ref.append(np.repeat(tc, tsides, axis=0))
        ref.append(tc[-1][None, :] - tT[-1] * 0.01)
        tu = np.arange(tsides) / tsides
        tv = ts_len / (2 * math.pi * 0.02) * 0.5 + 0.37 * (k + 1)
        uv.append(np.stack([np.tile(tu, len(tc)), np.repeat(tv, tsides)], axis=1))
        uv.append(np.array([[0.5, tv[-1] + 0.02]]))
        off += len(npts) + 1
        ends.append(tip)

    P = np.concatenate(bark_pts)
    R = np.concatenate(ref)
    UVv = np.concatenate(uv)
    Tr = np.array(bark_tris)

    # ---- broken, splintered end caps (pale wood)
    cap_pts, cap_tris, cap_ref = [], [], []
    for e, sgn in ((0, -1.0), (nseg, 1.0)):
        rim = rings[e]
        cen = rim.mean(axis=0)
        mid = cen + 0.55 * (rim - cen) + (sgn * rng.uniform(0.001, 0.006, sides))[:, None] * T[e]
        tipc = cen + sgn * 0.004 * T[e]
        o = len(cap_pts) and sum(len(a) for a in cap_pts)
        cap_pts += [rim, mid, tipc[None, :]]
        ci = o + 2 * sides
        for j in range(sides):
            j1 = (j + 1) % sides
            a, b = o + j, o + j1
            ma, mb = o + sides + j, o + sides + j1
            cap_tris += [(a, b, mb), (a, mb, ma), (ma, mb, ci)]
        cap_ref.append(np.repeat((cen - sgn * 0.05 * T[e])[None, :], 2 * sides + 1, axis=0))
    CP = np.concatenate(cap_pts)
    CT = np.array(cap_tris)
    CR = np.concatenate(cap_ref)

    # ---- fit to the collider box and recentre on the bbox centre
    allp = np.concatenate([P, CP])
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    ctr = (lo + hi) / 2
    size = hi - lo
    sc = np.array([STICK_SIZE[0] / size[0],
                   min(1.0, STICK_SIZE[1] / size[1]),
                   STICK_SIZE[2] / size[2]])
    P = (P - ctr) * sc
    R = (R - ctr) * sc
    CP = (CP - ctr) * sc
    CR = (CR - ctr) * sc

    # orientation: face normal must point away from the centreline reference
    Tr, flips_b = orient_outward(P, Tr, R[Tr].mean(axis=1))
    CT, flips_c = orient_outward(CP, CT, CR[CT].mean(axis=1))

    st = fv_uv_fix(UVv[Tr])                         # (n,3,2)
    st_flat = st.reshape(-1, 2)
    bark_cols = srgb_to_linear(sample_tex(bark_img, st_flat))
    cap_lin = np.tile(srgb_to_linear([0.80, 0.69, 0.52]), (len(CT) * 3, 1))
    # slightly darker rim on the end grain
    rim_mask = (CT.reshape(-1) % (2 * sides + 1)) < sides
    cap_lin[rim_mask] = srgb_to_linear([0.62, 0.50, 0.36])

    meshes = [Mesh("bark", P, Tr, "Bark", st=st_flat, colors=bark_cols),
              Mesh("broken_ends", CP, CT, "Wood", colors=cap_lin)]
    mats = [("Bark", [0.36, 0.29, 0.22], 0.92, BARK_PNG),
            ("Wood", [0.80, 0.69, 0.52], 0.80, None)]
    path = out_dir / "stick.usda"
    write_prop_usda(path, "stick", meshes, mats, STICK_MASS, STICK_SIZE,
                    "Kazam estate: fallen branch (dynamic rigid body, box collider)")
    allp = np.concatenate([P, CP])
    return path, allp, len(Tr) + len(CT), flips_b + flips_c


# --------------------------------------------------------------------------
# stone
# --------------------------------------------------------------------------
def icosphere(sub):
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
         (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9),
         (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2),
         (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    verts = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(sub):
        cache = {}
        nf = []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]

        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    return np.array(verts), np.array(f)


def build_stone(out_dir: Path, stone_img: np.ndarray):
    rng = np.random.default_rng(31)
    d, F = icosphere(3)                     # 642 verts, 1280 tris
    # rotate so no icosahedron vertex sits on the poles' seam pattern
    a = 0.37
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    d = d @ Rz.T
    r = np.ones(len(d))
    for (n, kmin, kmax, amp) in ((6, 1.4, 2.6, 0.085), (10, 3.5, 6.0, 0.022), (14, 9.0, 13.0, 0.005)):
        for _ in range(n):
            u = rng.standard_normal(3)
            u /= np.linalg.norm(u)
            k = rng.uniform(kmin, kmax)
            r += amp * np.cos(k * (d @ u) + rng.uniform(0, 2 * math.pi))
    p = d * r[:, None] * np.array([0.090, 0.071, 0.052])
    # two soft planar facets (weathered fracture faces)
    for _ in range(3):
        nrm = rng.standard_normal(3)
        nrm[2] = abs(nrm[2]) * 0.4
        nrm /= np.linalg.norm(nrm)
        h = np.percentile(p @ nrm, 74)
        over = p @ nrm - h
        m = over > 0
        p[m] -= (0.8 * over[m])[:, None] * nrm
    p[:, 0] += 0.18 * p[:, 2]                 # slight lean: less like an egg
    # flattened underside so it sits stably
    zc = np.percentile(p[:, 2], 22)
    low = p[:, 2] < zc
    p[low, 2] = zc + (p[low, 2] - zc) * 0.22
    # fit exactly to the collider box and recentre
    lo, hi = p.min(axis=0), p.max(axis=0)
    p = (p - (lo + hi) / 2) * (np.array(STONE_SIZE) / (hi - lo))
    F, flips = orient_outward(p, F, np.zeros((len(F), 3)))
    # spherical UVs from the undisplaced direction (v = 1 at the top)
    u = np.arctan2(d[:, 1], d[:, 0]) / (2 * math.pi) + 0.5
    v = np.arccos(np.clip(-d[:, 2], -1, 1)) / math.pi
    uvt = fv_uv_fix(np.stack([u, v], axis=1)[F])
    pole = np.abs(d[F][:, :, 2]) > 0.9999   # pole corner: take the mean u of the others
    for fi, ci in zip(*np.nonzero(pole)):
        others = [k for k in range(3) if k != ci]
        uvt[fi, ci, 0] = uvt[fi, others, 0].mean()
    st = uvt.reshape(-1, 2)
    cols = srgb_to_linear(sample_tex(stone_img, st))
    meshes = [Mesh("rock", p, F, "Stone", st=st, colors=cols)]
    mats = [("Stone", [0.52, 0.51, 0.48], 0.85, STONE_PNG)]
    path = out_dir / "stone.usda"
    write_prop_usda(path, "stone", meshes, mats, STONE_MASS, STONE_SIZE,
                    "Kazam estate: field stone (dynamic rigid body, box collider)")
    return path, p, len(F), flips


# --------------------------------------------------------------------------
def build(out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bark = make_bark_texture()
    stone_tex = make_stone_texture()
    write_png(out_dir / BARK_PNG, bark)
    write_png(out_dir / STONE_PNG, stone_tex)
    sp, spts, stris, sflip = build_stick(out_dir, bark)
    tp, tpts, ttris, tflip = build_stone(out_dir, stone_tex)

    def bb(a):
        return [[round(float(x), 4) for x in a.min(axis=0)],
                [round(float(x), 4) for x in a.max(axis=0)]]

    return {
        "files": [sp.name, tp.name, BARK_PNG, STONE_PNG],
        "bbox": {sp.name: bb(spts), tp.name: bb(tpts)},
        "triangles": {sp.name: int(stris), tp.name: int(ttris)},
        "root_prims": {sp.name: "/stick", tp.name: "/stone"},
        "rigid_body": {sp.name: {"mass_kg": STICK_MASS, "collider_box_m": list(STICK_SIZE)},
                       tp.name: {"mass_kg": STONE_MASS, "collider_box_m": list(STONE_SIZE)}},
        "rest_height_z": {sp.name: STICK_SIZE[2] / 2, tp.name: STONE_SIZE[2] / 2},
        "flipped_faces": {sp.name: sflip, tp.name: tflip},
    }


def main(argv=None):
    repo = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=repo / "build" / "estate-assets")
    args = ap.parse_args(argv)
    man = build(args.out)
    print(json.dumps({NAME: man}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
