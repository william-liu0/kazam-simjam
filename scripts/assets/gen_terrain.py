"""Ground of the whole Kazam estate: terrain.usda plus terrain_*.png textures.

One static, visual-only asset placed at the world origin (world coordinates are
written directly). Layers, each on its own height step so nothing z-fights:

  z 0.004  general lawns (tiled grass texture, faint broad mowing bands)
  z 0.006  work-lawn base (hole cut in the general lawn) + ~92k mowed blades,
           tips at most 0.035, stripes exactly on the four swaths + edge strip
  z 0.008  woods floor along the +x side (noisy boundary)
  z 0.012  woods floor behind the mansion
  z 0.016  gravel forecourt / terrace
  z 0.020  mulch under hedges and flower beds
  z 0.024  mulch rings under trees

No colliders (the simulator has its own ground plane at z = 0), nothing
transparent. Standard library + numpy only. Deterministic.

Run:  uv run --with numpy python scripts/assets/gen_terrain.py [--out DIR]
"""
from __future__ import annotations

import argparse
import math
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

NAME = "terrain"
ROOT = "/terrain"
REPO = Path(__file__).resolve().parents[2]

# ----------------------------------------------------------------------------
# Layout (estate.py wins when it exists and has the attribute)
# ----------------------------------------------------------------------------
GROUND = (-45.0, 50.0, -22.0, 58.0)           # x0, x1, y0, y1
WORK = (0.6, 12.6, -6.99, 0.99)               # work lawn
SWATHS = [  # (y_hi, y_lo, light?)
    (0.99, -0.94, True),
    (-0.94, -2.82, False),
    (-2.82, -4.70, True),
    (-4.70, -6.63, False),
    (-6.63, -6.99, True),                     # edge strip cut by the trimmer
]
SWATH_DIR = [1.0, -1.0, 1.0, -1.0, 1.0]       # mowing direction along x (blade lean)
FORECOURT_FALLBACK = [(-12.0, 25.0, 6.5, 16.0)]
WOODS_SIDE_X = 16.6
WOODS_BACK_Y = 40.0

Z_LAWN, Z_WORK, Z_WOODS, Z_WOODS2, Z_GRAVEL, Z_BED, Z_RING = (
    0.004, 0.006, 0.008, 0.012, 0.016, 0.020, 0.024)
BLADE_TOP = 0.035
N_BLADES = 92000
MOWED_LIGHT = (110, 164, 62)                  # sRGB stripe base colours
MOWED_DARK = (68, 116, 40)


def _load_estate():
    try:
        sys.path.insert(0, str(REPO / "src"))
        import importlib
        return importlib.import_module("kazam.estate")
    except Exception as exc:  # half-written or missing: fall back
        print(f"[terrain] estate.py not used ({type(exc).__name__}: {exc})")
        return None


def _num(v):
    return isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool)


def _rect_poly(x0, x1, y0, y1):
    x0, x1 = sorted((float(x0), float(x1)))
    y0, y1 = sorted((float(y0), float(y1)))
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _circle_poly(cx, cy, r, n=28, rng=None, wobble=0.0):
    pts = []
    ph = rng.uniform(0, 6.28, 3) if rng is not None else np.zeros(3)
    for i in range(n):
        a = 2 * math.pi * i / n
        rr = r * (1 + wobble * (0.5 * math.sin(3 * a + ph[0]) + 0.3 * math.sin(5 * a + ph[1])
                                + 0.2 * math.sin(8 * a + ph[2])))
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return pts


def _oriented_rect(cx, cy, sx, sy, yaw=0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    out = []
    for dx, dy in ((-sx / 2, -sy / 2), (sx / 2, -sy / 2), (sx / 2, sy / 2), (-sx / 2, sy / 2)):
        out.append((cx + c * dx - s * dy, cy + s * dx + c * dy))
    return out


def _shape_to_poly(item, default_r=1.0, pad=0.0):
    """Best-effort conversion of an estate.py entry to a 2D polygon (or None)."""
    try:
        if hasattr(item, "_asdict"):
            item = item._asdict()
        elif hasattr(item, "__dict__") and not isinstance(item, dict):
            item = dict(vars(item))
        if isinstance(item, dict):
            d = {str(k).lower(): v for k, v in item.items()}
            for k in ("polygon", "poly", "points", "outline", "footprint", "vertices"):
                if k in d and len(d[k]) >= 3 and len(d[k][0]) >= 2:
                    return [(float(p[0]), float(p[1])) for p in d[k]]
            for k in ("rect", "bounds", "box", "area", "region", "xyxy"):
                if k in d:
                    p = _shape_to_poly(d[k], default_r, pad)
                    if p:
                        return p
            if all(k in d for k in ("x0", "x1", "y0", "y1")):
                return _rect_poly(d["x0"] - pad, d["x1"] + pad, d["y0"] - pad, d["y1"] + pad)
            if all(k in d for k in ("xmin", "xmax", "ymin", "ymax")):
                return _rect_poly(d["xmin"] - pad, d["xmax"] + pad, d["ymin"] - pad, d["ymax"] + pad)
            if "x" in d and "y" in d and not _num(d["x"]) and len(d["x"]) == 2:
                return _rect_poly(d["x"][0] - pad, d["x"][1] + pad, d["y"][0] - pad, d["y"][1] + pad)
            if "min" in d and "max" in d:
                return _rect_poly(d["min"][0] - pad, d["max"][0] + pad, d["min"][1] - pad, d["max"][1] + pad)
            c = None
            for k in ("center", "centre", "position", "pos", "xy", "xyz", "at", "location"):
                if k in d:
                    c = (float(d[k][0]), float(d[k][1]))
                    break
            if c is None and "x" in d and "y" in d and _num(d["x"]):
                c = (float(d["x"]), float(d["y"]))
            if c is None:
                return None
            yaw = 0.0
            for k in ("yaw", "heading", "angle", "rot", "rotation"):
                if k in d and _num(d[k]):
                    yaw = float(d[k])
                    if abs(yaw) > 2 * math.pi + 0.01:
                        yaw = math.radians(yaw)
            for k in ("size", "extent", "dims", "scale", "footprint_size"):
                if k in d and not _num(d[k]) and len(d[k]) >= 2:
                    return _oriented_rect(c[0], c[1], float(d[k][0]) + 2 * pad, float(d[k][1]) + 2 * pad, yaw)
            for k in ("length", "len"):
                if k in d and ("width" in d or "depth" in d):
                    w = d.get("width", d.get("depth"))
                    return _oriented_rect(c[0], c[1], float(d[k]) + 2 * pad, float(w) + 2 * pad, yaw)
            r = None
            for k in ("canopy_radius", "canopy", "radius", "r", "crown_radius", "spread"):
                if k in d and _num(d[k]):
                    r = float(d[k])
                    break
            if r is None:
                for k in ("diameter", "d", "width"):
                    if k in d and _num(d[k]):
                        r = float(d[k]) / 2
                        break
            return ("circle", c[0], c[1], (r if r is not None else default_r) + pad)
        seq = list(item)
        if len(seq) >= 3 and not _num(seq[0]) and len(seq[0]) >= 2:
            return [(float(p[0]), float(p[1])) for p in seq]
        if len(seq) == 2 and not _num(seq[0]):      # ((x0, y0), (x1, y1))
            return _rect_poly(seq[0][0] - pad, seq[1][0] + pad, seq[0][1] - pad, seq[1][1] + pad)
        if len(seq) == 4 and all(_num(v) for v in seq):
            a, b, c2, e = (float(v) for v in seq)
            if a < b and c2 < e:                          # x0, x1, y0, y1
                return _rect_poly(a - pad, b + pad, c2 - pad, e + pad)
            return _rect_poly(a - pad, c2 + pad, b - pad, e + pad)  # x0, y0, x1, y1
        if len(seq) == 3 and all(_num(v) for v in seq):
            return ("circle", float(seq[0]), float(seq[1]), float(seq[2]) + pad)
        if len(seq) == 2 and all(_num(v) for v in seq):
            return ("circle", float(seq[0]), float(seq[1]), default_r + pad)
    except Exception:
        return None
    return None


def _entries(est, *names):
    out = []
    if est is None:
        return out
    for n in names:
        v = getattr(est, n, None)
        if v is None:
            continue
        if isinstance(v, dict):
            # either a single shape or a mapping name -> shape
            p = _shape_to_poly(v)
            if p is not None and not all(isinstance(x, (dict, list, tuple)) for x in v.values()):
                out.append(v)
            else:
                out.extend(v.values())
        elif isinstance(v, (list, tuple)):
            if v and (_num(v[0]) or (len(v) >= 3 and not _num(v[0]) and len(v[0]) == 2 and _num(v[0][0]))):
                out.append(v)            # a single rectangle or polygon
            else:
                out.extend(v)
        else:
            out.append(v)
    return out


def _bounds4(v, fallback):
    p = _shape_to_poly(v) if v is not None else None
    if isinstance(p, list):
        xs = [q[0] for q in p]
        ys = [q[1] for q in p]
        return (min(xs), max(xs), min(ys), max(ys))
    return fallback


# ----------------------------------------------------------------------------
# Small geometry helpers
# ----------------------------------------------------------------------------
def _area(poly):
    a = 0.0
    for i in range(len(poly)):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % len(poly)]
        a += x0 * y1 - x1 * y0
    return a / 2


def _ear_clip(poly):
    """Triangulate a simple polygon (list of (x, y)); returns index triples (CCW)."""
    pts = list(poly)
    idx = list(range(len(pts)))
    if _area(pts) < 0:
        idx.reverse()
    tris = []

    def inside(p, a, b, c):
        def s(p1, p2, p3):
            return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
        d1, d2, d3 = s(p, a, b), s(p, b, c), s(p, c, a)
        return not ((d1 < 0 or d2 < 0 or d3 < 0) and (d1 > 0 or d2 > 0 or d3 > 0))

    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1
        n = len(idx)
        found = False
        for i in range(n):
            ia, ib, ic = idx[i - 1], idx[i], idx[(i + 1) % n]
            a, b, c = pts[ia], pts[ib], pts[ic]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-12:
                continue
            if any(inside(pts[j], a, b, c) for j in idx if j not in (ia, ib, ic)):
                continue
            tris.append((ia, ib, ic))
            idx.pop(i)
            found = True
            break
        if not found:
            break
    if len(idx) == 3:
        tris.append(tuple(idx))
    return tris


def _smooth1d(t, rng, amp, scales=(9.0, 4.0, 1.7, 0.8)):
    out = np.zeros_like(t, dtype=float)
    weights = (0.5, 0.28, 0.14, 0.08)
    for s, w in zip(scales, weights):
        ph = rng.uniform(0, 2 * math.pi)
        ph2 = rng.uniform(0, 2 * math.pi)
        out += w * (0.6 * np.sin(t / s + ph) + 0.4 * np.sin(t / (s * 0.63) + ph2))
    return amp * out / sum(weights)


# ----------------------------------------------------------------------------
# PNG + procedural textures (tileable through FFT filtering)
# ----------------------------------------------------------------------------
def _write_png(path: Path, img: np.ndarray):
    img = np.ascontiguousarray(np.clip(img, 0, 255).astype(np.uint8))
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(h))

    def chunk(tag, data):
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def _tile_noise(n, rng, k_lo, k_hi, aniso=None):
    """Periodic band-limited noise in [-1, 1]-ish (unit std scaled)."""
    white = rng.standard_normal((n, n))
    f = np.fft.fftfreq(n) * n
    kx, ky = np.meshgrid(f, f)
    if aniso is not None:
        ang, ratio = aniso
        c, s = math.cos(ang), math.sin(ang)
        u = c * kx + s * ky
        v = -s * kx + c * ky
        k = np.sqrt(u ** 2 + (v * ratio) ** 2)
    else:
        k = np.sqrt(kx ** 2 + ky ** 2)
    filt = np.exp(-((np.log(np.maximum(k, 1e-6)) - math.log(math.sqrt(k_lo * k_hi))) ** 2)
                  / (2 * (math.log(k_hi / k_lo) / 2.5) ** 2))
    filt[0, 0] = 0
    out = np.real(np.fft.ifft2(np.fft.fft2(white) * filt))
    return out / (out.std() + 1e-9)


def _stamp(img, rng, n_items, r_px, colors, elong=(1.0, 1.0), alpha=1.0, shade=0.0):
    """Paint wrapped, rotated ellipses (leaves, pebbles, chips) onto img (float sRGB)."""
    H, W, _ = img.shape
    colors = np.asarray(colors, dtype=float)
    for _ in range(n_items):
        cx, cy = rng.uniform(0, W), rng.uniform(0, H)
        a = rng.uniform(*r_px)
        b = a / rng.uniform(*elong)
        th = rng.uniform(0, math.pi)
        col = colors[rng.integers(len(colors))] * rng.uniform(0.82, 1.15)
        R = int(math.ceil(max(a, b))) + 1
        xs = np.arange(int(cx) - R, int(cx) + R + 1)
        ys = np.arange(int(cy) - R, int(cy) + R + 1)
        X, Y = np.meshgrid(xs + 0.5 - cx, ys + 0.5 - cy)
        c, s = math.cos(th), math.sin(th)
        u = (c * X + s * Y) / a
        v = (-s * X + c * Y) / b
        d = u * u + v * v
        m = np.clip((1.0 - d) * 3.0, 0, 1) * alpha
        if not m.any():
            continue
        tint = col[None, None, :] * (1.0 - shade * np.clip(d, 0, 1))[..., None]
        yi = (ys % H)[:, None]
        xi = (xs % W)[None, :]
        patch = img[yi, xi]
        img[yi, xi] = patch * (1 - m[..., None]) + tint * m[..., None]


def tex_lawn(rng, n=1024):
    # 8 m tile: macro patches + clumps + brushed blade streaks + speckles
    macro = _tile_noise(n, rng, 1.0, 3.0)
    mid = _tile_noise(n, rng, 6.0, 20.0)
    fine = _tile_noise(n, rng, 120.0, 400.0, aniso=(0.6, 3.0))
    fine2 = _tile_noise(n, rng, 150.0, 450.0, aniso=(2.2, 3.0))
    dark = np.array([62, 108, 38], float)
    light = np.array([104, 152, 60], float)
    yellow = np.array([138, 150, 70], float)
    t = np.clip(0.5 + 0.18 * macro + 0.12 * mid, 0, 1)[..., None]
    img = dark * (1 - t) + light * t
    dry = np.clip((_tile_noise(n, rng, 3.0, 9.0) - 1.4) * 0.6, 0, 0.35)[..., None]
    img = img * (1 - dry) + yellow * dry
    img *= (1.0 + 0.10 * fine[..., None] + 0.08 * fine2[..., None])
    sp = rng.random((n, n))
    img[sp < 0.012] *= 0.72
    img[sp > 0.992] = img[sp > 0.992] * 0.6 + np.array([160, 185, 95]) * 0.4
    return img


def tex_mowed(rng, n=512):
    """1.5 m tile of freshly cut turf: fine streaks along the mowing direction (x)."""
    fine = _tile_noise(n, rng, 60.0, 220.0, aniso=(0.0, 4.0))
    fine2 = _tile_noise(n, rng, 120.0, 250.0)
    patch = _tile_noise(n, rng, 2.0, 6.0)
    g = 1.0 + 0.10 * fine + 0.06 * fine2 + 0.05 * patch
    sp = rng.random((n, n))
    g[sp < 0.02] *= 0.75
    g[sp > 0.985] *= 1.25
    return g  # luminance multiplier, tinted per stripe


def tex_woods(rng, n=1024):
    # 6 m tile: dark soil, leaf litter, twigs, moss
    soil = np.array([58, 44, 31], float)
    img = soil * (1 + 0.18 * _tile_noise(n, rng, 2.0, 10.0)[..., None]
                  + 0.10 * _tile_noise(n, rng, 60.0, 250.0)[..., None])
    moss = np.clip((_tile_noise(n, rng, 2.0, 7.0) - 1.0) * 0.7, 0, 0.6)[..., None]
    img = img * (1 - moss) + np.array([70, 92, 40], float) * moss
    leaves = [(118, 72, 34), (150, 88, 32), (132, 104, 48), (86, 58, 32), (104, 46, 28), (160, 120, 52)]
    _stamp(img, rng, 5200, (4.0, 10.0), leaves, elong=(1.4, 2.4), alpha=0.85, shade=0.4)
    _stamp(img, rng, 320, (16.0, 46.0), [(72, 54, 36), (92, 70, 46), (52, 40, 28)], elong=(9.0, 16.0), shade=0.3)
    _stamp(img, rng, 1800, (2.5, 6.0), leaves, elong=(1.3, 2.0), alpha=0.8, shade=0.45)
    return img * 0.86


def tex_gravel(rng, n=512):
    # 2 m tile, 3.9 mm/px: pebbles 6..22 mm
    base = np.array([158, 142, 112], float)
    img = base * (1 + 0.08 * _tile_noise(n, rng, 4.0, 20.0)[..., None])
    stones = [(214, 196, 160), (186, 168, 134), (160, 146, 122), (224, 214, 194), (140, 126, 104), (198, 174, 132)]
    _stamp(img, rng, 16000, (1.6, 3.4), stones, elong=(1.0, 1.6), shade=0.45)
    _stamp(img, rng, 6000, (1.2, 2.4), stones, elong=(1.0, 1.5), shade=0.5)
    return img


def tex_mulch(rng, n=512):
    # 2 m tile: dark reddish-brown bark chips
    base = np.array([66, 40, 28], float)
    img = base * (1 + 0.15 * _tile_noise(n, rng, 4.0, 30.0)[..., None])
    chips = [(98, 58, 36), (82, 48, 30), (118, 74, 46), (58, 36, 24), (104, 66, 40)]
    _stamp(img, rng, 9000, (2.5, 6.0), chips, elong=(2.0, 4.0), shade=0.5)
    return img


# ----------------------------------------------------------------------------
# USDA writing
# ----------------------------------------------------------------------------
def _lin(c):
    c = np.asarray(c, float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _v3(a):
    return "(" + ", ".join(f"{float(v):.6g}" for v in a) + ")"


def _arr3(a, fmt="{:.4f}"):
    a = np.asarray(a, float)
    f = f"({fmt}, {fmt}, {fmt})"
    return "[" + ", ".join(f.format(*r) for r in a) + "]"


def _arr2(a):
    return "[" + ", ".join(f"({r[0]:.4f}, {r[1]:.4f})" for r in np.asarray(a, float)) + "]"


def _arri(a):
    return "[" + ", ".join(str(int(v)) for v in np.asarray(a).ravel()) + "]"


class _Doc:
    def __init__(self):
        self.meshes = []
        self.mats = []
        self.tris = 0
        self.lo = np.array([np.inf] * 3)
        self.hi = np.array([-np.inf] * 3)

    def material(self, name, color_srgb, roughness=0.9, texture=None, tex_scale=1.0):
        lin = _lin(color_srgb)
        p = f"{ROOT}/Looks/{name}"
        s = [f'        def Material "{name}"', "        {",
             f"            token outputs:surface.connect = <{p}/Surface.outputs:surface>",
             '            def Shader "Surface"', "            {",
             '                uniform token info:id = "UsdPreviewSurface"']
        if texture:
            s.append(f"                color3f inputs:diffuseColor.connect = <{p}/Tex.outputs:rgb>")
        else:
            s.append(f"                color3f inputs:diffuseColor = {_v3(lin)}")
        s += [f"                float inputs:roughness = {roughness}",
              "                float inputs:metallic = 0",
              "                float inputs:opacity = 1",
              "                token outputs:surface", "            }"]
        if texture:
            k = float(tex_scale)
            s += ['            def Shader "Tex"', "            {",
                  '                uniform token info:id = "UsdUVTexture"',
                  f"                asset inputs:file = @./{texture}@",
                  f"                float2 inputs:st.connect = <{p}/Reader.outputs:result>",
                  '                token inputs:wrapS = "repeat"',
                  '                token inputs:wrapT = "repeat"',
                  '                token inputs:sourceColorSpace = "sRGB"',
                  f"                float4 inputs:scale = ({k:.3f}, {k:.3f}, {k:.3f}, 1)",
                  "                float3 outputs:rgb", "            }",
                  '            def Shader "Reader"', "            {",
                  '                uniform token info:id = "UsdPrimvarReader_float2"',
                  '                string inputs:varname = "st"',
                  "                float2 outputs:result", "            }"]
        s.append("        }")
        self.mats.append("\n".join(s))
        return p

    def mesh(self, group, name, pts, counts, idx, mat, color_srgb, st=None, up_normals=True,
             vcolors=None, double=False):
        pts = np.asarray(pts, float)
        assert np.isfinite(pts).all()
        self.tris += int(sum(c - 2 for c in counts))
        lo, hi = pts.min(0), pts.max(0)
        self.lo = np.minimum(self.lo, lo)
        self.hi = np.maximum(self.hi, hi)
        s = [f'            def Mesh "{name}" (', '                prepend apiSchemas = ["MaterialBindingAPI"]',
             "            )", "            {",
             f"                float3[] extent = [{_v3(lo)}, {_v3(hi)}]",
             f"                int[] faceVertexCounts = {_arri(counts)}",
             f"                int[] faceVertexIndices = {_arri(idx)}",
             f"                point3f[] points = {_arr3(pts)}"]
        if up_normals:
            s.append(f"                normal3f[] normals = {_arr3(np.tile([0.0, 0.0, 1.0], (len(pts), 1)), '{:.0f}')} ("
                     '\n                    interpolation = "vertex"\n                )')
        if st is not None:
            s.append(f"                texCoord2f[] primvars:st = {_arr2(st)} (\n"
                     '                    interpolation = "vertex"\n                )')
        if vcolors is not None:
            s.append(f"                color3f[] primvars:displayColor = {_arr3(vcolors)} (\n"
                     '                    interpolation = "vertex"\n                )')
        else:
            s.append(f"                color3f[] primvars:displayColor = [{_v3(_lin(color_srgb))}] (\n"
                     '                    interpolation = "constant"\n                )')
        s += [f"                uniform bool doubleSided = {1 if double else 0}",
              '                uniform token subdivisionScheme = "none"',
              f"                rel material:binding = <{mat}>", "            }"]
        self.meshes.append((group, "\n".join(s)))

    def text(self):
        groups = []
        for g, _ in self.meshes:
            if g not in groups:
                groups.append(g)
        out = ["#usda 1.0", "(", f'    defaultPrim = "{NAME}"', '    upAxis = "Z"', "    metersPerUnit = 1",
               '    doc = "Kazam estate ground: lawns, mowed work lawn, gravel, woods floor, mulch. Visual only."',
               ")", "", f'def Xform "{NAME}" (', '    kind = "component"', ")", "{",
               '    def Scope "Looks"', "    {"]
        out += self.mats
        out.append("    }")
        for g in groups:
            out += [f'    def Xform "{g}"', "    {"]
            out += [t for gg, t in self.meshes if gg == g]
            out.append("    }")
        out.append("}")
        return "\n".join(out) + "\n"


def _grid(xs, ys, z, keep=None):
    """Quad grid over sorted line coords; keep(cx, cy) -> bool filters cells."""
    nx, ny = len(xs), len(ys)
    X, Y = np.meshgrid(xs, ys)
    pts = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z)], 1)
    quads = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            cx, cy = (xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2
            if keep is None or keep(cx, cy, i, j):
                a = j * nx + i
                quads.append((a, a + 1, a + nx + 1, a + nx))
    return _compact(pts, quads)


def _compact(pts, faces):
    used = sorted({v for f in faces for v in f})
    remap = {v: k for k, v in enumerate(used)}
    return pts[used], [len(f) for f in faces], [remap[v] for f in faces for v in f]


def _poly_mesh(poly, z, subdiv=0.0):
    tris = _ear_clip(poly)
    pts = np.array([(p[0], p[1], z) for p in poly], float)
    return pts, [3] * len(tris), [v for t in tris for v in t]


# ----------------------------------------------------------------------------
# Build
# ----------------------------------------------------------------------------
def build(out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    est = _load_estate()
    rng = np.random.default_rng(20261211)

    gx0, gx1, gy0, gy1 = _bounds4(getattr(est, "GROUND", None), GROUND)
    wx0, wx1, wy0, wy1 = _bounds4(getattr(est, "WORK_LAWN", None) if est else None, WORK)

    # --- textures
    tex = {"lawn": 8.0, "woods": 6.0, "gravel": 2.0, "mulch": 2.0, "mowed": 1.5}
    lawn = tex_lawn(np.random.default_rng(11))
    mowed = tex_mowed(np.random.default_rng(15))[..., None]
    images = {
        "terrain_lawn.png": lawn,
        "terrain_lawn_b.png": lawn * np.array([0.88, 0.90, 0.86]),           # darker band, same pattern
        "terrain_woods.png": tex_woods(np.random.default_rng(12)),
        "terrain_gravel.png": tex_gravel(np.random.default_rng(13)),
        "terrain_mulch.png": tex_mulch(np.random.default_rng(14)),
        "terrain_mowed_light.png": mowed * np.array(MOWED_LIGHT, float),
        "terrain_mowed_dark.png": mowed * np.array(MOWED_DARK, float),
    }
    files = ["terrain.usda"]
    for fname, img in images.items():
        _write_png(out_dir / fname, img)
        files.append(fname)

    doc = _Doc()
    m_lawn_a = doc.material("LawnBandLight", (92, 140, 54), 0.92, "terrain_lawn.png")
    m_lawn_b = doc.material("LawnBandDark", (82, 128, 48), 0.92, "terrain_lawn_b.png")
    m_woods = doc.material("WoodsFloor", (80, 58, 38), 0.95, "terrain_woods.png", 1.0)
    m_gravel = doc.material("Gravel", (165, 155, 136), 0.85, "terrain_gravel.png", 1.0)
    m_mulch = doc.material("Mulch", (80, 50, 34), 0.95, "terrain_mulch.png", 1.0)
    m_work_l = doc.material("MowedLight", MOWED_LIGHT, 0.85, "terrain_mowed_light.png")
    m_work_d = doc.material("MowedDark", MOWED_DARK, 0.85, "terrain_mowed_dark.png")

    def st_of(pts, tile):
        return pts[:, :2] / tile

    # --- (1) general lawn with broad faint bands (5 m), hole for the work lawn
    band = 5.0
    xs = sorted(set(np.round(np.arange(gx0, gx1 + 1e-6, 1.0), 4)) | {round(wx0, 4), round(wx1, 4)})
    yb = np.arange(math.floor((gy0 - wy1) / band) * band + wy1, gy1 + band, band)
    ys = sorted(set(np.round(np.arange(gy0, gy1 + 1e-6, 1.0), 4)) | {round(wy0, 4), round(wy1, 4)}
                | {round(float(v), 4) for v in yb if gy0 < v < gy1})
    xs, ys = np.array(xs), np.array(ys)

    def in_work(cx, cy):
        return wx0 < cx < wx1 and wy0 < cy < wy1

    vn = _tile_noise(256, np.random.default_rng(5), 2.0, 12.0)
    for parity, mat, name in ((0, m_lawn_a, "LawnLight"), (1, m_lawn_b, "LawnDark")):
        def keep(cx, cy, i, j, parity=parity):
            return (not in_work(cx, cy)) and (int(math.floor((cy - wy1) / band)) % 2 == parity)
        pts, cnt, idx = _grid(xs, ys, Z_LAWN, keep)
        u = ((pts[:, 0] - gx0) / (gx1 - gx0) * 255).astype(int) % 256
        v = ((pts[:, 1] - gy0) / (gy1 - gy0) * 255).astype(int) % 256
        nz = vn[v, u][:, None]
        base = np.array([92, 140, 54] if parity == 0 else [82, 128, 48], float)
        vc = _lin(np.clip(base * (1 + 0.07 * nz), 0, 255))
        doc.mesh("Lawn", name, pts, cnt, idx, mat, base, st=st_of(pts, tex["lawn"]), vcolors=vc)

    # --- (2) work lawn: stripe bases + mowed blades
    sw_rng = np.random.default_rng(42)
    areas = [(wx1 - wx0) * (hi - lo) for hi, lo, _ in SWATHS]
    total = sum(areas)
    light_cols = [(124, 178, 68), (112, 168, 60), (138, 188, 80)]
    dark_cols = [(62, 110, 36), (72, 122, 42), (56, 98, 32)]
    mats_bl = {}
    for k, c in enumerate(light_cols):
        mats_bl[(True, k)] = (doc.material(f"BladeLight{k}", c, 0.7), c)
    for k, c in enumerate(dark_cols):
        mats_bl[(False, k)] = (doc.material(f"BladeDark{k}", c, 0.7), c)

    blade_count = 0
    for si, ((y_hi, y_lo, light), area, dirx) in enumerate(zip(SWATHS, areas, SWATH_DIR)):
        # base slab of the stripe
        bx = np.linspace(wx0, wx1, 13)
        by = np.array([y_lo, (y_lo + y_hi) / 2, y_hi])
        pts, cnt, idx = _grid(bx, by, Z_WORK)
        doc.mesh("WorkLawn", f"Stripe{si}", pts, cnt, idx, m_work_l if light else m_work_d,
                 MOWED_LIGHT if light else MOWED_DARK, st=st_of(pts, tex["mowed"]))
        # blades: jittered grid
        n = int(round(N_BLADES * area / total))
        aspect = (wx1 - wx0) / (y_hi - y_lo)
        ny_ = max(1, int(round(math.sqrt(n / aspect))))
        nx_ = max(1, int(round(n / ny_)))
        gxv = (np.arange(nx_) + sw_rng.random((ny_, nx_))) / nx_
        gyv = (np.arange(ny_)[:, None] + sw_rng.random((ny_, nx_))) / ny_
        px = wx0 + 0.004 + gxv.ravel() * (wx1 - wx0 - 0.008)
        py = y_lo + 0.004 + gyv.ravel() * (y_hi - y_lo - 0.008)
        m = len(px)
        L = sw_rng.uniform(0.022, 0.034, m)
        lean = np.radians(sw_rng.uniform(12, 38, m))
        lean_dir = np.where(sw_rng.random(m) < 0.8, 0.0, math.pi) + sw_rng.normal(0, 0.45, m)
        lean_dir += 0.0 if dirx > 0 else math.pi
        face = sw_rng.uniform(0, math.pi, m)
        w = sw_rng.uniform(0.0028, 0.0050, m)
        z0 = Z_WORK - 0.0015
        ztip = np.minimum(z0 + L * np.cos(lean), BLADE_TOP - 0.0003)
        hor = L * np.sin(lean)
        tipx = px + hor * np.cos(lean_dir)
        tipy = py + hor * np.sin(lean_dir)
        ox, oy = np.cos(face) * w / 2, np.sin(face) * w / 2
        shade = sw_rng.integers(0, 3, m)
        for k in range(3):
            sel = shade == k
            q = int(sel.sum())
            P = np.empty((q * 3, 3))
            P[0::3] = np.stack([px[sel] - ox[sel], py[sel] - oy[sel], np.full(q, z0)], 1)
            P[1::3] = np.stack([px[sel] + ox[sel], py[sel] + oy[sel], np.full(q, z0)], 1)
            P[2::3] = np.stack([tipx[sel], tipy[sel], ztip[sel]], 1)
            mat, col = mats_bl[(light, k)]
            doc.mesh("WorkLawnBlades", f"Blades{si}_{k}", P, [3] * q, np.arange(q * 3), mat, col,
                     up_normals=False, double=True)
            blade_count += q

    # --- (4) woods floor: +x side and behind the mansion, noisy boundaries
    wood_rng = np.random.default_rng(7)
    woods_x = WOODS_SIDE_X
    woods_back = WOODS_BACK_Y
    wf = getattr(est, "WOODS_FLOOR", None) if est else None
    custom_woods = []
    if wf is not None:
        for e in (wf if isinstance(wf, (list, tuple)) and wf and not _num(wf[0])
                  and not (len(wf[0]) == 2 and _num(wf[0][0])) else [wf]):
            p = _shape_to_poly(e)
            if isinstance(p, list):
                custom_woods.append(p)
    if custom_woods:
        # use the first region's min x as side boundary if it spans the +x side
        b = [(min(q[0] for q in p), max(q[0] for q in p), min(q[1] for q in p), max(q[1] for q in p))
             for p in custom_woods]
        side = [bb for bb in b if bb[1] >= gx1 - 1.0 and (bb[3] - bb[2]) > 20]
        back = [bb for bb in b if bb[3] >= gy1 - 1.0 and (bb[1] - bb[0]) > 20 and bb not in side]
        if side:
            woods_x = side[0][0]
        if back:
            woods_back = back[0][2]
    rows = np.arange(gy0, gy1 + 1e-6, 0.5)
    edge = woods_x + 0.9 + _smooth1d(rows, wood_rng, 1.6)
    edge = np.maximum(edge, woods_x)
    ncol = 44
    P = []
    for r, ye in zip(rows, edge):
        t = np.linspace(0, 1, ncol + 1) ** 1.3
        xx = ye + (gx1 - ye) * t
        for x in xx:
            P.append((x, r, Z_WOODS))
    P = np.array(P)
    faces = []
    for j in range(len(rows) - 1):
        for i in range(ncol):
            a = j * (ncol + 1) + i
            faces.append((a, a + 1, a + ncol + 2, a + ncol + 1))
    pts, cnt, idx = _compact(P, faces)
    doc.mesh("WoodsFloor", "SideWoods", pts, cnt, idx, m_woods, (80, 58, 38), st=st_of(pts, tex["woods"]))

    cols = np.arange(gx0, woods_x + 6.0 + 1e-6, 0.5)
    bedge = woods_back + 0.9 + _smooth1d(cols, wood_rng, 1.8)
    nrow = 30
    P = []
    for c, ye in zip(cols, bedge):
        t = np.linspace(0, 1, nrow + 1) ** 1.3
        for y in ye + (gy1 - ye) * t:
            P.append((c, y, Z_WOODS2))
    P = np.array(P)
    faces = []
    for i in range(len(cols) - 1):
        for j in range(nrow):
            a = i * (nrow + 1) + j
            faces.append((a, a + nrow + 1, a + nrow + 2, a + 1))
    pts, cnt, idx = _compact(P, faces)
    doc.mesh("WoodsFloor", "BackWoods", pts, cnt, idx, m_woods, (80, 58, 38), st=st_of(pts, tex["woods"]))

    # --- (3) gravel forecourt + terrace
    gravel = []
    for e in _entries(est, "FORECOURT", "TERRACE", "TERRACES", "GRAVEL", "DRIVE_GRAVEL"):
        p = _shape_to_poly(e)
        if isinstance(p, list):
            gravel.append(p)
        elif isinstance(p, tuple):
            gravel.append(_circle_poly(p[1], p[2], p[3], 40))
    if not gravel:
        gravel = [_rect_poly(*r) for r in FORECOURT_FALLBACK]
    for k, poly in enumerate(gravel):
        pts, cnt, idx = _poly_mesh(poly, Z_GRAVEL)
        doc.mesh("Gravel", f"Gravel{k}", pts, cnt, idx, m_gravel, (165, 155, 136), st=st_of(pts, tex["gravel"]))

    # --- (5) mulch: hedges / flower beds (z 0.020) and tree rings (z 0.024)
    bed_rng = np.random.default_rng(99)
    beds, rings = [], []
    for e in _entries(est, "HEDGES", "FLOWER_BEDS", "BEDS", "BUSHES", "SHRUBS", "MULCH_BEDS"):
        p = _shape_to_poly(e, default_r=0.6, pad=0.25)
        if isinstance(p, list):
            beds.append(p)
        elif isinstance(p, tuple):
            beds.append(_circle_poly(p[1], p[2], p[3], 20, bed_rng, 0.12))
    for e in _entries(est, "TREES", "TREE_POSITIONS"):
        p = _shape_to_poly(e, default_r=1.0)
        if isinstance(p, tuple):
            cx, cy, r = p[1], p[2], p[3]
            if cx > woods_x + 1.0 or cy > woods_back + 1.0:
                continue                     # trees in the woods already stand on the woods floor
            rr = min(max(0.55 * r, 0.8), 2.2)
            rings.append(_circle_poly(cx, cy, rr, 24, bed_rng, 0.10))
        elif isinstance(p, list):
            rings.append(p)
    for k, poly in enumerate(beds):
        pts, cnt, idx = _poly_mesh(poly, Z_BED)
        if cnt:
            doc.mesh("Mulch", f"Bed{k}", pts, cnt, idx, m_mulch, (80, 50, 34), st=st_of(pts, tex["mulch"]))
    for k, poly in enumerate(rings):
        pts, cnt, idx = _poly_mesh(poly, Z_RING)
        if cnt:
            doc.mesh("Mulch", f"TreeRing{k}", pts, cnt, idx, m_mulch, (80, 50, 34), st=st_of(pts, tex["mulch"]))

    text = doc.text()
    (out_dir / "terrain.usda").write_text(text)
    bbox = [[round(float(v), 4) for v in doc.lo], [round(float(v), 4) for v in doc.hi]]
    return {
        "files": files,
        "bbox": {"terrain.usda": bbox},
        "triangles": {"terrain.usda": doc.tris},
        "root_prim": "/terrain",
        "placement": "static, world origin, identity transform; visual only (no colliders)",
        "blades": blade_count,
        "used_estate_py": est is not None,
        "layers_z": {"lawn": Z_LAWN, "work_lawn": Z_WORK, "blade_top_max": BLADE_TOP, "woods_side": Z_WOODS,
                     "woods_back": Z_WOODS2, "gravel": Z_GRAVEL, "beds": Z_BED, "tree_rings": Z_RING},
        "counts": {"gravel": len(gravel), "beds": len(beds), "tree_rings": len(rings)},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(REPO / "build" / "estate-assets"))
    a = ap.parse_args()
    import json
    print(json.dumps(build(Path(a.out)), indent=1))
