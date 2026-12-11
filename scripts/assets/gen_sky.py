"""Sky, horizon and lights for the Kazam estate (sky.usda).

Referenced by estate.usda at the world origin. Contents of /sky:
  dome         a 400 m inward-facing hemisphere (plus a short skirt below the
               horizon) with an emissive lat-long sky texture: warm pale
               horizon, mid-blue zenith, soft procedural cumulus, sun glow.
               primvars:doNotCastShadows = true so the sun and the dome light
               shine through it.
  horizon/     three rings that close the horizon: far hazy ridges (r ~235 m),
               mid hills (r ~195 m) and a tree-line with rounded crowns
               (r ~160 m), 8..25 m high, hazy blue-green.
  far_ground   a meadow disc at z = -0.12 out to r = 420 m so there is never a
               void between the estate terrain and the hills. It sits under
               the estate terrain; deactivate /sky/far_ground if unwanted.
  lights/sun       UsdLux DistantLight, warm white, angle 1.0, intensity 3000,
                   from the south-west (azimuth 225 deg) at 45 deg elevation,
                   so the mansion front (facing -y) is lit and shadows fall
                   toward +x and +y.
  lights/skylight  UsdLux DomeLight, pale blue, intensity 600.

Units metres, Z up. Standard library plus numpy. Deterministic.
Run: uv run --with numpy python scripts/assets/gen_sky.py [--out DIR]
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

NAME = "sky"

# ---- layout ----
DOME_R = 400.0
DOME_SKIRT_DEG = -6.0            # the dome continues a little below the horizon
DOME_AZ = 96
DOME_EL = 28
SUN_AZ_DEG = 225.0              # direction TO the sun, measured from +x toward +y (south-west)
SUN_EL_DEG = 45.0
GROUND_Z = -0.12
GROUND_R = 420.0

SKY_TEX = "sky_dome.png"
GROUND_TEX = "sky_ground.png"
BAND_TEX = {"far": "sky_hills_far.png", "mid": "sky_hills_mid.png", "trees": "sky_treeline.png"}


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------
def srgb_to_linear(c):
    c = np.asarray(c, dtype=float)
    if c.max() > 1.0:
        c = c / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def write_png(path: Path, rgb: np.ndarray) -> None:
    """rgb: float array HxWx3 in 0..1 (sRGB-encoded values)."""
    img = (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9))
    png += chunk(b"IEND", b"")
    path.write_bytes(png)


def _hash(xi, yi, seed):
    h = (xi.astype(np.int64) * 374761393 + yi.astype(np.int64) * 668265263 + seed * 144665) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF).astype(np.float64) / float(0xFFFFFF)


def vnoise(x, y, seed=0, period=None):
    """Value noise in 0..1. With period=(px, py) the lattice wraps (tileable)."""
    x0 = np.floor(x)
    y0 = np.floor(y)
    fx = x - x0
    fy = y - y0
    x0 = x0.astype(np.int64)
    y0 = y0.astype(np.int64)
    x1 = x0 + 1
    y1 = y0 + 1
    if period is not None:
        px, py = period
        x0, x1 = x0 % px, x1 % px
        y0, y1 = y0 % py, y1 % py
    sx = fx * fx * (3 - 2 * fx)
    sy = fy * fy * (3 - 2 * fy)
    a = _hash(x0, y0, seed)
    b = _hash(x1, y0, seed)
    c = _hash(x0, y1, seed)
    d = _hash(x1, y1, seed)
    return (a + (b - a) * sx) * (1 - sy) + (c + (d - c) * sx) * sy


def fbm(x, y, octaves=5, seed=0, period=None, gain=0.5, lac=2.0):
    total = np.zeros_like(x, dtype=float)
    amp = 1.0
    norm = 0.0
    f = 1.0
    for o in range(octaves):
        per = None if period is None else (int(period[0] * f), int(period[1] * f))
        total += amp * vnoise(x * f, y * f, seed + 17 * o, per)
        norm += amp
        amp *= gain
        f *= lac
    return total / norm


def ring_noise(az, freq, seed, octaves=4):
    """Seamless noise around the circle (az in radians), 0..1."""
    return fbm(freq * np.cos(az) + 50.0, freq * np.sin(az) + 50.0, octaves, seed)


# ----------------------------------------------------------------------------
# textures
# ----------------------------------------------------------------------------
def sun_dir():
    a = math.radians(SUN_AZ_DEG)
    e = math.radians(SUN_EL_DEG)
    return np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])


def sky_color(az, el_deg):
    """sRGB 0..1 sky colour for directions (az radians, el degrees), arrays."""
    el = np.radians(el_deg)
    d = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=-1)
    x = np.clip(el_deg, 0.0, 90.0) / 90.0
    horizon = np.array([236, 229, 212]) / 255.0
    low = np.array([196, 214, 232]) / 255.0
    zenith = np.array([78, 132, 204]) / 255.0
    t1 = smoothstep(0.0, 0.16, x)[..., None]
    t2 = (smoothstep(0.06, 1.0, x) ** 0.75)[..., None]
    col = horizon * (1 - t1) + low * t1
    col = col * (1 - t2) + zenith * t2
    below = np.array([206, 207, 198]) / 255.0
    bt = smoothstep(0.0, -4.0, el_deg)[..., None]
    col = col * (1 - bt) + below * bt

    # clouds on a flat layer, projected (natural perspective toward the horizon)
    dz = np.maximum(d[..., 2], 0.0) + 0.10
    px = d[..., 0] / dz * 1.6 + 7.3
    py = d[..., 1] / dz * 1.6 + 3.1
    n = fbm(px, py, 6, seed=11)
    warp = fbm(px * 0.5 + 9.0, py * 0.5 + 2.0, 3, seed=29)
    n = 0.75 * n + 0.25 * warp
    fade = smoothstep(1.5, 16.0, el_deg) * (1.0 - 0.35 * smoothstep(60.0, 90.0, el_deg))
    cov = smoothstep(0.50, 0.72, n) * fade
    s = sun_dir()
    n_sun = fbm(px + s[0] * 0.12, py + s[1] * 0.12, 6, seed=11) * 0.75 + 0.25 * warp
    light = np.clip(0.62 + (n - n_sun) * 6.0, 0.0, 1.0)[..., None]
    shadow_c = np.array([186, 196, 212]) / 255.0
    lit_c = np.array([255, 253, 247]) / 255.0
    cloud = shadow_c * (1 - light) + lit_c * light
    col = col * (1 - 0.92 * cov[..., None]) + cloud * (0.92 * cov[..., None])
    # thin haze band hugging the horizon
    haze = (smoothstep(7.0, 0.0, np.abs(el_deg)) * 0.45)[..., None]
    col = col * (1 - haze) + horizon * haze

    # sun glow and disc
    ang = np.arccos(np.clip(d @ s, -1.0, 1.0))
    glow = 0.30 * np.exp(-(ang / 0.38) ** 2) + 0.18 * np.exp(-(ang / 0.07) ** 2)
    disc = smoothstep(0.0125, 0.0085, ang)
    warm = np.array([255, 241, 214]) / 255.0
    col = col + warm * glow[..., None]
    col = col * (1 - disc[..., None]) + np.array([1.0, 0.99, 0.95]) * disc[..., None]
    return np.clip(col, 0.0, 1.0)


def make_sky_texture(w=2048, h=640):
    u = (np.arange(w) + 0.5) / w
    v = 1.0 - (np.arange(h) + 0.5) / h            # row 0 = top of image = t 1 = zenith
    az = u[None, :] * 2 * math.pi * np.ones((h, 1))
    el = (DOME_SKIRT_DEG + v[:, None] * (90.0 - DOME_SKIRT_DEG)) * np.ones((1, w))
    return sky_color(az, el)


def make_ground_texture(n=512):
    y, x = np.mgrid[0:n, 0:n].astype(float) / n
    big = fbm(x * 4, y * 4, 4, seed=101, period=(4, 4))
    mid = fbm(x * 16, y * 16, 3, seed=131, period=(16, 16))
    fine = fbm(x * 96, y * 96, 2, seed=151, period=(96, 96))
    c_a = np.array([88, 122, 58]) / 255.0       # lush
    c_b = np.array([128, 140, 72]) / 255.0      # drier
    c_c = np.array([70, 100, 52]) / 255.0       # dark patches
    t = smoothstep(0.35, 0.7, big)[..., None]
    col = c_a * (1 - t) + c_b * t
    dark = smoothstep(0.55, 0.75, mid)[..., None] * 0.5
    col = col * (1 - dark) + c_c * dark
    col *= (0.88 + 0.24 * fine)[..., None]
    return np.clip(col, 0, 1)


def make_band_texture(kind, w=512, h=128):
    y, x = np.mgrid[0:h, 0:w].astype(float)
    u = x / w
    v = 1.0 - y / h                               # 0 = bottom of the band, 1 = crest
    if kind == "trees":
        n = fbm(u * 64, v * 16, 4, seed=201, period=(64, 1 << 30))
        blob = smoothstep(0.35, 0.75, fbm(u * 24, v * 6, 3, seed=211, period=(24, 1 << 30)))
        base = np.array([58, 86, 70]) / 255.0
        lite = np.array([92, 118, 84]) / 255.0
        dark = np.array([40, 62, 54]) / 255.0
        col = base[None, None] * (1 - blob[..., None]) + lite * blob[..., None]
        col = col * (0.8 + 0.4 * n[..., None])
        sh = (1 - smoothstep(0.0, 0.55, v))[..., None] * 0.55   # dark understorey at the base
        col = col * (1 - sh) + dark * sh
        haze = np.array([150, 170, 172]) / 255.0
        hz = 0.22
    elif kind == "mid":
        n = fbm(u * 48, v * 8, 4, seed=301, period=(48, 1 << 30))
        base = np.array([104, 132, 112]) / 255.0
        lite = np.array([126, 150, 120]) / 255.0
        t = smoothstep(0.3, 0.7, fbm(u * 12, v * 3, 3, seed=311, period=(12, 1 << 30)))[..., None]
        col = base * (1 - t) + lite * t
        col = col * (0.88 + 0.24 * n[..., None])
        haze = np.array([168, 186, 192]) / 255.0
        hz = 0.38
    else:
        n = fbm(u * 32, v * 6, 3, seed=401, period=(32, 1 << 30))
        base = np.array([142, 164, 176]) / 255.0
        lite = np.array([160, 178, 188]) / 255.0
        t = smoothstep(0.3, 0.7, n)[..., None]
        col = base * (1 - t) + lite * t
        haze = np.array([196, 206, 212]) / 255.0
        hz = 0.30
    tv = (hz * (0.6 + 0.4 * v))[..., None]       # hazier toward the crest
    col = col * (1 - tv) + haze * tv
    return np.clip(col, 0, 1)


# ----------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------
class MeshData:
    def __init__(self):
        self.points = []
        self.normals = []
        self.st = []
        self.colors = []
        self.counts = []
        self.indices = []

    def tri_count(self):
        return sum(c - 2 for c in self.counts)


def _orient_faces(pts, faces, want):
    """Flip any face whose geometric normal disagrees with want(centroid) (a vector)."""
    out = []
    for f in faces:
        a, b, c = pts[f[0]], pts[f[1]], pts[f[2]]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-12 and len(f) == 4:
            n = np.cross(c - a, pts[f[3]] - a)
        cen = pts[list(f)].mean(axis=0)
        if np.dot(n, want(cen)) < 0:
            f = f[::-1]
        out.append(f)
    return out


def build_dome():
    m = MeshData()
    cols = DOME_AZ + 1
    els = np.linspace(DOME_SKIRT_DEG, 87.0, DOME_EL + 1)
    pts, st = [], []
    for e in els:
        er = math.radians(e)
        for j in range(cols):
            a = 2 * math.pi * j / DOME_AZ
            pts.append([DOME_R * math.cos(er) * math.cos(a), DOME_R * math.cos(er) * math.sin(a), DOME_R * math.sin(er)])
            st.append([j / DOME_AZ, (e - DOME_SKIRT_DEG) / (90.0 - DOME_SKIRT_DEG)])
    pole0 = len(pts)
    for j in range(DOME_AZ):
        pts.append([0.0, 0.0, DOME_R])
        st.append([(j + 0.5) / DOME_AZ, 1.0])
    pts = np.array(pts)
    faces = []
    for k in range(DOME_EL):
        for j in range(DOME_AZ):
            a = k * cols + j
            faces.append((a, a + 1, a + cols + 1, a + cols))
    top = DOME_EL * cols
    for j in range(DOME_AZ):
        faces.append((top + j, top + j + 1, pole0 + j))
    faces = _orient_faces(pts, faces, lambda c: -c)          # face the centre
    m.points = pts
    m.normals = -pts / np.linalg.norm(pts, axis=1, keepdims=True)
    m.st = np.array(st)
    az = np.array(st)[:, 0] * 2 * math.pi
    el = DOME_SKIRT_DEG + np.array(st)[:, 1] * (90.0 - DOME_SKIRT_DEG)
    m.colors = srgb_to_linear(sky_color(az, el))
    m.counts = [len(f) for f in faces]
    m.indices = [i for f in faces for i in f]
    return m


def build_band(kind, n_az, r_mid, depth, height_fn, seed, u_repeat, base_z=-2.0, rows=6):
    """A ring of hills: for each azimuth a radial cross-section from the front
    foot (r_mid - depth/2) over the crest to the back (r_mid + depth/2)."""
    m = MeshData()
    cols = n_az + 1
    az = np.linspace(0, 2 * math.pi, cols)
    h = height_fn(az)
    rj = r_mid + (ring_noise(az, 3.0, seed + 5) - 0.5) * depth * 0.6
    t = np.linspace(0.0, 1.0, rows)
    # profile: steep-ish front rising to a rounded crest at t = 0.7, short back slope
    prof = np.where(t <= 0.7, np.sin(np.clip(t / 0.7, 0, 1) * math.pi / 2) ** 1.4, np.clip(np.cos((t - 0.7) / 0.3 * math.pi / 2), 0.0, None) ** 0.7)
    prof[0] = 0.0
    pts, st = [], []
    for i in range(rows):
        r = rj - depth / 2 + t[i] * depth
        z = base_z + (h - base_z) * prof[i]
        if i == rows - 1:
            z = np.full_like(h, base_z)
        for j in range(cols):
            pts.append([r[j] * math.cos(az[j]), r[j] * math.sin(az[j]), z[j]])
            frac = (z[j] - base_z) / max(h[j] - base_z, 1e-6)
            st.append([u_repeat * j / n_az, float(np.clip(frac, 0.0, 1.0))])
    pts = np.array(pts)
    faces = []
    for i in range(rows - 1):
        for j in range(n_az):
            a = i * cols + j
            faces.append((a, a + 1, a + cols + 1, a + cols))

    def want(c):  # front faces look toward the centre and up
        rr = np.array([c[0], c[1], 0.0])
        return -rr / (np.linalg.norm(rr) + 1e-9) + np.array([0, 0, 0.3])

    faces = _orient_faces(pts, faces, want)
    m.points = pts
    m.normals = _vertex_normals(pts, faces)
    m.st = np.array(st)
    tex = make_band_texture(kind, 64, 16)
    sti = np.array(st)
    ui = ((sti[:, 0] % 1.0) * 63).astype(int)
    vi = ((1 - sti[:, 1]) * 15).astype(int)
    m.colors = srgb_to_linear(tex[vi, ui])
    m.counts = [len(f) for f in faces]
    m.indices = [i for f in faces for i in f]
    return m


def build_ground():
    m = MeshData()
    radii = np.array([0.0, 30, 60, 85, 110, 135, 160, 190, 225, 265, 310, 360, GROUND_R])
    n_az = 96
    cols = n_az + 1
    az = np.linspace(0, 2 * math.pi, cols)
    pts, st = [], []
    for r in radii:
        lift = smoothstep(60.0, 150.0, r)
        und = (ring_noise(az, 2.5 + r / 80.0, 77 + int(r)) - 0.5) * 2.4 + 1.2
        z = GROUND_Z + lift * und
        for j in range(cols):
            x, y = r * math.cos(az[j]), r * math.sin(az[j])
            pts.append([x, y, z[j]])
            st.append([x / 48.0, y / 48.0])
    pts = np.array(pts)
    faces = []
    for i in range(len(radii) - 1):
        for j in range(n_az):
            a = i * cols + j
            if i == 0:
                faces.append((a, a + cols + 1, a + cols))
            else:
                faces.append((a, a + 1, a + cols + 1, a + cols))
    faces = _orient_faces(pts, faces, lambda c: np.array([0.0, 0.0, 1.0]))
    m.points = pts
    m.normals = _vertex_normals(pts, faces)
    m.st = np.array(st)
    m.colors = np.tile(srgb_to_linear([96, 126, 62]), (len(pts), 1))
    m.counts = [len(f) for f in faces]
    m.indices = [i for f in faces for i in f]
    return m


def _vertex_normals(pts, faces):
    acc = np.zeros_like(pts)
    for f in faces:
        a, b, c = pts[f[0]], pts[f[1]], pts[f[2]]
        n = np.cross(b - a, c - a)
        for i in f:
            acc[i] += n
    ln = np.linalg.norm(acc, axis=1, keepdims=True)
    ln[ln < 1e-12] = 1.0
    out = acc / ln
    out[np.linalg.norm(acc, axis=1) < 1e-12] = [0, 0, 1]
    return out


def height_far(az):
    return 12.0 + 13.0 * smoothstep(0.25, 0.8, ring_noise(az, 2.2, 501, 5))


def height_mid(az):
    return 9.0 + 9.0 * smoothstep(0.2, 0.85, ring_noise(az, 3.5, 601, 5))


def height_trees(az):
    rng = np.random.default_rng(701)
    base = 7.5 + 3.0 * ring_noise(az, 6.0, 711, 3)
    top = base.copy()
    n = 170
    centers = np.sort(rng.uniform(0, 2 * math.pi, n))
    for c in centers:
        w = rng.uniform(0.018, 0.04)              # crown half-width in radians (3..6.4 m at 160 m)
        ch = rng.uniform(2.5, 6.5)
        d = np.angle(np.exp(1j * (az - c)))
        x = np.clip(1 - (d / w) ** 2, 0, None)
        crown = base + ch * np.sqrt(x) * (x > 0) + (x > 0) * rng.uniform(0.0, 1.5)
        top = np.maximum(top, np.where(x > 0, crown, top))
    return np.clip(top, 8.0, 18.0)


# ----------------------------------------------------------------------------
# USDA writing
# ----------------------------------------------------------------------------
def _fmt_vecs(arr, prec):
    f = "%." + str(prec) + "f"
    return ", ".join("(" + ", ".join(f % v for v in row) + ")" for row in arr)


def _fmt_ints(arr):
    return ", ".join(str(int(i)) for i in arr)


def _lin(c):
    v = srgb_to_linear(c)
    return "(%.4f, %.4f, %.4f)" % tuple(v)


def mesh_usda(name, m: MeshData, material, indent, extra=""):
    p = indent
    pts = np.asarray(m.points)
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    return f'''{p}def Mesh "{name}" (
{p}    prepend apiSchemas = ["MaterialBindingAPI"]
{p})
{p}{{
{p}    float3[] extent = [{_fmt_vecs([lo, hi], 3)}]
{p}    int[] faceVertexCounts = [{_fmt_ints(m.counts)}]
{p}    int[] faceVertexIndices = [{_fmt_ints(m.indices)}]
{p}    point3f[] points = [{_fmt_vecs(pts, 3)}]
{p}    normal3f[] normals = [{_fmt_vecs(m.normals, 4)}] (
{p}        interpolation = "vertex"
{p}    )
{p}    texCoord2f[] primvars:st = [{_fmt_vecs(m.st, 5)}] (
{p}        interpolation = "vertex"
{p}    )
{p}    color3f[] primvars:displayColor = [{_fmt_vecs(m.colors, 4)}] (
{p}        interpolation = "vertex"
{p}    )
{p}    uniform token subdivisionScheme = "none"
{p}    uniform token orientation = "rightHanded"
{extra}{p}    rel material:binding = </sky/Looks/{material}>
{p}}}
'''


def textured_material(name, tex, *, emissive=False, roughness=0.95, wrap_t="clamp"):
    """UsdPreviewSurface with a texture on diffuse (or on emissive with black
    diffuse). For the emissive sky an extra OmniPBR MDL output is authored so
    that RTX uses an emission level that matches the light intensities."""
    p = "        "
    if emissive:
        surf_inputs = f'''{p}        color3f inputs:diffuseColor = (0, 0, 0)
{p}        color3f inputs:emissiveColor.connect = </sky/Looks/{name}/Tex.outputs:rgb>
{p}        int inputs:useSpecularWorkflow = 1
{p}        color3f inputs:specularColor = (0, 0, 0)
'''
    else:
        surf_inputs = f'''{p}        color3f inputs:diffuseColor.connect = </sky/Looks/{name}/Tex.outputs:rgb>
'''
    mdl = ""
    mdl_out = ""
    return f'''{p}def Material "{name}"
{p}{{
{p}    token outputs:surface.connect = </sky/Looks/{name}/Surface.outputs:surface>
{mdl_out}{p}    def Shader "Surface"
{p}    {{
{p}        uniform token info:id = "UsdPreviewSurface"
{surf_inputs}{p}        float inputs:roughness = {roughness}
{p}        float inputs:metallic = 0
{p}        float inputs:opacity = 1
{p}        token outputs:surface
{p}    }}
{p}    def Shader "Tex"
{p}    {{
{p}        uniform token info:id = "UsdUVTexture"
{p}        asset inputs:file = @./{tex}@
{p}        token inputs:sourceColorSpace = "sRGB"
{p}        token inputs:wrapS = "repeat"
{p}        token inputs:wrapT = "{wrap_t}"
{p}        float2 inputs:st.connect = </sky/Looks/{name}/St.outputs:result>
{p}        float3 outputs:rgb
{p}    }}
{p}    def Shader "St"
{p}    {{
{p}        uniform token info:id = "UsdPrimvarReader_float2"
{p}        string inputs:varname = "st"
{p}        float2 outputs:result
{p}    }}
{mdl}{p}}}
'''


RTX_EMISSIVE_NITS = 2400   # sky luminance in RTX: at 1000 the sky rendered a heavy grey-blue beside the sunlit lawn


def rtx_layer_usda() -> str:
    """sky_rtx.usda: references sky.usda and adds an OmniPBR MDL surface to the
    sky material, so Omniverse RTX renders the dome at a calibrated emission
    (emissive_intensity in nits) instead of relying on how it scales
    UsdPreviewSurface emissiveColor. usdchecker on a machine without the MDL
    library reports OmniPBR.mdl as unresolvable; Isaac Sim ships it."""
    return f'''#usda 1.0
(
    defaultPrim = "sky_rtx"
    metersPerUnit = 1
    upAxis = "Z"
    doc = "sky.usda plus an OmniPBR emissive surface for the sky dome (Omniverse RTX)"
)

def Xform "sky_rtx" (
    kind = "component"
    prepend references = @./sky.usda@
)
{{
    over "Looks"
    {{
        over "SkyMat"
        {{
            token outputs:mdl:surface.connect = </sky_rtx/Looks/SkyMat/OmniPBR.outputs:out>

            def Shader "OmniPBR"
            {{
                uniform token info:implementationSource = "sourceAsset"
                uniform asset info:mdl:sourceAsset = @OmniPBR.mdl@
                uniform token info:mdl:sourceAsset:subIdentifier = "OmniPBR"
                color3f inputs:diffuse_color_constant = (0, 0, 0)
                float inputs:reflection_roughness_constant = 1
                float inputs:specular_level = 0
                float inputs:metallic_constant = 0
                bool inputs:enable_emission = 1
                color3f inputs:emissive_color = (1, 1, 1)
                asset inputs:emissive_color_texture = @./{SKY_TEX}@
                float inputs:emissive_intensity = {RTX_EMISSIVE_NITS}
                token outputs:out
            }}
        }}
    }}
}}
'''


def quat_z_to(v):
    """Quaternion (w, x, y, z) rotating +Z onto unit vector v."""
    z = np.array([0.0, 0.0, 1.0])
    v = v / np.linalg.norm(v)
    axis = np.cross(z, v)
    s = np.linalg.norm(axis)
    c = float(np.dot(z, v))
    if s < 1e-9:
        return (1.0, 0.0, 0.0, 0.0) if c > 0 else (0.0, 1.0, 0.0, 0.0)
    axis /= s
    th = math.atan2(s, c)
    return (math.cos(th / 2), *(axis * math.sin(th / 2)))


def lights_usda():
    p = "        "
    # A DistantLight shines along its local -Z, so point local +Z at the sun.
    q = quat_z_to(sun_dir())
    sun_c = "(1.0, 0.94, 0.84)"
    sky_c = "(0.72, 0.83, 1.0)"
    return f'''    def Xform "lights"
    {{
{p}def DistantLight "sun" (
{p}    prepend apiSchemas = ["ShadowAPI"]
{p})
{p}{{
{p}    float intensity = 3000
{p}    float inputs:intensity = 3000
{p}    color3f color = {sun_c}
{p}    color3f inputs:color = {sun_c}
{p}    float angle = 1.0
{p}    float inputs:angle = 1.0
{p}    float exposure = 0
{p}    float inputs:exposure = 0
{p}    bool inputs:shadow:enable = 1
{p}    quatf xformOp:orient = ({q[0]:.6f}, {q[1]:.6f}, {q[2]:.6f}, {q[3]:.6f})
{p}    uniform token[] xformOpOrder = ["xformOp:orient"]
{p}}}

{p}def DomeLight "skylight"
{p}{{
{p}    float intensity = 600
{p}    float inputs:intensity = 600
{p}    color3f color = {sky_c}
{p}    color3f inputs:color = {sky_c}
{p}    float exposure = 0
{p}    float inputs:exposure = 0
{p}    token texture:format = "automatic"
{p}    token inputs:texture:format = "automatic"
{p}}}
    }}
'''


def build(out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    write_png(out_dir / SKY_TEX, make_sky_texture())
    write_png(out_dir / GROUND_TEX, make_ground_texture())
    for kind, fn in BAND_TEX.items():
        write_png(out_dir / fn, make_band_texture(kind))

    dome = build_dome()
    far = build_band("far", 240, 238.0, 40.0, height_far, 510, 10)
    mid = build_band("mid", 360, 196.0, 34.0, height_mid, 610, 18)
    trees = build_band("trees", 720, 160.0, 18.0, height_trees, 710, 36, rows=5)
    ground = build_ground()

    no_shadow = '                bool primvars:doNotCastShadows = true\n                uniform bool doubleSided = true\n'
    materials = "".join([
        textured_material("SkyMat", SKY_TEX, emissive=True, roughness=1.0),
        textured_material("HillsFarMat", BAND_TEX["far"]),
        textured_material("HillsMidMat", BAND_TEX["mid"]),
        textured_material("TreelineMat", BAND_TEX["trees"]),
        textured_material("GroundMat", GROUND_TEX, wrap_t="repeat"),
    ])
    body = [
        "#usda 1.0\n(\n",
        '    defaultPrim = "sky"\n    metersPerUnit = 1\n    upAxis = "Z"\n',
        '    doc = "Kazam estate sky dome, horizon hills, far ground and lights (gen_sky.py)"\n)\n\n',
        'def Xform "sky" (\n    kind = "component"\n)\n{\n',
        '    def Scope "Looks"\n    {\n', materials, "    }\n\n",
        mesh_usda("dome", dome, "SkyMat", "    ", extra=no_shadow.replace("                ", "        ")),
        "\n",
        '    def Xform "horizon"\n    {\n',
        mesh_usda("hills_far", far, "HillsFarMat", "        "),
        mesh_usda("hills_mid", mid, "HillsMidMat", "        "),
        mesh_usda("treeline", trees, "TreelineMat", "        "),
        "    }\n\n",
        mesh_usda("far_ground", ground, "GroundMat", "    "),
        "\n",
        lights_usda(),
        "}\n",
    ]
    usda = out_dir / f"{NAME}.usda"
    usda.write_text("".join(body))
    rtx = out_dir / f"{NAME}_rtx.usda"
    rtx.write_text(rtx_layer_usda())

    allpts = np.vstack([dome.points, far.points, mid.points, trees.points, ground.points])
    tris = dome.tri_count() + far.tri_count() + mid.tri_count() + trees.tri_count() + ground.tri_count()
    files = [usda.name, rtx.name, SKY_TEX, GROUND_TEX, *BAND_TEX.values()]
    return {
        "files": files,
        "bbox": {
            usda.name: [allpts.min(axis=0).round(3).tolist(), allpts.max(axis=0).round(3).tolist()],
            rtx.name: [allpts.min(axis=0).round(3).tolist(), allpts.max(axis=0).round(3).tolist()],
        },
        "triangles": {usda.name: int(tris), rtx.name: int(tris)},
        "parts": {
            "dome": dome.tri_count(), "hills_far": far.tri_count(), "hills_mid": mid.tri_count(),
            "treeline": trees.tri_count(), "far_ground": ground.tri_count(),
        },
        "root_prim": "/sky",
        "lights": ["/sky/lights/sun", "/sky/lights/skylight"],
        "notes": "place at the world origin, unrotated; set the world's lighting.lights to [] so Isaac's default lights are off",
    }


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=repo / "build" / "estate-assets")
    args = ap.parse_args()
    print(json.dumps(build(args.out), indent=2))
    sys.exit(0)
