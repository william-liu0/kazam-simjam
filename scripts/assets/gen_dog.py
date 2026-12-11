#!/usr/bin/env python3
"""Generate dog.usda: a friendly cartoon golden retriever for the Kazam estate.

The dog stands facing +x with its tail up: a rounded, slightly pear-shaped
body, a big round head with a cream muzzle, floppy darker ears, glossy eyes
with highlights, a dark nose, a pink tongue hanging out, four tapered legs
with cream paws, a feathery tail and a red collar with a gold tag. About
0.73 m from tail to nose and 0.50 m tall at the top of the head.

Origin: on the ground (z = 0) at the centre of the dog's footprint. Root prim
/dog is a KINEMATIC rigid body (the mission teleports it with set_prop_pose)
with one Cube collider child (purpose guide) 0.75 x 0.28 x 0.50 centred at
z = 0.25. The visual meshes carry no colliders.

Standard library plus numpy; writes plain USDA with private helpers (the
shared usdlib was not available when this generator was written).
Run: uv run --with numpy python scripts/assets/gen_dog.py [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

NAME = "dog"
HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
DEFAULT_OUT = REPO / "build" / "estate-assets"

COLLIDER_SIZE = (0.75, 0.28, 0.50)
COLLIDER_CENTER_Z = 0.25
MASS_KG = 25.0

# ---------------------------------------------------------------- materials
# name: (sRGB diffuse, roughness, metallic)
MATERIALS = {
    "Fur": ((0.86, 0.62, 0.32), 0.85, 0.0),
    "FurHead": ((0.89, 0.66, 0.36), 0.85, 0.0),
    "FurDark": ((0.74, 0.47, 0.21), 0.85, 0.0),
    "Cream": ((0.97, 0.88, 0.68), 0.85, 0.0),
    "Nose": ((0.07, 0.05, 0.05), 0.30, 0.0),
    "Pupil": ((0.04, 0.03, 0.03), 0.12, 0.0),
    "EyeWhite": ((0.98, 0.98, 0.96), 0.20, 0.0),
    "Mouth": ((0.36, 0.12, 0.12), 0.50, 0.0),
    "Tongue": ((0.94, 0.45, 0.53), 0.35, 0.0),
    "Collar": ((0.82, 0.10, 0.10), 0.50, 0.0),
    "Tag": ((0.96, 0.76, 0.26), 0.35, 0.6),
}


def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


# ---------------------------------------------------------------- math
def rot_xyz(rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> np.ndarray:
    """Rotation matrix (degrees), applied about x, then y, then z."""
    ax, ay, az = (math.radians(v) for v in (rx, ry, rz))
    cx, sx, cy, sy, cz, sz = (math.cos(ax), math.sin(ax), math.cos(ay),
                              math.sin(ay), math.cos(az), math.sin(az))
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return mz @ my @ mx


def align_z(v) -> np.ndarray:
    """Rotation matrix taking +z onto the direction v."""
    v = np.asarray(v, float)
    v = v / np.linalg.norm(v)
    z = np.array([0.0, 0.0, 1.0])
    c = float(np.dot(z, v))
    if c > 1 - 1e-9:
        return np.eye(3)
    if c < -1 + 1e-9:
        return np.diag([1.0, -1.0, -1.0])
    k = np.cross(z, v)
    s = np.linalg.norm(k)
    k = k / s
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * kx + (1 - c) * (kx @ kx)


def smooth_noise(u: np.ndarray, seed: int, octaves: int = 5, freq: float = 3.0) -> np.ndarray:
    """Deterministic smooth scalar noise in [-1, 1] over unit directions u."""
    rng = np.random.default_rng(seed)
    out = np.zeros(len(u))
    total = 0.0
    for k in range(octaves):
        w = rng.normal(size=3)
        w *= freq * (1.0 + 0.6 * k) / np.linalg.norm(w)
        amp = 1.0 / (1.0 + k)
        out += amp * np.sin(u @ w + rng.uniform(0, 2 * math.pi))
        total += amp
    return out / total


def smoothstep(e0: float, e1: float, x):
    t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- primitives
class Part:
    def __init__(self, name: str, material: str, points: np.ndarray, faces: list):
        self.name = name
        self.material = material
        self.points = np.asarray(points, float)
        self.faces = [list(f) for f in faces]
        self.orient()

    def tris(self) -> np.ndarray:
        out = []
        for f in self.faces:
            for k in range(1, len(f) - 1):
                out.append((f[0], f[k], f[k + 1]))
        return np.array(out, int)

    def signed_volume(self) -> float:
        t = self.tris()
        p = self.points
        return float(np.einsum("ij,ij->i", p[t[:, 0]], np.cross(p[t[:, 1]], p[t[:, 2]])).sum() / 6.0)

    def orient(self) -> None:
        """Closed surfaces: make the winding outward (positive volume)."""
        if self.signed_volume() < 0:
            self.faces = [f[::-1] for f in self.faces]

    def normals(self) -> np.ndarray:
        t = self.tris()
        p = self.points
        fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
        n = np.zeros_like(p)
        for k in range(3):
            np.add.at(n, t[:, k], fn)
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        ln[ln < 1e-12] = 1.0
        return n / ln

    def translate(self, d) -> None:
        self.points = self.points + np.asarray(d, float)


def sphere_grid(nu: int, nv: int):
    """Unit sphere with its poles on the x axis (+x first). nv counts the
    rings including both poles. Returns (points, faces)."""
    pts = [(1.0, 0.0, 0.0)]
    for i in range(1, nv - 1):
        th = math.pi * i / (nv - 1)
        for j in range(nu):
            ph = 2 * math.pi * j / nu
            pts.append((math.cos(th), math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph)))
    pts.append((-1.0, 0.0, 0.0))
    last = len(pts) - 1
    faces = []
    for j in range(nu):
        faces.append([0, 1 + (j + 1) % nu, 1 + j])
    for i in range(nv - 3):
        a0 = 1 + i * nu
        b0 = a0 + nu
        for j in range(nu):
            j1 = (j + 1) % nu
            faces.append([a0 + j, a0 + j1, b0 + j1, b0 + j])
    a0 = 1 + (nv - 3) * nu
    for j in range(nu):
        faces.append([last, a0 + j, a0 + (j + 1) % nu])
    return np.array(pts), faces


def blob(name, material, center, radii, nu=16, nv=10, profile=None, deform=None,
         rot=None, noise=0.0, seed=0, zmin=None) -> Part:
    """A deformed ellipsoid whose long (polar) axis is local x.

    profile(t) scales the y/z cross-section at t = local x in [-1, 1];
    deform(p) edits local points after scaling; rot is a 3x3 matrix."""
    unit, faces = sphere_grid(nu, nv)
    p = unit.copy()
    if profile is not None:
        s = profile(p[:, 0])
        p[:, 1] *= s
        p[:, 2] *= s
    p = p * np.asarray(radii, float)
    if noise:
        p = p + unit * (noise * smooth_noise(unit, seed))[:, None]
    if deform is not None:
        p = deform(p)
    if rot is not None:
        p = p @ np.asarray(rot).T
    p = p + np.asarray(center, float)
    if zmin is not None:
        p[:, 2] = np.maximum(p[:, 2], zmin)
    return Part(name, material, p, faces)


def catmull_rom(ctrl, n: int):
    """n samples along a Catmull-Rom spline; also returns the control-space
    parameter of each sample (0 .. len(ctrl) - 1)."""
    c = np.asarray(ctrl, float)
    pad = np.vstack([2 * c[0] - c[1], c, 2 * c[-1] - c[-2]])
    segs = len(c) - 1
    out, ts = [], []
    for k in range(n):
        t = k / (n - 1) * segs
        i = min(int(t), segs - 1)
        u = t - i
        p0, p1, p2, p3 = pad[i], pad[i + 1], pad[i + 2], pad[i + 3]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3))
        ts.append(t)
    return np.array(out), np.array(ts)


def tube(name, material, ctrl, radii, sides=10, samples=8, cap_rings=3,
         fuzz=0.0, seed=0) -> Part:
    """A tapered tube along a smooth path with rounded (hemispherical) caps."""
    path, ts = catmull_rom(ctrl, samples)
    r = np.interp(ts, np.arange(len(ctrl)), np.asarray(radii, float))
    tang = np.gradient(path, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    ref = np.array([0.0, 1.0, 0.0]) if abs(tang[0][1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    nrm = np.cross(tang[0], ref)
    nrm /= np.linalg.norm(nrm)
    frames = []
    for i in range(len(path)):
        nrm = nrm - np.dot(nrm, tang[i]) * tang[i]
        nrm /= np.linalg.norm(nrm)
        frames.append((nrm.copy(), np.cross(tang[i], nrm)))
    angles = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    rings = []  # (centre, radius, frame index)
    for k in range(cap_rings - 1, 0, -1):  # start cap, from near the pole inward
        a = math.pi / 2 * k / cap_rings
        rings.append((path[0] - tang[0] * r[0] * math.sin(a), r[0] * math.cos(a), 0))
    for i in range(len(path)):
        rings.append((path[i], r[i], i))
    last = len(path) - 1
    for k in range(1, cap_rings):
        a = math.pi / 2 * k / cap_rings
        rings.append((path[last] + tang[last] * r[last] * math.sin(a), r[last] * math.cos(a), last))
    pts = [path[0] - tang[0] * r[0]]
    for c, rad, fi in rings:
        n_, b_ = frames[fi]
        for a in angles:
            pts.append(c + rad * (math.cos(a) * n_ + math.sin(a) * b_))
    pts.append(path[last] + tang[last] * r[last])
    pts = np.array(pts)
    if fuzz:
        cen = np.repeat(np.array([c for c, _, _ in rings]), sides, axis=0)
        d = pts[1:-1] - cen
        dn = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        rng = np.random.default_rng(seed)
        pts[1:-1] += dn * (fuzz * rng.uniform(-1, 1, len(dn)))[:, None]
    nr = len(rings)
    faces = []
    for j in range(sides):
        faces.append([0, 1 + (j + 1) % sides, 1 + j])
    for i in range(nr - 1):
        a0, b0 = 1 + i * sides, 1 + (i + 1) * sides
        for j in range(sides):
            j1 = (j + 1) % sides
            faces.append([a0 + j, a0 + j1, b0 + j1, b0 + j])
    end = len(pts) - 1
    a0 = 1 + (nr - 1) * sides
    for j in range(sides):
        faces.append([end, a0 + j, a0 + (j + 1) % sides])
    return Part(name, material, pts, faces)


def band_torus(name, material, center, axis, major, half_width, half_thick, nu=24, nv=8) -> Part:
    """A torus with an elliptical tube section: half_width along the axis,
    half_thick radially (a flat collar band)."""
    rot = align_z(axis)
    pts = []
    for i in range(nu):
        u = 2 * math.pi * i / nu
        for j in range(nv):
            v = 2 * math.pi * j / nv
            rr = major + half_thick * math.cos(v)
            pts.append((rr * math.cos(u), rr * math.sin(u), half_width * math.sin(v)))
    pts = np.array(pts) @ rot.T + np.asarray(center, float)
    faces = []
    for i in range(nu):
        i1 = (i + 1) % nu
        for j in range(nv):
            j1 = (j + 1) % nv
            faces.append([i * nv + j, i1 * nv + j, i1 * nv + j1, i * nv + j1])
    return Part(name, material, pts, faces)


def lathe(name, material, profile, center, axis, segs=16) -> Part:
    """Revolve a (radius, height) profile, which starts and ends on the axis,
    about local z; then aim local z along axis."""
    prof = list(profile)
    inner = prof[1:-1]
    pts = [(0.0, 0.0, prof[0][1])]
    for j in range(segs):
        a = 2 * math.pi * j / segs
        for rr, hz in inner:
            pts.append((rr * math.cos(a), rr * math.sin(a), hz))
    pts.append((0.0, 0.0, prof[-1][1]))
    m = len(inner)
    last = len(pts) - 1
    faces = []
    for j in range(segs):
        j1 = (j + 1) % segs
        faces.append([0, 1 + j1 * m, 1 + j * m])
        for k in range(m - 1):
            faces.append([1 + j * m + k, 1 + j1 * m + k, 1 + j1 * m + k + 1, 1 + j * m + k + 1])
        faces.append([last, 1 + j * m + m - 1, 1 + j1 * m + m - 1])
    p = np.array(pts) @ align_z(axis).T + np.asarray(center, float)
    return Part(name, material, p, faces)


# ---------------------------------------------------------------- the dog
def build_parts() -> list[Part]:
    parts: list[Part] = []
    add = parts.append

    # body: deeper chest at the front, tucked-up belly at the back
    def body_deform(p):
        p = p.copy()
        x, z = p[:, 0], p[:, 2]
        below = z < 0
        rear = smoothstep(0.08, -0.17, x)
        p[below, 2] += 0.028 * rear[below] * (-z[below] / 0.10)
        front = smoothstep(-0.02, 0.17, x)
        p[below, 2] -= 0.014 * front[below] * (-z[below] / 0.10)
        p[:, 2] += 0.008 * np.cos(x / 0.215 * math.pi / 2)  # gentle arched back
        return p

    add(blob("Body", "Fur", (0.0, 0.0, 0.305), (0.215, 0.10, 0.10), nu=28, nv=16,
             profile=lambda t: 0.96 + 0.05 * t + 0.03 * (1 - t * t),
             deform=body_deform, noise=0.003, seed=11))

    # rounded rump filling in between the haunches
    add(blob("Rump", "Fur", (-0.165, 0.0, 0.295), (0.075, 0.078, 0.085), nu=14, nv=10,
             noise=0.003, seed=14))

    # lighter chest bib, leaning forward and fluffy
    add(blob("Chest", "Cream", (0.152, 0.0, 0.272), (0.086, 0.074, 0.104), nu=14, nv=10,
             rot=rot_xyz(ry=25), noise=0.005, seed=12))

    # neck
    neck_a, neck_b = np.array([0.13, 0.0, 0.34]), np.array([0.24, 0.0, 0.42])
    add(tube("Neck", "Fur", [neck_a, (neck_a + neck_b) / 2, neck_b], [0.075, 0.068, 0.062],
             sides=12, samples=5, cap_rings=2))

    # head, wider at the cheeks
    head_c, head_r = np.array([0.25, 0.0, 0.425]), np.array([0.088, 0.083, 0.078])
    add(blob("Head", "FurHead", head_c, head_r, nu=20, nv=14,
             profile=lambda t: 1.0 - 0.06 * t, noise=0.002, seed=13))

    # cream muzzle, narrowing to the nose and tipped slightly down
    add(blob("Muzzle", "Cream", (0.325, 0.0, 0.400), (0.070, 0.052, 0.042), nu=16, nv=10,
             profile=lambda t: 1.0 - 0.14 * t, rot=rot_xyz(ry=8)))

    # nose: a rounded triangle, wide on top
    def nose_deform(p):
        p = p.copy()
        p[:, 1] *= 1.0 + 0.28 * (p[:, 2] / 0.018)
        return p

    add(blob("Nose", "Nose", (0.392, 0.0, 0.412), (0.020, 0.026, 0.018), nu=10, nv=8,
             deform=nose_deform))

    # open mouth (dark) under the muzzle and a pink tongue hanging out
    add(blob("Mouth", "Mouth", (0.336, 0.0, 0.368), (0.046, 0.038, 0.022), nu=10, nv=6))

    def tongue_deform(p):
        p = p.copy()
        p[:, 0] -= 0.010 * (p[:, 1] / 0.021) ** 2  # a soft centre groove
        return p

    add(blob("Tongue", "Tongue", (0.366, 0.0, 0.347), (0.017, 0.021, 0.034), nu=10, nv=8,
             deform=tongue_deform, rot=rot_xyz(ry=-22)))

    # floppy ears, wider lobes at the bottom, tips flaring outward
    def ear_deform(p):
        p = p.copy()
        p[:, 0] *= 1.0 + 0.30 * (-p[:, 2] / 0.066)
        p[:, 1] += 0.010 * (p[:, 0] / 0.045) ** 2  # cupped
        return p

    for side, sgn in (("L", 1.0), ("R", -1.0)):
        def ear_def(p, sgn=sgn):
            q = ear_deform(p)
            q[:, 1] *= sgn
            return q
        add(blob(f"Ear{side}", "FurDark", (0.232, sgn * 0.088, 0.412), (0.045, 0.016, 0.066),
                 nu=12, nv=8, deform=ear_def, rot=rot_xyz(rx=sgn * 16, ry=6)))

    # eyes: white ring, big glossy pupil, a highlight; little brows above
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        az, el = math.radians(31), math.radians(13)
        d = np.array([math.cos(el) * math.cos(az), sgn * math.cos(el) * math.sin(az), math.sin(el)])
        surf = head_c + head_r * d
        add(blob(f"EyeWhite{side}", "EyeWhite", surf - d * 0.008, (0.019, 0.019, 0.019), nu=10, nv=7))
        pupil = surf + d * 0.004
        add(blob(f"Pupil{side}", "Pupil", pupil, (0.013, 0.013, 0.013), nu=10, nv=7))
        hl_dir = d + np.array([0.0, sgn * 0.25, 0.65])
        hl_dir /= np.linalg.norm(hl_dir)
        add(blob(f"Highlight{side}", "EyeWhite", pupil + hl_dir * 0.0115, (0.0045, 0.0045, 0.0045),
                 nu=6, nv=4))
        brow = surf + np.array([-0.002, sgn * 0.002, 0.027])
        add(blob(f"Brow{side}", "FurDark", brow, (0.018, 0.0075, 0.006), nu=8, nv=5,
                 rot=rot_xyz(rx=sgn * 12) @ rot_xyz(rz=sgn * 70)))

    # collar band around the upper neck with a ring and a gold tag
    axis = neck_b - neck_a
    axis_n = axis / np.linalg.norm(axis)
    col_c = neck_a + axis * 0.65
    add(band_torus("Collar", "Collar", col_c, axis_n, major=0.068, half_width=0.013,
                   half_thick=0.0095, nu=24, nv=8))
    down_front = np.array([axis_n[2], 0.0, -axis_n[0]])
    ring_c = col_c + down_front * 0.076 + np.array([0.004, 0.0, -0.008])
    add(band_torus("TagRing", "Tag", ring_c, (0.0, 1.0, 0.0), major=0.006, half_width=0.0016,
                   half_thick=0.0016, nu=10, nv=5))
    tag_r, tag_h, bev = 0.017, 0.0026, 0.0014
    add(lathe("Tag", "Tag",
              [(0.0, -tag_h), (tag_r - bev, -tag_h), (tag_r, -tag_h + bev),
               (tag_r, tag_h - bev), (tag_r - bev, tag_h), (0.0, tag_h)],
              center=ring_c + np.array([0.004, 0.0, -0.022]), axis=(1.0, 0.0, -0.15), segs=16))

    # legs and paws
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        y = sgn * 0.060
        add(tube(f"LegFront{side}", "Fur",
                 [(0.135, y * 0.97, 0.27), (0.142, y, 0.14), (0.152, y, 0.035)],
                 [0.042, 0.033, 0.029], sides=10, samples=7, cap_rings=2))
        add(blob(f"PawFront{side}", "Cream", (0.170, y, 0.024), (0.046, 0.034, 0.026),
                 nu=10, nv=7, profile=lambda t: 1.0 + 0.10 * t, zmin=0.0))

        yr = sgn * 0.066
        add(blob(f"Thigh{side}", "Fur", (-0.140, sgn * 0.057, 0.275), (0.085, 0.046, 0.096),
                 nu=14, nv=10, rot=rot_xyz(ry=-15), noise=0.003, seed=20 + int(sgn > 0)))
        add(tube(f"LegRear{side}", "Fur",
                 [(-0.150, yr, 0.25), (-0.105, yr, 0.180), (-0.172, yr, 0.100), (-0.160, yr, 0.035)],
                 [0.045, 0.034, 0.027, 0.025], sides=10, samples=9, cap_rings=2))
        add(blob(f"PawRear{side}", "Cream", (-0.142, yr, 0.024), (0.044, 0.033, 0.025),
                 nu=10, nv=7, profile=lambda t: 1.0 + 0.10 * t, zmin=0.0))

    # happy tail, up and curling forward, slightly feathery
    add(tube("Tail", "FurDark",
             [(-0.195, 0.0, 0.36), (-0.250, 0.0, 0.410), (-0.285, 0.0, 0.475),
              (-0.285, 0.0, 0.530), (-0.262, 0.0, 0.565)],
             [0.032, 0.036, 0.030, 0.022, 0.011], sides=9, samples=12, cap_rings=2,
             fuzz=0.0035, seed=31))

    # centre the footprint on the origin in x (y is symmetric already)
    allp = np.vstack([p.points for p in parts])
    dx = -(allp[:, 0].min() + allp[:, 0].max()) / 2.0
    for p in parts:
        p.translate((dx, 0.0, 0.0))
    return parts


# ---------------------------------------------------------------- USDA writer
def _f(v: float) -> str:
    s = f"{v:.5f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _v3(a) -> str:
    return f"({_f(a[0])}, {_f(a[1])}, {_f(a[2])})"


def _arr3(arr) -> str:
    return "[" + ", ".join(_v3(a) for a in arr) + "]"


def write_usda(path: Path, parts: list[Part]) -> None:
    root = path.stem
    lines = [
        "#usda 1.0",
        "(",
        f'    defaultPrim = "{root}"',
        "    metersPerUnit = 1",
        '    upAxis = "Z"',
        '    doc = "Kazam estate: friendly cartoon golden retriever (gen_dog.py). '
        'Kinematic rigid body; faces +x; origin on the ground under the dog."',
        ")",
        "",
        f'def Xform "{root}" (',
        '    kind = "component"',
        '    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]',
        ")",
        "{",
        "    bool physics:kinematicEnabled = true",
        f"    float physics:mass = {_f(MASS_KG)}",
        "",
        '    def Scope "Looks"',
        "    {",
    ]
    used = sorted({p.material for p in parts})
    for m in used:
        rgb, rough, metal = MATERIALS[m]
        lin = tuple(srgb_to_linear(c) for c in rgb)
        lines += [
            f'        def Material "{m}"',
            "        {",
            f"            token outputs:surface.connect = </{root}/Looks/{m}/Shader.outputs:surface>",
            "",
            '            def Shader "Shader"',
            "            {",
            '                uniform token info:id = "UsdPreviewSurface"',
            f"                color3f inputs:diffuseColor = {_v3(lin)}",
            f"                float inputs:metallic = {_f(metal)}",
            f"                float inputs:roughness = {_f(rough)}",
            "                token outputs:surface",
            "            }",
            "        }",
            "",
        ]
    lines += ["    }", "", '    def Xform "Geom"', "    {"]
    for p in parts:
        rgb = MATERIALS[p.material][0]
        lin = tuple(srgb_to_linear(c) for c in rgb)
        nrm = p.normals()
        lo, hi = p.points.min(axis=0), p.points.max(axis=0)
        counts = ", ".join(str(len(f)) for f in p.faces)
        idx = ", ".join(str(i) for f in p.faces for i in f)
        lines += [
            f'        def Mesh "{p.name}" (',
            '            prepend apiSchemas = ["MaterialBindingAPI"]',
            "        )",
            "        {",
            f"            float3[] extent = [{_v3(lo)}, {_v3(hi)}]",
            f"            int[] faceVertexCounts = [{counts}]",
            f"            int[] faceVertexIndices = [{idx}]",
            f"            rel material:binding = </{root}/Looks/{p.material}>",
            f"            normal3f[] normals = {_arr3(nrm)} (",
            '                interpolation = "vertex"',
            "            )",
            f"            point3f[] points = {_arr3(p.points)}",
            f"            color3f[] primvars:displayColor = [{_v3(lin)}] (",
            '                interpolation = "constant"',
            "            )",
            '            uniform token subdivisionScheme = "none"',
            "        }",
            "",
        ]
    sx, sy, sz = COLLIDER_SIZE
    lines += [
        "    }",
        "",
        '    def Cube "Collider" (',
        '        prepend apiSchemas = ["PhysicsCollisionAPI"]',
        "    )",
        "    {",
        f"        float3[] extent = [(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)]",
        '        uniform token purpose = "guide"',
        "        double size = 1",
        f"        double3 xformOp:translate = (0, 0, {_f(COLLIDER_CENTER_Z)})",
        f"        float3 xformOp:scale = ({_f(sx)}, {_f(sy)}, {_f(sz)})",
        '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
        "    }",
        "}",
        "",
    ]
    path.write_text("\n".join(lines))


# ---------------------------------------------------------------- entry
def build(out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = build_parts()
    fname = f"{NAME}.usda"
    write_usda(out_dir / fname, parts)
    allp = np.vstack([p.points for p in parts])
    if not np.isfinite(allp).all():
        raise RuntimeError("non-finite points in the dog mesh")
    tris = int(sum(len(p.tris()) for p in parts))
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    return {
        "files": [fname],
        "bbox": {fname: [[round(float(v), 4) for v in lo], [round(float(v), 4) for v in hi]]},
        "triangles": {fname: tris},
        "root_prim": f"/{NAME}",
        "physics": {
            "rigid_body": "kinematic",
            "collider": {"type": "Cube", "purpose": "guide", "size": list(COLLIDER_SIZE),
                         "center": [0.0, 0.0, COLLIDER_CENTER_Z]},
            "mass_kg": MASS_KG,
        },
        "origin": "ground, centre of footprint, faces +x",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    print(json.dumps(build(args.out), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
