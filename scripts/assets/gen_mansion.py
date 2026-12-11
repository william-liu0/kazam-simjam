"""Procedural Georgian manor house for the Kazam estate scene.

Writes mansion.usda plus three tileable PNG textures (brick, limestone, slate).
Local frame: origin at the centre of the main block's footprint on the ground,
Z up, metres; the front facade faces -y (toward the lawn). Purely visual: no
colliders, no physics.

Run on its own:
    uv run --with numpy python scripts/assets/gen_mansion.py [--out DIR]
"""
from __future__ import annotations

import argparse
import math
import pathlib
import struct
import sys
import zlib

import numpy as np

NAME = "mansion"

# ---------------------------------------------------------------------------
# Footprint and heights (defaults; estate.MANSION overrides width/depth if set)
# ---------------------------------------------------------------------------
MAIN_HX, MAIN_HY = 9.0, 6.5          # main block half extents (18 x 13 m)
WING_X1, WING_HY = 14.0, 5.5         # wings run x 9..14, y -5.5..5.5
BAY_HX, BAY_Y = 3.6, -7.3            # central projecting bay
FL0 = 1.05                           # ground floor level (top of plinth)
MAIN_TOP = 8.12                      # top of main cornice
WING_DROP = 1.30                     # wings are this much lower
ROOF_BASE, RIDGE_Z = 8.20, 11.5
TERRACE_Z, TERRACE_FRONT = 0.45, -15.0
PORTICO_FRONT = -10.3
PORT_HX = 3.7
PED_T = math.tan(math.radians(22.5))


DESIGN_WIDTH = 2 * WING_X1          # 28 m across the wings


def _estate_scale() -> float:
    """Uniform scale so the overall width matches estate.MANSION, if it defines one.

    The layout (bays, portico, wings) is tuned for 28 x 13 m, so a different
    footprint is honoured by scaling the whole house uniformly (clamped to
    0.8..1.25) rather than by stretching it."""
    try:
        root = pathlib.Path(__file__).resolve().parents[2]
        if str(root / "src") not in sys.path:
            sys.path.insert(0, str(root / "src"))
        from kazam import estate  # type: ignore

        m = getattr(estate, "MANSION", None)
        if m is None:
            return 1.0
        get = (lambda k: m.get(k)) if isinstance(m, dict) else (lambda k: getattr(m, k, None))
        w = get("width") or get("size_x")
        if not w:
            return 1.0
        return float(min(max(float(w) / DESIGN_WIDTH, 0.8), 1.25))
    except Exception:
        return 1.0


# ---------------------------------------------------------------------------
# Colour and texture helpers
# ---------------------------------------------------------------------------
def lin(c):
    c = np.asarray(c, float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def write_png(path: pathlib.Path, arr: np.ndarray) -> None:
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    path.write_bytes(png)


def tile_noise(n, cells, rng):
    g = rng.random((cells, cells))
    x = np.arange(n) / n * cells
    i0 = np.floor(x).astype(int)
    f = x - i0
    i1 = (i0 + 1) % cells
    f = f * f * (3 - 2 * f)
    a, b = g[np.ix_(i0, i0)], g[np.ix_(i0, i1)]
    c, d = g[np.ix_(i1, i0)], g[np.ix_(i1, i1)]
    fy, fx = f[:, None], f[None, :]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def _grid(n, metres):
    """Pixel centres in metres; t grows upward (row 0 is the top of the image)."""
    s = (np.arange(n) + 0.5) / n * metres
    t = ((n - 1 - np.arange(n)) + 0.5) / n * metres
    return np.meshgrid(s, t)


def tex_brick(n=512, metres=1.8, seed=11):
    rng = np.random.default_rng(seed)
    S, T = _grid(n, metres)
    course_h, brick_l, mortar = 0.075, 0.225, 0.011
    course = np.floor(T / course_h).astype(int)
    off = (course % 2) * (brick_l / 2)
    su = S + off
    bi = np.floor(su / brick_l).astype(int) % int(round(metres / brick_l))
    ncourse = int(round(metres / course_h))
    cid = (course % ncourse) * 64 + bi
    tone = rng.normal(0, 1, 64 * ncourse + 64)
    hue = rng.normal(0, 1, 64 * ncourse + 64)
    burnt = rng.random(64 * ncourse + 64) < 0.10
    base = np.array([152, 74, 54], float)
    col = base[None, None, :] * (1 + 0.10 * tone[cid])[..., None]
    col[..., 1] *= (1 + 0.06 * hue[cid])
    col[..., 2] *= (1 + 0.05 * hue[cid])
    col[burnt[cid]] *= 0.72
    fine = tile_noise(n, 64, rng) - 0.5
    col *= (1 + 0.18 * fine)[..., None]
    is_m = ((T % course_h) < mortar) | ((su % brick_l) < mortar)
    mort = np.array([192, 184, 166], float)[None, None, :] * (1 + 0.08 * fine)[..., None]
    col = np.where(is_m[..., None], mort, col)
    return col


def tex_stone(n=512, metres=2.4, seed=12):
    rng = np.random.default_rng(seed)
    S, T = _grid(n, metres)
    ch, bl = 0.30, 0.60
    course = np.floor(T / ch).astype(int)
    off = (course % 2) * (bl / 2)
    su = S + off
    bi = np.floor(su / bl).astype(int) % int(round(metres / bl))
    nc = int(round(metres / ch))
    cid = (course % nc) * 16 + bi
    tone = rng.normal(0, 1, 16 * nc + 16)
    base = np.array([226, 212, 182], float)
    col = base[None, None, :] * (1 + 0.035 * tone[cid])[..., None]
    mott = tile_noise(n, 16, rng) - 0.5
    fine = tile_noise(n, 128, rng) - 0.5
    col *= (1 + 0.10 * mott + 0.06 * fine)[..., None]
    joint = ((T % ch) < 0.008) | ((su % bl) < 0.008)
    col = np.where(joint[..., None], col * 0.80, col)
    return col


def tex_slate(n=512, metres=2.0, seed=13):
    rng = np.random.default_rng(seed)
    S, T = _grid(n, metres)
    ch, sw = 0.25, 0.25
    course = np.floor(T / ch).astype(int)
    off = (course % 2) * (sw / 2)
    su = S + off
    nc = int(round(metres / ch))
    bi = np.floor(su / sw).astype(int) % int(round(metres / sw))
    cid = (course % nc) * 16 + bi
    tone = rng.normal(0, 1, 16 * nc + 16)
    base = np.array([74, 80, 92], float)
    col = base[None, None, :] * (1 + 0.10 * tone[cid])[..., None]
    fine = tile_noise(n, 128, rng) - 0.5
    col *= (1 + 0.12 * fine)[..., None]
    ft = (T % ch) / ch                       # 0 at the bottom edge of a course
    shade = np.where(ft > 0.82, 0.55, 1.0)    # shadow under the lip of the course above
    shade = np.where(ft < 0.05, 1.15, shade)  # exposed lower lip catches light
    col *= shade[..., None]
    gap = (su % sw) < 0.006
    col = np.where(gap[..., None], col * 0.5, col)
    return col


# ---------------------------------------------------------------------------
# Mesh building
# ---------------------------------------------------------------------------
class Part:
    """One mesh bound to one material."""

    def __init__(self, name, mat, uv_metres=None):
        self.name, self.mat, self.uvm = name, mat, uv_metres
        self.P, self.counts, self.idx, self.N, self.ST = [], [], [], [], []
        self.n = 0

    # faces: list of index lists into P; normals: 'flat' | 'smooth' | array (fv x 3)
    def add(self, P, faces, normals="flat", uv=None):
        P = np.asarray(P, float).reshape(-1, 3)
        fn = []
        for f in faces:
            q = P[f]
            nx = np.sum((q[:, 1] - np.roll(q[:, 1], -1)) * (q[:, 2] + np.roll(q[:, 2], -1)))
            ny = np.sum((q[:, 2] - np.roll(q[:, 2], -1)) * (q[:, 0] + np.roll(q[:, 0], -1)))
            nz = np.sum((q[:, 0] - np.roll(q[:, 0], -1)) * (q[:, 1] + np.roll(q[:, 1], -1)))
            fn.append((nx, ny, nz))
        fn = np.array(fn, float)
        if isinstance(normals, str) and normals == "smooth":
            vn = np.zeros_like(P)
            for f, n in zip(faces, fn):
                vn[f] += n
            vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
        unit = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        fvn = []
        k = 0
        for fi, f in enumerate(faces):
            if isinstance(normals, str):
                if normals == "smooth":
                    fvn.extend(vn[f])
                else:
                    fvn.extend([unit[fi]] * len(f))
            else:
                fvn.extend(normals[k:k + len(f)])
            k += len(f)
            self.counts.append(len(f))
            self.idx.extend(int(i) + self.n for i in f)
        self.N.append(np.asarray(fvn, float))
        if self.uvm is not None:
            if uv is not None:
                self.ST.append(np.asarray(uv, float))
            else:
                st = []
                for fi, f in enumerate(faces):
                    a = np.argmax(np.abs(unit[fi]))
                    q = P[f]
                    if a == 2:
                        st.extend(q[:, [0, 1]])
                    elif a == 0:
                        st.extend(q[:, [1, 2]])
                    else:
                        st.extend(q[:, [0, 2]])
                self.ST.append(np.asarray(st) / np.array(self.uvm))
        self.P.append(P)
        self.n += len(P)

    def tris(self):
        return int(sum(c - 2 for c in self.counts))


def add_convex(part, P, faces):
    P = np.asarray(P, float)
    c = P.mean(axis=0)
    out = []
    for f in faces:
        q = P[f]
        n = np.cross(q[1] - q[0], q[2] - q[0])
        if np.linalg.norm(n) < 1e-12 and len(f) > 3:
            n = np.cross(q[2] - q[0], q[3] - q[0])
        out.append(list(f) if np.dot(n, q.mean(axis=0) - c) >= 0 else list(f)[::-1])
    part.add(P, out, "flat")


def _box_local(hx, hy, hz, b):
    if b <= 1e-6:
        P = [(sx * hx, sy * hy, sz * hz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        idx = lambda sx, sy, sz: ((sx > 0) * 4 + (sy > 0) * 2 + (sz > 0))
        F = []
        for s in (-1, 1):
            F.append([idx(s, a, c) for a, c in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            F.append([idx(a, s, c) for a, c in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            F.append([idx(a, c, s) for a, c in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        return np.array(P, float), F
    b = min(b, hx * 0.45, hy * 0.45, hz * 0.45)
    P, key = [], {}
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                key[(sx, sy, sz, "x")] = len(P); P.append((sx * hx, sy * (hy - b), sz * (hz - b)))
                key[(sx, sy, sz, "y")] = len(P); P.append((sx * (hx - b), sy * hy, sz * (hz - b)))
                key[(sx, sy, sz, "z")] = len(P); P.append((sx * (hx - b), sy * (hy - b), sz * hz))
    F = []
    cyc = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    for s in (-1, 1):
        F.append([key[(s, a, c, "x")] for a, c in cyc])
        F.append([key[(a, s, c, "y")] for a, c in cyc])
        F.append([key[(a, c, s, "z")] for a, c in cyc])
    for sx in (-1, 1):
        for sy in (-1, 1):
            F.append([key[(sx, sy, -1, "x")], key[(sx, sy, 1, "x")], key[(sx, sy, 1, "y")], key[(sx, sy, -1, "y")]])
    for sx in (-1, 1):
        for sz in (-1, 1):
            F.append([key[(sx, -1, sz, "x")], key[(sx, 1, sz, "x")], key[(sx, 1, sz, "z")], key[(sx, -1, sz, "z")]])
    for sy in (-1, 1):
        for sz in (-1, 1):
            F.append([key[(-1, sy, sz, "y")], key[(1, sy, sz, "y")], key[(1, sy, sz, "z")], key[(-1, sy, sz, "z")]])
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                F.append([key[(sx, sy, sz, "x")], key[(sx, sy, sz, "y")], key[(sx, sy, sz, "z")]])
    return np.array(P, float), F


def obox(part, center, axes, half, bevel=0.0):
    """Oriented (optionally chamfered) box; axes rows are unit vectors."""
    P, F = _box_local(half[0], half[1], half[2], bevel)
    A = np.asarray(axes, float)
    add_convex(part, P @ A + np.asarray(center, float), F)


def box(part, x0, x1, y0, y1, z0, z1, bevel=0.0):
    obox(part, ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), np.eye(3),
         (abs(x1 - x0) / 2, abs(y1 - y0) / 2, abs(z1 - z0) / 2), bevel)


def quad(part, pts, want):
    pts = np.asarray(pts, float)
    n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
    if np.linalg.norm(n) < 1e-12 and len(pts) > 3:
        n = np.cross(pts[2] - pts[0], pts[3] - pts[0])
    f = list(range(len(pts)))
    if np.dot(n, want) < 0:
        f = f[::-1]
    part.add(pts, [f], "flat")


def lathe(part, profile, segs, center, cap_top=True, cap_bot=False, phase=0.0, sx=1.0, sy=1.0):
    """Surface of revolution about +z with crisp profile bands (faceted mouldings)."""
    cx, cy, cz = center
    th = phase + np.arange(segs) * 2 * np.pi / segs
    ct, st = np.cos(th), np.sin(th)
    P, F, N = [], [], []
    for (r0, z0), (r1, z1) in zip(profile[:-1], profile[1:]):
        dr, dz = r1 - r0, z1 - z0
        L = math.hypot(dr, dz)
        if L < 1e-9:
            continue
        nr, nz = dz / L, -dr / L
        base = len(P)
        for r, z in ((r0, z0), (r1, z1)):
            for j in range(segs):
                P.append((cx + sx * r * ct[j], cy + sy * r * st[j], cz + z))
        for j in range(segs):
            j1 = (j + 1) % segs
            f = [base + j, base + j1, base + segs + j1, base + segs + j]
            F.append(f)
            for jj in (j, j1, j1, j):
                N.append((nr * ct[jj], nr * st[jj], nz))
    if cap_top and profile[-1][0] > 1e-6:
        r, z = profile[-1]
        base = len(P)
        for j in range(segs):
            P.append((cx + sx * r * ct[j], cy + sy * r * st[j], cz + z))
        F.append([base + j for j in range(segs)])
        N.extend([(0, 0, 1)] * segs)
    if cap_bot and profile[0][0] > 1e-6:
        r, z = profile[0]
        base = len(P)
        for j in range(segs):
            P.append((cx + sx * r * ct[j], cy + sy * r * st[j], cz + z))
        F.append([base + j for j in range(segs)][::-1])
        N.extend([(0, 0, -1)] * segs)
    part.add(P, F, np.array(N, float))


def sweep(part, path, closed, profile, to3d):
    """Extrude profile [(o, h)] along a 2D path with mitred joints.

    o is the in-plane offset to the right of the path direction (outward for a
    CCW polygon), h the out-of-plane coordinate; to3d(u, v, h) -> xyz."""
    path = np.asarray(path, float)
    n = len(path)
    dirs = []
    for i in range(n - 1 + closed):
        d = path[(i + 1) % n] - path[i]
        dirs.append(d / np.linalg.norm(d))
    rights = [np.array([d[1], -d[0]]) for d in dirs]
    offs = []
    for i in range(n):
        if closed:
            r0, r1 = rights[i - 1], rights[i % len(rights)]
        else:
            r0 = rights[max(i - 1, 0)]
            r1 = rights[min(i, len(rights) - 1)]
        m = r0 + r1
        m /= np.linalg.norm(m)
        offs.append(m / max(np.dot(m, r0), 0.2))
    grid = [[to3d(*(path[i] + o * offs[i]), h) for (o, h) in profile] for i in range(n)]
    nseg = n if closed else n - 1
    for i in range(nseg):
        a, b = grid[i], grid[(i + 1) % n]
        for k in range(len(profile) - 1):
            q = [a[k], b[k], b[k + 1], a[k + 1]]
            part.add(np.array(q, float), [[0, 1, 2, 3]], "flat")


class Facade:
    """Frame of a wall: u along the wall, v = world z, w = outward normal."""

    def __init__(self, p0, p1):
        p0, p1 = np.array(p0, float), np.array(p1, float)
        d = p1 - p0
        self.len = float(np.linalg.norm(d))
        self.u = np.array([d[0], d[1], 0.0]) / self.len
        self.n = np.array([self.u[1], -self.u[0], 0.0])
        self.o = np.array([p0[0], p0[1], 0.0])

    def m(self, u, v, w=0.0):
        return self.o + u * self.u + np.array([0, 0, v]) + w * self.n

    def box(self, part, u0, u1, v0, v1, w0, w1, bevel=0.0):
        c = self.m((u0 + u1) / 2, (v0 + v1) / 2, (w0 + w1) / 2)
        obox(part, c, [self.u, (0, 0, 1), self.n], (abs(u1 - u0) / 2, abs(v1 - v0) / 2, abs(w1 - w0) / 2), bevel)

    def quad(self, part, uv, w, want):
        quad(part, [self.m(u, v, w) for u, v in uv], want)

    def wall(self, part, v0, v1, holes):
        us = sorted({0.0, self.len, *[h[0] for h in holes], *[h[1] for h in holes]})
        vs = sorted({v0, v1, *[h[2] for h in holes], *[h[3] for h in holes]})
        us = [u for u in us if 0 <= u <= self.len]
        vs = [v for v in vs if v0 <= v <= v1]
        for i in range(len(us) - 1):
            for j in range(len(vs) - 1):
                cu, cv = (us[i] + us[i + 1]) / 2, (vs[j] + vs[j + 1]) / 2
                if any(h[0] < cu < h[1] and h[2] < cv < h[3] for h in holes):
                    continue
                self.quad(part, [(us[i], vs[j]), (us[i + 1], vs[j]), (us[i + 1], vs[j + 1]), (us[i], vs[j + 1])],
                          0.0, self.n)


# ---------------------------------------------------------------------------
# The house
# ---------------------------------------------------------------------------
class Mansion:
    def __init__(self):
        self.parts = {
            "Brick": Part("Brick", "Brick", (1.8, 1.8)),
            "Stone": Part("Stone", "Stone", (2.4, 2.4)),
            "Paving": Part("Paving", "Paving", (3.6, 3.6)),
            "Roof": Part("Roof", "Slate", (2.0, 2.0)),
            "Glass": Part("Glass", "Glass"),
            "Trim": Part("Trim", "Trim"),
            "Door": Part("Door", "Door"),
            "Iron": Part("Iron", "Iron"),
            "Lead": Part("Lead", "Lead"),
            "Pots": Part("Pots", "Terracotta"),
            "Brass": Part("Brass", "Brass"),
            "Lamp": Part("Lamp", "LampGlass"),
        }

    def __getattr__(self, k):
        p = self.__dict__.get("parts", {})
        if k in p:
            return p[k]
        raise AttributeError(k)

    # -- windows ----------------------------------------------------------
    def window(self, F, uc, v0, v1, wid, wall_part, stone_wall=False, panes=(3, 2), hood=False):
        u0, u1 = uc - wid / 2, uc + wid / 2
        d = 0.20
        Z = np.array([0, 0, 1.0])
        # reveals
        quad(wall_part, [F.m(u0, v0, 0), F.m(u1, v0, 0), F.m(u1, v0, -d), F.m(u0, v0, -d)], Z)
        quad(wall_part, [F.m(u0, v1, 0), F.m(u1, v1, 0), F.m(u1, v1, -d), F.m(u0, v1, -d)], -Z)
        quad(wall_part, [F.m(u0, v0, 0), F.m(u0, v1, 0), F.m(u0, v1, -d), F.m(u0, v0, -d)], F.u)
        quad(wall_part, [F.m(u1, v0, 0), F.m(u1, v1, 0), F.m(u1, v1, -d), F.m(u1, v0, -d)], -F.u)
        # glass
        F.quad(self.Glass, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)], -0.15, F.n)
        # sash frames (white)
        T, fw = self.Trim, 0.075
        F.box(T, u0, u0 + fw, v0, v1, -0.17, -0.08)
        F.box(T, u1 - fw, u1, v0, v1, -0.17, -0.08)
        F.box(T, u0, u1, v0, v0 + fw * 1.4, -0.17, -0.08)
        F.box(T, u0, u1, v1 - fw, v1, -0.17, -0.08)
        vm = (v0 + v1) / 2
        F.box(T, u0, u1, vm - 0.035, vm + 0.035, -0.15, -0.07)
        cols, rows = panes
        for s_v0, s_v1 in ((v0 + fw * 1.4, vm - 0.035), (vm + 0.035, v1 - fw)):
            for c in range(1, cols):
                uu = u0 + fw + (u1 - u0 - 2 * fw) * c / cols
                F.box(T, uu - 0.014, uu + 0.014, s_v0, s_v1, -0.15, -0.10)
            for r in range(1, rows):
                vv = s_v0 + (s_v1 - s_v0) * r / rows
                F.box(T, u0 + fw, u1 - fw, vv - 0.014, vv + 0.014, -0.15, -0.10)
        S = self.Stone
        # sill
        F.box(S, u0 - 0.09, u1 + 0.09, v0 - 0.09, v0 + 0.0, -0.04, 0.10, 0.015)
        if stone_wall:
            # architrave surround
            aw = 0.13
            F.box(S, u0 - aw, u0, v0, v1 + aw, 0, 0.06, 0.012)
            F.box(S, u1, u1 + aw, v0, v1 + aw, 0, 0.06, 0.012)
            F.box(S, u0 - aw, u1 + aw, v1, v1 + aw, 0, 0.06, 0.012)
            if hood:
                F.box(S, u0 - aw - 0.12, u1 + aw + 0.12, v1 + aw + 0.12, v1 + aw + 0.26, 0, 0.22, 0.02)
                F.box(S, u0 - aw - 0.04, u1 + aw + 0.04, v1 + aw, v1 + aw + 0.12, 0, 0.12, 0.01)
        else:
            # gauged flat arch with keystone
            F.box(S, u0 - 0.10, u1 + 0.10, v1, v1 + 0.26, 0, 0.035, 0.01)
            F.box(S, uc - 0.11, uc + 0.11, v1 - 0.03, v1 + 0.32, 0, 0.075, 0.015)

    # -- walls ------------------------------------------------------------
    def build_walls(self):
        g = ("g", 1.25, FL0 + 0.6, FL0 + 3.0)        # ground floor window
        f = ("f", 1.25, 5.25, 7.20)                  # first floor
        wu = ("wu", 1.15, 5.10, 6.00)                # wing upper (mezzanine)
        wt = MAIN_TOP - WING_DROP                    # wing wall top
        hx, hy = MAIN_HX, MAIN_HY
        segs = [
            ((-WING_X1, -WING_HY), (-hx, -WING_HY), wt, "Brick", [(1.7, g), (1.7, wu), (3.5, g), (3.5, wu)]),
            ((-hx, -WING_HY), (-hx, -hy), MAIN_TOP, "Brick", []),
            ((-hx, -hy), (-BAY_HX, -hy), MAIN_TOP, "Brick", [(1.6, g), (1.6, f), (3.8, g), (3.8, f)]),
            ((-BAY_HX, -hy), (-BAY_HX, BAY_Y), MAIN_TOP, "Stone", []),
            ((-BAY_HX, BAY_Y), (BAY_HX, BAY_Y), MAIN_TOP, "Stone",
             [(BAY_HX - 2.25, g), (BAY_HX - 2.25, f), (BAY_HX, f), (BAY_HX + 2.25, g), (BAY_HX + 2.25, f)]),
            ((BAY_HX, BAY_Y), (BAY_HX, -hy), MAIN_TOP, "Stone", []),
            ((BAY_HX, -hy), (hx, -hy), MAIN_TOP, "Brick", [(1.6, g), (1.6, f), (3.8, g), (3.8, f)]),
            ((hx, -hy), (hx, -WING_HY), MAIN_TOP, "Brick", []),
            ((hx, -WING_HY), (WING_X1, -WING_HY), wt, "Brick", [(1.5, g), (1.5, wu), (3.3, g), (3.3, wu)]),
            ((WING_X1, -WING_HY), (WING_X1, WING_HY), wt, "Brick",
             [(u, k) for u in (2.2, 5.5, 8.8) for k in (g, wu)]),
            ((WING_X1, WING_HY), (hx, WING_HY), wt, "Brick", [(u, g) for u in (1.7, 3.5)]),
            ((hx, WING_HY), (hx, hy), MAIN_TOP, "Brick", []),
            ((hx, hy), (-hx, hy), MAIN_TOP, "Brick", [(u, k) for u in (1.6, 3.8, 6.9, 9.0, 11.1, 14.2, 16.4) for k in (g, f)]),
            ((-hx, hy), (-hx, WING_HY), MAIN_TOP, "Brick", []),
            ((-hx, WING_HY), (-WING_X1, WING_HY), wt, "Brick", [(u, g) for u in (1.5, 3.3)]),
            ((-WING_X1, WING_HY), (-WING_X1, -WING_HY), wt, "Brick",
             [(u, k) for u in (2.2, 5.5, 8.8) for k in (g, wu)]),
            # main block side walls rising above the wing roofs
            ((hx, -WING_HY), (hx, WING_HY), MAIN_TOP, "Brick", []),
            ((-hx, WING_HY), (-hx, -WING_HY), MAIN_TOP, "Brick", []),
        ]
        for i, (p0, p1, top, pn, wins) in enumerate(segs):
            F = Facade(p0, p1)
            bottom = wt - 0.5 if i >= 16 else 0.9
            holes = []
            door = None
            for uc, (kind, wid, v0, v1) in wins:
                holes.append((uc - wid / 2, uc + wid / 2, v0, v1))
            if i == 4:  # bay front: the door
                door = F.len / 2
                holes.append((door - 0.85, door + 0.85, FL0, 4.45))
            F.wall(self.parts[pn], bottom, top, holes)
            for uc, (kind, wid, v0, v1) in wins:
                stone = pn == "Stone"
                panes = (3, 3) if kind == "g" else ((3, 2) if kind == "f" else (3, 1))
                self.window(F, uc, v0, v1, wid, self.parts[pn], stone_wall=stone, panes=panes,
                            hood=(stone and kind == "g"))
            if door is not None:
                self.build_door(F, door)

    def build_door(self, F, uc):
        S, T, D, G = self.Stone, self.Trim, self.Door, self.Glass
        r, vs, d = 0.85, 3.60, 0.25
        n = 14
        Z = np.array([0, 0, 1.0])
        ang = np.linspace(np.pi, 0, n + 1)
        arc = [(uc + r * math.cos(a), vs + r * math.sin(a)) for a in ang]
        # spandrels (fill the rectangle hole above the arch)
        for corner, sl in (((uc - r, vs + r), slice(0, n // 2 + 1)), ((uc + r, vs + r), slice(n // 2, n + 1))):
            pts = arc[sl]
            for a, b in zip(pts[:-1], pts[1:]):
                quad(S, [F.m(*corner, 0), F.m(*a, 0), F.m(*b, 0)], F.n)
        # arch reveal
        for a, b in zip(arc[:-1], arc[1:]):
            mid = np.array([(a[0] + b[0]) / 2 - uc, 0, (a[1] + b[1]) / 2 - vs])
            want = -(mid[0] * F.u + mid[2] * Z)
            quad(S, [F.m(*a, 0), F.m(*b, 0), F.m(*b, -d), F.m(*a, -d)], want)
        for uu, wu in ((uc - r, F.u), (uc + r, -F.u)):
            quad(S, [F.m(uu, FL0, 0), F.m(uu, vs, 0), F.m(uu, vs, -d), F.m(uu, FL0, -d)], wu)
        # fanlight glass + radial bars + transom
        fan_c = F.m(uc, vs, -d + 0.04)
        pts = [fan_c] + [F.m(a[0], a[1], -d + 0.04) for a in arc]
        G.add(np.array(pts), [[0] + list(range(n + 1, 0, -1))] if np.dot(
            np.cross(pts[2] - pts[0], pts[1] - pts[0]), F.n) > 0 else [[0] + list(range(1, n + 2))], "flat")
        for k in range(1, 6):
            a = math.pi * k / 6
            du, dv = math.cos(a), math.sin(a)
            c = F.m(uc + du * r * 0.5, vs + dv * r * 0.5, -d + 0.06)
            axu = du * F.u + dv * Z
            axv = np.cross(F.n, axu)
            obox(T, c, [axu, axv, F.n], (r * 0.5, 0.018, 0.03))
        # semicircular inner ring of the fanlight
        F.box(T, uc - r, uc + r, vs - 0.06, vs + 0.04, -d + 0.02, -d + 0.10)
        # door leaves with raised panels
        F.box(D, uc - r, uc + r, FL0, vs - 0.06, -d, -d + 0.06)
        F.box(T, uc - 0.02, uc + 0.02, FL0, vs - 0.06, -d, -d + 0.09)
        for side in (-1, 1):
            lu0 = uc + (0.06 if side > 0 else -r + 0.08)
            lu1 = lu0 + r - 0.14
            for pv0, pv1 in ((FL0 + 0.15, FL0 + 0.85), (FL0 + 1.0, FL0 + 1.65), (FL0 + 1.8, vs - 0.2)):
                for pu0, pu1 in ((lu0, (lu0 + lu1) / 2 - 0.04), ((lu0 + lu1) / 2 + 0.04, lu1)):
                    F.box(D, pu0, pu1, pv0, pv1, -d + 0.06, -d + 0.09, 0.012)
            obox(self.Brass, F.m(uc + side * 0.12, FL0 + 1.05, -d + 0.13), [F.u, Z, F.n], (0.03, 0.03, 0.04), 0.01)
        # stone architrave around the arched opening
        aw = 0.18
        for a0, a1 in zip(ang[:-1], ang[1:]):
            pts3 = []
            for rr, a in ((r, a0), (r, a1), (r + aw, a1), (r + aw, a0)):
                pts3.append(F.m(uc + rr * math.cos(a), vs + rr * math.sin(a), 0.07))
            quad(S, pts3, F.n)
            am = (a0 + a1) / 2
            quad(S, [F.m(uc + (r + aw) * math.cos(a0), vs + (r + aw) * math.sin(a0), 0),
                     F.m(uc + (r + aw) * math.cos(a1), vs + (r + aw) * math.sin(a1), 0),
                     F.m(uc + (r + aw) * math.cos(a1), vs + (r + aw) * math.sin(a1), 0.07),
                     F.m(uc + (r + aw) * math.cos(a0), vs + (r + aw) * math.sin(a0), 0.07)],
                 math.cos(am) * F.u + math.sin(am) * Z)
        F.box(S, uc - r - aw, uc - r, FL0, vs, 0, 0.07, 0.01)
        F.box(S, uc + r, uc + r + aw, FL0, vs, 0, 0.07, 0.01)
        F.box(S, uc - 0.13, uc + 0.13, vs + r - 0.05, vs + r + aw + 0.12, 0, 0.12, 0.02)  # keystone
        # wall lanterns either side of the door
        for side in (-1, 1):
            u = uc + side * 1.55
            F.box(self.Iron, u - 0.03, u + 0.03, 2.95, 3.02, 0, 0.32)
            F.box(self.Iron, u - 0.07, u + 0.07, 2.85, 3.15, 0, 0.03)
            c = F.m(u, 0, 0.36)
            base = (c[0], c[1], 2.55)
            lathe(self.Iron, [(0.0, 0.0), (0.05, 0.0), (0.10, 0.06), (0.11, 0.10)], 6, base, cap_top=False)
            lathe(self.Lamp, [(0.105, 0.10), (0.13, 0.42)], 6, base, cap_top=False)
            lathe(self.Iron, [(0.13, 0.42), (0.17, 0.44), (0.03, 0.60), (0.03, 0.66), (0.0, 0.70)], 6, base,
                  cap_top=False, cap_bot=False)
            lathe(self.Iron, [(0.11, 0.095), (0.11, 0.105)], 6, base, cap_top=True)

    # -- horizontal mouldings -------------------------------------------------
    def build_mouldings(self):
        hx, hy = MAIN_HX, MAIN_HY
        full = [(-WING_X1, -WING_HY), (-hx, -WING_HY), (-hx, -hy), (-BAY_HX, -hy), (-BAY_HX, BAY_Y),
                (BAY_HX, BAY_Y), (BAY_HX, -hy), (hx, -hy), (hx, -WING_HY), (WING_X1, -WING_HY),
                (WING_X1, WING_HY), (hx, WING_HY), (hx, hy), (-hx, hy), (-hx, WING_HY), (-WING_X1, WING_HY)]
        main = [(-hx, -hy), (-BAY_HX, -hy), (-BAY_HX, BAY_Y), (BAY_HX, BAY_Y), (BAY_HX, -hy), (hx, -hy),
                (hx, hy), (-hx, hy)]
        plan = lambda u, v, h: (u, v, h)
        S = self.Stone
        sweep(S, full, True, [(0, 0.0), (0.12, 0.0), (0.12, 0.90), (0.07, 0.97), (0.07, 1.01), (0.0, FL0 + 0.03)], plan)
        sweep(S, full, True, [(0, 4.50), (0.06, 4.50), (0.06, 4.56), (0.095, 4.60), (0.095, 4.72), (0.05, 4.78),
                              (0.0, 4.78)], plan)
        cor = [(0, 7.55), (0.05, 7.55), (0.05, 7.66), (0.09, 7.70), (0.09, 7.86), (0.40, 7.86), (0.40, 8.00),
               (0.44, 8.04), (0.44, 8.12), (0.0, 8.12)]
        gut = [(0.30, 8.10), (0.47, 8.10), (0.50, 8.15), (0.50, 8.24), (0.30, 8.24)]
        sweep(S, main, True, cor, plan)
        sweep(self.Iron, [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)], True, gut, plan)
        self.dentils(main, 7.72, 7.86)
        for sgn in (-1, 1):
            wing = [(sgn * hx, -WING_HY), (sgn * WING_X1, -WING_HY), (sgn * WING_X1, WING_HY), (sgn * hx, WING_HY)]
            if sgn < 0:
                wing = wing[::-1]
            sweep(S, wing, True, [(o, z - WING_DROP) for o, z in cor], plan)
            sweep(self.Iron, wing, True, [(o, z - WING_DROP) for o, z in gut], plan)
        # quoins
        corners = [((-hx, -hy), (1, 0), (0, 1), 7.5), ((hx, -hy), (-1, 0), (0, 1), 7.5),
                   ((-hx, hy), (1, 0), (0, -1), 7.5), ((hx, hy), (-1, 0), (0, -1), 7.5)]
        wt = 7.5 - WING_DROP
        for s in (-1, 1):
            corners += [((s * WING_X1, -WING_HY), (-s, 0), (0, 1), wt), ((s * WING_X1, WING_HY), (-s, 0), (0, -1), wt)]
        p = 0.035
        for c, dA, dB, top in corners:
            c, dA, dB = np.array(c, float), np.array(dA, float), np.array(dB, float)
            z, k = FL0 + 0.03, 0
            while z + 0.30 <= top + 1e-6:
                a, b = (0.95, 0.5) if k % 2 == 0 else (0.5, 0.95)
                cc = c + dA * (a - p) / 2 + dB * (b - p) / 2
                obox(S, (cc[0], cc[1], z + 0.15), [(dA[0], dA[1], 0), (dB[0], dB[1], 0), (0, 0, 1)],
                     ((a + p) / 2, (b + p) / 2, 0.145), 0.025)
                z += 0.30
                k += 1

    def dentils(self, poly, z0, z1):
        S = self.Stone
        n = len(poly)
        for i in range(n):
            a, b = np.array(poly[i], float), np.array(poly[(i + 1) % n], float)
            d = b - a
            L = np.linalg.norm(d)
            d /= L
            r = np.array([d[1], -d[0]])
            cnt = int((L - 0.3) / 0.2)
            if cnt <= 0:
                continue
            for k in range(cnt + 1):
                s = 0.15 + k * (L - 0.3) / cnt
                c = a + d * s + r * 0.15
                P, F = _box_local(0.045, 0.06, (z1 - z0) / 2, 0)
                A = np.array([(d[0], d[1], 0), (r[0], r[1], 0), (0, 0, 1)])
                P = P @ A + np.array([c[0], c[1], (z0 + z1) / 2])
                # drop the face against the wall
                F = [f for f in F if not all(np.dot(P[j][:2] - c, r) < -0.05 for j in f)]
                add_convex(S, P, F)

    # -- roofs ------------------------------------------------------------
    def roof_plane(self, pts, eave_a, eave_b):
        """Slate plane with UVs aligned to its eave (u along eave, v up-slope)."""
        pts = np.asarray(pts, float)
        ea, eb = np.asarray(eave_a, float), np.asarray(eave_b, float)
        u = (eb - ea) / np.linalg.norm(eb - ea)
        n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        if n[2] < 0:
            pts = pts[::-1]
            n = -n
        n /= np.linalg.norm(n)
        v = np.cross(n, u)
        uv = np.stack([(pts - ea) @ u, (pts - ea) @ v], axis=1) / 2.0
        self.Roof.add(pts, [list(range(len(pts)))], "flat", uv=uv)

    def hip_roof(self, x0, x1, y0, y1, z0, z1):
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        hxr, hyr = (x1 - x0) / 2, (y1 - y0) / 2
        if hxr >= hyr:
            r0, r1 = (cx - (hxr - hyr), cy, z1), (cx + (hxr - hyr), cy, z1)
            A, B, C, D = (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)
            self.roof_plane([A, B, r1, r0], A, B)
            self.roof_plane([C, D, r0, r1], C, D)
            self.roof_plane([B, C, r1], B, C)
            self.roof_plane([D, A, r0], D, A)
        else:
            r0, r1 = (cx, cy - (hyr - hxr), z1), (cx, cy + (hyr - hxr), z1)
            A, B, C, D = (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)
            self.roof_plane([B, C, r1, r0], B, C)
            self.roof_plane([D, A, r0, r1], D, A)
            self.roof_plane([A, B, r0], A, B)
            self.roof_plane([C, D, r1], C, D)
        corners = [A, B, C, D]
        ends = [r0, r1, r1, r0] if hxr >= hyr else [r0, r0, r1, r1]
        self.ridge(r0, r1)
        for c, e in zip(corners, ends):
            self.ridge(c, e)

    def ridge(self, a, b, w=0.09):
        a, b = np.array(a, float), np.array(b, float)
        d = b - a
        L = np.linalg.norm(d)
        if L < 1e-6:
            return
        d /= L
        side = np.cross(d, (0, 0, 1))
        if np.linalg.norm(side) < 1e-6:
            side = np.array([1.0, 0, 0])
        side /= np.linalg.norm(side)
        up = np.cross(side, d)
        c = (a + b) / 2 + up * 0.03
        obox(self.Lead, c, [d, side, up], (L / 2, w, 0.05), 0.03)

    def build_roofs(self):
        hx, hy = MAIN_HX, MAIN_HY
        o = 0.36
        self.hip_roof(-hx - o, hx + o, -hy - o, hy + o, ROOF_BASE, RIDGE_Z)
        self.main_slope = (RIDGE_Z - ROOF_BASE) / (hy + o)
        for s in (-1, 1):
            cx = s * (hx + WING_X1) / 2
            half = (WING_X1 - hx) / 2 + o
            self.hip_roof(cx - half, cx + half, -WING_HY - o, WING_HY + o, ROOF_BASE - WING_DROP,
                          ROOF_BASE - WING_DROP + 1.2)

    def main_roof_z(self, y):
        return ROOF_BASE + (y + MAIN_HY + 0.36) * self.main_slope

    # -- portico ----------------------------------------------------------
    def build_portico(self):
        S, P = self.Stone, self.Paving
        yb, yf, hx = BAY_Y, PORTICO_FRONT, PORT_HX
        col_y = yf + 0.42
        col_top = 6.95
        # floor slab and steps
        box(P, -4.3, 4.3, yf - 0.35, yb + 0.02, 0.0, FL0, 0.03)
        for k in range(3):
            top = FL0 - 0.15 * (k + 1)
            box(P, -4.6 - 0.15 * k, 4.6 + 0.15 * k, yf - 0.35 - 0.40 * (k + 1), yf - 0.30, 0.0, top, 0.02)
        # columns
        for x in (-3.25, -1.08, 1.08, 3.25):
            box(S, x - 0.48, x + 0.48, col_y - 0.48, col_y + 0.48, FL0, FL0 + 0.14, 0.03)
            base_c = (x, col_y, FL0 + 0.14)
            lathe(S, [(0.46, 0.0), (0.47, 0.05), (0.45, 0.10), (0.41, 0.12), (0.43, 0.16), (0.40, 0.20),
                      (0.385, 0.24)], 24, base_c, cap_top=False)
            self.fluted_shaft(x, col_y, FL0 + 0.38, col_top - 0.42, 0.385, 0.33)
            cap_c = (x, col_y, col_top - 0.42)
            lathe(S, [(0.33, 0.0), (0.36, 0.02), (0.36, 0.06), (0.33, 0.08), (0.34, 0.12), (0.40, 0.20),
                      (0.45, 0.26), (0.46, 0.28)], 24, cap_c, cap_top=True)
            box(S, x - 0.47, x + 0.47, col_y - 0.47, col_y + 0.47, col_top - 0.14, col_top, 0.02)
        # entablature: architrave + frieze + cornice around the three open sides
        path = [(-hx, yb), (-hx, yf), (hx, yf), (hx, yb)]
        plan = lambda u, v, h: (u, v, h)
        prof = [(0, col_top), (0.0, 7.10), (0.03, 7.13), (0.03, 7.26), (0.0, 7.30), (0.0, 7.55), (0.05, 7.55),
                (0.05, 7.66), (0.09, 7.70), (0.09, 7.86), (0.40, 7.86), (0.40, 8.00), (0.44, 8.04), (0.44, 8.12),
                (0.0, 8.12)]
        sweep(S, path, False, prof, plan)
        box(S, -hx, hx, yf, yb, col_top - 0.02, col_top, 0)        # soffit
        quad(S, [(-hx, yf, col_top - 0.02), (hx, yf, col_top - 0.02), (hx, yb, col_top - 0.02),
                 (-hx, yb, col_top - 0.02)], (0, 0, -1))
        self.dentils_open([(-hx, yb), (-hx, yf), (hx, yf), (hx, yb)], 7.72, 7.86)
        # tympanum + raking cornice + oculus
        apex = 8.12 + hx * PED_T
        tri = [(-hx, yf + 0.02, 8.12), (hx, yf + 0.02, 8.12), (0, yf + 0.02, apex)]
        add_convex(S, tri + [(p[0], p[1] + 0.3, p[2]) for p in tri], [[0, 1, 2], [3, 4, 5], [0, 1, 4, 3],
                                                                     [1, 2, 5, 4], [2, 0, 3, 5]])
        ped = lambda u, v, h: (u, yf + 0.02 - h, v)
        ext = 0.44
        rp = [(0.0, 0.0), (0.06, 0.0), (0.06, 0.06), (0.10, 0.10), (0.10, 0.40), (0.17, 0.40), (0.19, ext),
              (0.21, ext), (0.21, -0.3)]
        sweep(S, [(hx + ext, 8.12 - ext * PED_T + 0.0), (0, apex), (-hx - ext, 8.12 - ext * PED_T)], False, rp, ped)
        circ = [(0.48 * math.cos(a), 8.12 + 0.62 + 0.48 * math.sin(a)) for a in np.linspace(0, 2 * np.pi, 21)[:-1]]
        sweep(S, circ, True, [(-0.08, 0.0), (-0.08, 0.06), (0.06, 0.06), (0.06, 0.0)], ped)
        disc = [(0, yf - 0.005, 8.74)] + [(0.42 * math.cos(a), yf - 0.005, 8.74 + 0.42 * math.sin(a))
                                           for a in np.linspace(0, 2 * np.pi, 21)[:-1]]
        for i in range(20):
            quad(self.Glass, [disc[0], disc[1 + i], disc[1 + (i + 1) % 20]], (0, -1, 0))
        # portico roof (gable), meeting the main roof slope
        eave = hx + 0.36
        ridge_z = ROOF_BASE + eave * PED_T
        y_back = -MAIN_HY - 0.36 + (ridge_z - ROOF_BASE) / self.main_slope + 0.3
        y_fr = yf - 0.25
        L0, L1 = (-eave, y_fr, ROOF_BASE), (-eave, y_back, ROOF_BASE)
        R0, R1 = (eave, y_fr, ROOF_BASE), (eave, y_back, ROOF_BASE)
        T0, T1 = (0, y_fr, ridge_z), (0, y_back, ridge_z)
        self.roof_plane([L0, L1, T1, T0], L1, L0)
        self.roof_plane([R1, R0, T0, T1], R0, R1)
        self.ridge(T0, T1)
        # gutters along the portico eaves
        for s in (-1, 1):
            box(self.Iron, s * eave - 0.09, s * eave + 0.09, y_fr, BAY_Y + 0.4, ROOF_BASE - 0.1, ROOF_BASE + 0.03, 0.03)

    def dentils_open(self, path, z0, z1):
        for a, b in zip(path[:-1], path[1:]):
            self._dentil_edge(a, b, z0, z1)

    def _dentil_edge(self, a, b, z0, z1):
        S = self.Stone
        a, b = np.array(a, float), np.array(b, float)
        d = b - a
        L = np.linalg.norm(d)
        d /= L
        r = np.array([d[1], -d[0]])
        cnt = int((L - 0.3) / 0.2)
        for k in range(cnt + 1):
            s = 0.15 + k * (L - 0.3) / max(cnt, 1)
            c = a + d * s + r * 0.15
            obox(S, (c[0], c[1], (z0 + z1) / 2), [(d[0], d[1], 0), (r[0], r[1], 0), (0, 0, 1)],
                 (0.045, 0.06, (z1 - z0) / 2))

    def fluted_shaft(self, x, y, z0, z1, r0, r1, segs=64, flutes=16, rings=10):
        P, F = [], []
        for i in range(rings + 1):
            t = i / rings
            z = z0 + (z1 - z0) * t
            r = r0 + (r1 - r0) * (t ** 1.6)          # entasis: taper accelerates upward
            for j in range(segs):
                a = 2 * np.pi * j / segs
                rr = r * (1 - 0.035 * (0.5 + 0.5 * math.cos(flutes * a)) ** 2)   # concave flutes
                P.append((x + rr * math.cos(a), y + rr * math.sin(a), z))
        for i in range(rings):
            for j in range(segs):
                j1 = (j + 1) % segs
                F.append([i * segs + j, i * segs + j1, (i + 1) * segs + j1, (i + 1) * segs + j])
        self.Stone.add(P, F, "smooth")

    # -- dormers and chimneys ------------------------------------------------
    def build_dormers(self):
        T, R = self.Trim, self.Lead
        for x in (-5.7, 5.7):
            yf = -5.45
            zr = self.main_roof_z(yf)
            z0, z1, hw = zr - 0.25, zr + 1.35, 0.72
            ridge_z = z1 + 0.5
            y_back = -MAIN_HY - 0.36 + (ridge_z - ROOF_BASE) / self.main_slope + 0.2
            box(R, x - hw, x + hw, yf, y_back - 0.6, z0, z1)               # cheeks (lead)
            box(T, x - hw - 0.06, x + hw + 0.06, yf - 0.08, yf + 0.02, zr - 0.05, z1, 0.015)
            F = Facade((x - 0.45, yf - 0.081), (x + 0.45, yf - 0.081))
            F.quad(self.Glass, [(0.0, zr + 0.15), (0.9, zr + 0.15), (0.9, z1 - 0.15), (0.0, z1 - 0.15)], 0.0, F.n)
            F.box(T, -0.05, 0.05, zr + 0.1, z1 - 0.1, 0, 0.05)
            F.box(T, 0.85, 0.95, zr + 0.1, z1 - 0.1, 0, 0.05)
            F.box(T, -0.05, 0.95, zr + 0.08, zr + 0.17, 0, 0.06)
            F.box(T, -0.05, 0.95, z1 - 0.17, z1 - 0.1, 0, 0.05)
            F.box(T, -0.05, 0.95, (zr + z1) / 2 + 0.0, (zr + z1) / 2 + 0.06, 0, 0.05)
            for uu in (0.3, 0.6):
                F.box(T, uu - 0.012, uu + 0.012, zr + 0.15, z1 - 0.15, 0, 0.035)
            # pediment
            e = hw + 0.14
            tri = [(x - e, yf - 0.14, z1), (x + e, yf - 0.14, z1), (x, yf - 0.14, ridge_z + 0.05)]
            add_convex(T, tri + [(p[0], yf + 0.05, p[2]) for p in tri],
                       [[0, 1, 2], [3, 4, 5], [0, 1, 4, 3], [1, 2, 5, 4], [2, 0, 3, 5]])
            box(T, x - e, x + e, yf - 0.16, yf + 0.02, z1 - 0.08, z1, 0.01)
            # small gable roof
            Lf, Lb = (x - e, yf - 0.1, z1 - 0.02), (x - e, y_back, z1 - 0.02)
            Rf, Rb = (x + e, yf - 0.1, z1 - 0.02), (x + e, y_back, z1 - 0.02)
            Tf, Tb = (x, yf - 0.1, ridge_z + 0.03), (x, y_back, ridge_z + 0.03)
            self.roof_plane([Lf, Lb, Tb, Tf], Lb, Lf)
            self.roof_plane([Rb, Rf, Tf, Tb], Rf, Rb)
            self.ridge(Tf, Tb, 0.06)

    def chimney(self, x, y, hx, hy, z0, z1, pots):
        B, S = self.Brick, self.Stone
        box(B, x - hx, x + hx, y - hy, y + hy, z0, z1, 0.02)
        box(S, x - hx - 0.08, x + hx + 0.08, y - hy - 0.08, y + hy + 0.08, z1 - 0.35, z1 - 0.25, 0.02)
        box(S, x - hx - 0.10, x + hx + 0.10, y - hy - 0.10, y + hy + 0.10, z1, z1 + 0.14, 0.03)
        box(S, x - hx + 0.02, x + hx - 0.02, y - hy + 0.02, y + hy - 0.02, z1 + 0.14, z1 + 0.22, 0.02)
        for py in np.linspace(y - hy + 0.32, y + hy - 0.32, pots):
            lathe(self.Pots, [(0.15, 0.0), (0.15, 0.06), (0.12, 0.10), (0.11, 0.50), (0.135, 0.55), (0.135, 0.62),
                              (0.10, 0.64), (0.09, 0.60)], 12, (x, py, z1 + 0.22), cap_top=True)

    def build_chimneys(self):
        for s in (-1, 1):
            self.chimney(s * 6.3, 0.0, 0.5, 1.25, 9.0, 12.55, 4)
            self.chimney(s * 12.9, 0.0, 0.38, 0.7, 6.9, 9.45, 2)

    def build_cupola(self):
        """Octagonal glazed lantern with a lead dome on the centre of the ridge."""
        T, z = self.Trim, RIDGE_Z - 0.35
        ph = np.pi / 8
        lathe(T, [(0.95, 0.0), (0.95, 0.08), (0.88, 0.12), (0.86, 0.62), (0.92, 0.66), (0.92, 0.72)], 8,
              (0, 0, z), cap_top=False, phase=ph)
        lathe(self.Lead, [(0.92, 0.72), (1.02, 0.76), (1.02, 0.82), (0.72, 0.85)], 8, (0, 0, z), cap_top=True,
              phase=ph)
        b = z + 0.85
        lathe(T, [(0.72, 0.0), (0.72, 0.08), (0.64, 0.12), (0.64, 0.18)], 8, (0, 0, b), cap_top=False, phase=ph)
        lathe(self.Glass, [(0.60, 0.18), (0.60, 0.92)], 8, (0, 0, b), cap_top=False, phase=ph)
        for k in range(8):
            a = ph + k * np.pi / 4
            c = (0.61 * math.cos(a), 0.61 * math.sin(a), b + 0.55)
            obox(T, c, [(math.cos(a), math.sin(a), 0), (-math.sin(a), math.cos(a), 0), (0, 0, 1)], (0.04, 0.05, 0.37))
        lathe(T, [(0.64, 0.92), (0.76, 1.0), (0.76, 1.08), (0.70, 1.10)], 8, (0, 0, b), cap_top=False, phase=ph)
        dome = [(0.70 * math.cos(a), 1.10 + 0.62 * math.sin(a)) for a in np.linspace(0, np.pi / 2, 7)]
        lathe(self.Lead, dome, 16, (0, 0, b), cap_top=False)
        lathe(self.Brass, [(0.0, 1.70), (0.05, 1.72), (0.03, 1.80)] +
              [(0.08 * math.sin(a), 1.88 - 0.08 * math.cos(a)) for a in np.linspace(0.4, np.pi, 6)] +
              [(0.012, 1.98), (0.012, 2.35), (0.0, 2.36)], 8, (0, 0, b), cap_top=False)
        box(self.Brass, -0.30, 0.30, -0.008, 0.008, b + 2.20, b + 2.26)       # weather vane arrow
        box(self.Brass, 0.18, 0.34, -0.006, 0.006, b + 2.14, b + 2.32)

    def build_downpipes(self):
        I = self.Iron
        spots = []           # (x, y) and the absolute top of the hopper head, just under the cornice
        for s in (-1, 1):
            spots.append(((s * (MAIN_HX - 0.75), -MAIN_HY - 0.16), 7.50))
            spots.append(((s * (MAIN_HX + 0.35), -WING_HY - 0.16), 7.50 - WING_DROP))
            spots.append(((s * (WING_X1 - 0.35), -WING_HY - 0.16), 7.50 - WING_DROP))
        for (x, y), top in spots:
            lathe(I, [(0.055, 0.0), (0.055, top - 0.25 - 0.95)], 8, (x, y, 0.95), cap_top=False)
            lathe(I, [(0.075, 0.25), (0.075, 0.33)], 8, (x, y, 0.95), cap_top=True)
            lathe(I, [(0.075, 2.6), (0.075, 2.68)], 8, (x, y, 0.95), cap_top=True)
            box(I, x - 0.16, x + 0.16, y - 0.14, y + 0.12, top - 0.25, top, 0.02)  # hopper head

    # -- terrace ------------------------------------------------------------
    def build_terrace(self):
        P, S = self.Paving, self.Stone
        X = WING_X1 + 0.6
        yb = -WING_HY + 0.2
        box(P, -X, X, TERRACE_FRONT, yb, 0.0, TERRACE_Z, 0.02)
        # coping
        box(S, -X - 0.05, X + 0.05, TERRACE_FRONT - 0.05, TERRACE_FRONT + 0.40, TERRACE_Z - 0.08, TERRACE_Z + 0.02, 0.02)
        for s in (-1, 1):
            box(S, s * X - 0.40 if s > 0 else -X - 0.05, s * X + 0.05 if s > 0 else -X + 0.40,
                TERRACE_FRONT, yb, TERRACE_Z - 0.08, TERRACE_Z + 0.02, 0.02)
        # steps down to the lawn
        for k in range(2):
            top = TERRACE_Z - 0.15 * (k + 1)
            box(P, -3.0 - 0.2 * k, 3.0 + 0.2 * k, TERRACE_FRONT - 0.40 * (k + 1), TERRACE_FRONT + 0.1, 0.0, top, 0.02)
        z0 = TERRACE_Z + 0.02
        yl = TERRACE_FRONT + 0.20
        xl = X - 0.20
        piers_front = [3.3, 7.0, 10.7, xl]
        runs = []
        for s in (-1, 1):
            xs = [s * p for p in piers_front]
            for a, b in zip(xs[:-1], xs[1:]):
                runs.append(((a, yl), (b, yl)))
            ys = [yl, yl + 3.2, yl + 6.4, yb - 0.25]
            for a, b in zip(ys[:-1], ys[1:]):
                runs.append(((s * xl, a), (s * xl, b)))
            for p in piers_front:
                self.pier(s * p, yl, z0, urn=(p in (3.3, xl)))
            for yy in ys[1:]:
                self.pier(s * xl, yy, z0, urn=False)
        for a, b in runs:
            self.balustrade(a, b, z0)

    def pier(self, x, y, z0, urn):
        S = self.Stone
        box(S, x - 0.26, x + 0.26, y - 0.26, y + 0.26, z0, z0 + 0.12, 0.02)
        box(S, x - 0.22, x + 0.22, y - 0.22, y + 0.22, z0 + 0.12, z0 + 1.02, 0.02)
        box(S, x - 0.28, x + 0.28, y - 0.28, y + 0.28, z0 + 1.02, z0 + 1.14, 0.03)
        top = z0 + 1.14
        if urn:
            lathe(S, [(0.14, 0.0), (0.14, 0.05), (0.06, 0.09), (0.06, 0.14), (0.16, 0.20), (0.22, 0.32),
                      (0.21, 0.44), (0.15, 0.52), (0.19, 0.55), (0.19, 0.59), (0.10, 0.62), (0.06, 0.70),
                      (0.0, 0.74)], 14, (x, y, top), cap_top=False, cap_bot=False)
        else:
            lathe(S, [(0.08, 0.0), (0.05, 0.05), (0.05, 0.08)] +
                  [(0.15 * math.sin(a), 0.23 - 0.15 * math.cos(a)) for a in np.linspace(0.35, np.pi, 8)],
                  12, (x, y, top), cap_top=False)

    def balustrade(self, a, b, z0):
        S = self.Stone
        a, b = np.array(a, float), np.array(b, float)
        d = b - a
        L = np.linalg.norm(d)
        d /= L
        side = np.array([-d[1], d[0]])
        s0, s1 = 0.22, L - 0.22
        if s1 <= s0:
            return
        mid = a + d * (s0 + s1) / 2
        axes = [(d[0], d[1], 0), (side[0], side[1], 0), (0, 0, 1)]
        obox(S, (mid[0], mid[1], z0 + 0.09), axes, ((s1 - s0) / 2, 0.16, 0.09), 0.02)
        obox(S, (mid[0], mid[1], z0 + 0.80), axes, ((s1 - s0) / 2, 0.17, 0.07), 0.03)
        n = max(int((s1 - s0) / 0.27), 1)
        prof = [(0.065, 0.0), (0.065, 0.05), (0.045, 0.08), (0.06, 0.14), (0.085, 0.27), (0.07, 0.38),
                (0.045, 0.46), (0.035, 0.50), (0.05, 0.53), (0.065, 0.55), (0.065, 0.55 + 0.0)]
        for k in range(n):
            s = s0 + (k + 0.5) * (s1 - s0) / n
            p = a + d * s
            lathe(S, prof[:-1], 8, (p[0], p[1], z0 + 0.18), cap_top=False, phase=np.pi / 8)

    # -- assemble -----------------------------------------------------------
    def build(self):
        self.build_roofs()
        self.build_walls()
        self.build_mouldings()
        self.build_portico()
        self.build_dormers()
        self.build_chimneys()
        self.build_cupola()
        self.build_downpipes()
        self.build_terrace()


# ---------------------------------------------------------------------------
# USDA writing
# ---------------------------------------------------------------------------
MATERIALS = {
    # name: (diffuse sRGB 0-255 or texture, roughness, metallic, extra)
    "Brick": dict(tex="mansion_brick.png", color=(152, 74, 54), rough=0.88),
    "Stone": dict(tex="mansion_stone.png", color=(226, 212, 182), rough=0.78),
    "Paving": dict(tex="mansion_stone.png", color=(200, 196, 186), rough=0.82, scale=(0.86, 0.88, 0.9)),
    "Slate": dict(tex="mansion_slate.png", color=(74, 80, 92), rough=0.55),
    "Glass": dict(color=(16, 20, 27), rough=0.08, metal=0.1),
    "Trim": dict(color=(240, 238, 230), rough=0.45),
    "Door": dict(color=(20, 44, 34), rough=0.30),
    "Iron": dict(color=(34, 35, 38), rough=0.40, metal=0.55),
    "Lead": dict(color=(96, 100, 106), rough=0.60, metal=0.15),
    "Terracotta": dict(color=(178, 92, 58), rough=0.85),
    "Brass": dict(color=(205, 165, 82), rough=0.30, metal=1.0),
    "LampGlass": dict(color=(255, 226, 170), rough=0.20, emissive=(1.0, 0.72, 0.38)),
}


def _f(x):
    s = f"{x:.3f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _vec3(a):
    return ", ".join(f"({_f(x)}, {_f(y)}, {_f(z)})" for x, y, z in np.round(a, 3))


def _vec2(a):
    return ", ".join(f"({_f(x)}, {_f(y)})" for x, y in np.round(a, 3))


def _col(c):
    return "(" + ", ".join(f"{v:.4f}" for v in c) + ")"


def write_usda(path: pathlib.Path, house: Mansion, scale: float = 1.0):
    root = path.stem
    L = ['#usda 1.0', '(', f'    defaultPrim = "{root}"', '    metersPerUnit = 1', '    upAxis = "Z"', ')', '',
         f'def Xform "{root}" (', '    kind = "component"', ')', '{']
    L.append('    def Scope "Looks"')
    L.append('    {')
    for mname, m in MATERIALS.items():
        base = f"/{root}/Looks/{mname}"
        L += [f'        def Material "{mname}"', '        {',
              f'            token outputs:surface.connect = <{base}/PBR.outputs:surface>', '',
              '            def Shader "PBR"', '            {', '                uniform token info:id = "UsdPreviewSurface"']
        if "tex" in m:
            L.append(f'                color3f inputs:diffuseColor.connect = <{base}/Tex.outputs:rgb>')
        else:
            L.append(f'                color3f inputs:diffuseColor = {_col(lin(m["color"]))}')
        L.append(f'                float inputs:roughness = {m["rough"]}')
        L.append(f'                float inputs:metallic = {m.get("metal", 0.0)}')
        if "emissive" in m:
            L.append(f'                color3f inputs:emissiveColor = {_col(m["emissive"])}')
        L += ['                token outputs:surface', '            }']
        if "tex" in m:
            sc = m.get("scale", (1.0, 1.0, 1.0))
            L += ['', '            def Shader "Tex"', '            {', '                uniform token info:id = "UsdUVTexture"',
                  f'                asset inputs:file = @./{m["tex"]}@',
                  f'                float2 inputs:st.connect = <{base}/St.outputs:result>',
                  '                token inputs:sourceColorSpace = "sRGB"',
                  '                token inputs:wrapS = "repeat"', '                token inputs:wrapT = "repeat"',
                  f'                float4 inputs:scale = ({sc[0]}, {sc[1]}, {sc[2]}, 1)',
                  '                float3 outputs:rgb', '            }', '',
                  '            def Shader "St"', '            {', '                uniform token info:id = "UsdPrimvarReader_float2"',
                  '                string inputs:varname = "st"', '                float2 outputs:result', '            }']
        L.append('        }')
    L.append('    }')
    for part in house.parts.values():
        if not part.counts:
            continue
        P = np.concatenate(part.P) * scale
        N = np.concatenate(part.N)
        N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        lo, hi = P.min(axis=0), P.max(axis=0)
        m = MATERIALS[part.mat]
        L += ['', f'    def Mesh "{part.name}" (', '        prepend apiSchemas = ["MaterialBindingAPI"]', '    )', '    {',
              f'        float3[] extent = [{_vec3([lo, hi])}]',
              f'        int[] faceVertexCounts = [{", ".join(map(str, part.counts))}]',
              f'        int[] faceVertexIndices = [{", ".join(map(str, part.idx))}]',
              f'        point3f[] points = [{_vec3(P)}]',
              f'        normal3f[] normals = [{_vec3(np.round(N, 3))}] (', '            interpolation = "faceVarying"', '        )',
              f'        color3f[] primvars:displayColor = [{_col(lin(m["color"]))}] (', '            interpolation = "constant"',
              '        )']
        if part.uvm is not None:
            ST = np.concatenate(part.ST)
            L += [f'        texCoord2f[] primvars:st = [{_vec2(ST)}] (', '            interpolation = "faceVarying"', '        )']
        L += ['        uniform token subdivisionScheme = "none"', '        uniform bool doubleSided = 1',
              f'        rel material:binding = </{root}/Looks/{part.mat}>', '    }']
    L.append('}')
    path.write_text("\n".join(L) + "\n")


def build(out_dir: pathlib.Path) -> dict:
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scale = _estate_scale()
    write_png(out_dir / "mansion_brick.png", tex_brick())
    write_png(out_dir / "mansion_stone.png", tex_stone())
    write_png(out_dir / "mansion_slate.png", tex_slate())
    house = Mansion()
    house.build()
    f = out_dir / "mansion.usda"
    write_usda(f, house, scale)
    allP = np.concatenate([np.concatenate(p.P) for p in house.parts.values() if p.counts]) * scale
    tris = sum(p.tris() for p in house.parts.values())
    return {
        "files": ["mansion.usda", "mansion_brick.png", "mansion_stone.png", "mansion_slate.png"],
        "bbox": {"mansion.usda": [allP.min(axis=0).round(3).tolist(), allP.max(axis=0).round(3).tolist()]},
        "triangles": {"mansion.usda": int(tris)},
        "root_prim": "/mansion",
        "front": "-y",
        "scale": scale,
        "facade_y": round(-MAIN_HY * scale, 3),
        "terrace_front_y": round(TERRACE_FRONT * scale, 3),
        "parts": {k: p.tris() for k, p in house.parts.items()},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=pathlib.Path,
                    default=pathlib.Path(__file__).resolve().parents[2] / "build" / "estate-assets")
    args = ap.parse_args()
    import json

    print(json.dumps(build(args.out), indent=1))
