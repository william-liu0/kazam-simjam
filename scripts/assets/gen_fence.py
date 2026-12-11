#!/usr/bin/env python3
"""Wrought-iron estate fence: panel, limestone pillar and a double-leaf arched gate.

Writes three USDA files (Z up, metres, origin at the centre of the base):

  fence_panel.usda   2.5 m long along local x (x -1.25..1.25), 1.8 m high. 21 square
                     pickets every 12 cm with spear finials, bottom rail, band rail and
                     top rail, a band of rings between the band rail and the top rail.
  fence_pillar.usda  0.5 x 0.5 m limestone pier, 2.1 m to the top of its ball finial
                     (plinth, four ashlar courses, moulded cap with weathered top).
  fence_gate.usda    double-leaf iron gate, leaves span x -2.0..2.0 (4 m opening),
                     arched top peaking at the centre, C-scrolls and rings, hung on two
                     0.6 m piers (cap top 2.6 m) at x = +-2.38 that carry carriage lanterns.
                     Each leaf is its own Xform (LeafL / LeafR) whose origin is its hinge,
                     so it can be swung open with xformOp:rotateZ.

Everything is procedural (lathed profiles, swept bars, spirals), deterministic, standard
library plus numpy only. Run on its own:

    uv run --with numpy python scripts/assets/gen_fence.py [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

NAME = "fence"

# --------------------------------------------------------------------------- sizes
# Defaults; overridden by src/kazam/estate.py FENCE if it exists and has matching keys.
SIZES = {
    "panel_length": 2.5,
    "panel_height": 1.8,
    "picket_spacing": 0.12,
    "pillar_width": 0.5,
    "pillar_height": 2.1,
    "gate_width": 4.0,
    "gate_pier_width": 0.6,
    "gate_pier_height": 2.6,
}


def _load_estate_sizes() -> None:
    repo = Path(__file__).resolve().parents[2]
    try:
        sys.path.insert(0, str(repo / "src"))
        from kazam import estate  # type: ignore

        fence = getattr(estate, "FENCE", None)
        if fence is None:
            return
        items = fence.items() if isinstance(fence, dict) else vars(fence).items()
        for key, val in items:
            if key in SIZES and isinstance(val, (int, float)):
                SIZES[key] = float(val)
    except Exception:
        pass
    finally:
        if sys.path and sys.path[0] == str(repo / "src"):
            sys.path.pop(0)


# --------------------------------------------------------------------------- colours
def srgb_to_linear(c):
    out = []
    for v in c:
        out.append(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4)
    return tuple(out)


# name: (sRGB diffuse, roughness, metallic, extra inputs)
MATERIALS = {
    "Iron": ((0.075, 0.075, 0.08), 0.42, 0.35, {}),
    "Plinth": ((0.73, 0.69, 0.61), 0.9, 0.0, {}),
    "CourseA": ((0.86, 0.82, 0.73), 0.85, 0.0, {}),
    "CourseB": ((0.81, 0.77, 0.68), 0.87, 0.0, {}),
    "Cap": ((0.89, 0.86, 0.78), 0.8, 0.0, {}),
    "Glass": ((0.95, 0.9, 0.75), 0.05, 0.0, {"opacity": 0.35, "ior": 1.5,
                                            "emissiveColor": (0.55, 0.42, 0.2)}),
}


# --------------------------------------------------------------------------- mesh builder
def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


class MeshBuilder:
    """Accumulates a polygon mesh with faceVarying normals."""

    def __init__(self):
        self.points: list[tuple] = []
        self.counts: list[int] = []
        self.indices: list[int] = []
        self.normals: list[tuple] = []

    def add_points(self, pts) -> int:
        base = len(self.points)
        for p in pts:
            self.points.append((float(p[0]), float(p[1]), float(p[2])))
        return base

    def add_face(self, idx, nrm):
        self.counts.append(len(idx))
        self.indices.extend(int(i) for i in idx)
        for n in nrm:
            n = _unit(n)
            self.normals.append((float(n[0]), float(n[1]), float(n[2])))

    @property
    def triangles(self) -> int:
        return sum(c - 2 for c in self.counts)


class Model:
    """Meshes grouped by material, plus child Xforms (name -> (translate, Model))."""

    def __init__(self):
        self.meshes: dict[str, MeshBuilder] = {}
        self.children: list[tuple[str, tuple, "Model"]] = []

    def mb(self, material: str) -> MeshBuilder:
        if material not in self.meshes:
            self.meshes[material] = MeshBuilder()
        return self.meshes[material]

    def child(self, name: str, translate) -> "Model":
        m = Model()
        self.children.append((name, tuple(float(t) for t in translate), m))
        return m

    def triangles(self) -> int:
        return sum(m.triangles for m in self.meshes.values()) + sum(
            c.triangles() for _, _, c in self.children)

    def bbox(self, offset=(0.0, 0.0, 0.0)):
        lo = np.full(3, np.inf)
        hi = np.full(3, -np.inf)
        off = np.asarray(offset)
        for m in self.meshes.values():
            if m.points:
                p = np.asarray(m.points) + off
                lo = np.minimum(lo, p.min(0))
                hi = np.maximum(hi, p.max(0))
        for _, t, c in self.children:
            clo, chi = c.bbox(off + np.asarray(t))
            lo = np.minimum(lo, clo)
            hi = np.maximum(hi, chi)
        return lo, hi

    def materials_used(self) -> set:
        s = set(self.meshes)
        for _, _, c in self.children:
            s |= c.materials_used()
        return s


# --------------------------------------------------------------------------- sections
def sec_circle(n, phase=0.0):
    return [(math.cos(phase + 2 * math.pi * i / n), math.sin(phase + 2 * math.pi * i / n))
            for i in range(n)]


def sec_square_chamfer(c=0.12):
    """Unit square (half-width 1) with chamfered vertical edges, CCW."""
    a = 1.0 - c
    return [(1, -a), (1, a), (a, 1), (-a, 1), (-1, a), (-1, -a), (-a, -1), (a, -1)]


SEC_SQUARE = [(1, -1), (1, 1), (-1, 1), (-1, -1)]


def sec_rect(ha, hb, c=0.0):
    """Rectangle (+-ha, +-hb) in sweep (N, B) coordinates, optional chamfer, CCW."""
    if c <= 0:
        return [(ha, -hb), (ha, hb), (-ha, hb), (-ha, -hb)]
    return [(ha, -hb + c), (ha, hb - c), (ha - c, hb), (-ha + c, hb), (-ha, hb - c),
            (-ha, -hb + c), (-ha + c, -hb), (ha - c, -hb)]


# --------------------------------------------------------------------------- lathe
def lathe(mb: MeshBuilder, profile, section, smooth_u=False, center=(0.0, 0.0),
          cap_bottom=True, cap_top=True, hard_angle=38.0, sy=1.0):
    """Surface of revolution of an arbitrary closed cross-section.

    profile: [(r, z)] or [(rx, ry, z)] bottom to top; section: unit CCW loop.
    """
    prof = []
    for p in profile:
        if len(p) == 2:
            prof.append((p[0], p[0] * sy, p[1]))
        else:
            prof.append(tuple(p))
    sec = np.asarray(section, float)
    n, m = len(sec), len(prof)
    cx, cy = center
    base = mb.add_points([(cx + sx * rx, cy + syy * ry, z)
                          for (rx, ry, z) in prof for (sx, syy) in sec])
    # section tangents
    edge_t = [_unit(sec[(i + 1) % n] - sec[i]) for i in range(n)]
    vert_t = [_unit(sec[(i + 1) % n] - sec[(i - 1) % n]) for i in range(n)]
    # profile segment directions
    seg = []
    for j in range(m - 1):
        d = np.array(prof[j + 1]) - np.array(prof[j])
        length = math.hypot(max(abs(d[0]), abs(d[1])), d[2])
        seg.append(d / length if length > 1e-12 else np.array([0.0, 0.0, 1.0]))

    def _ang(a, b):
        va = np.array([a[0], a[2]])
        vb = np.array([b[0], b[2]])
        c = float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-12))
        return math.degrees(math.acos(max(-1.0, min(1.0, c))))

    def prof_deriv(j, at):  # derivative for segment j at its lower (0) / upper (1) end
        d = seg[j]
        if at == 0 and j > 0 and _ang(seg[j - 1], d) < hard_angle:
            return seg[j - 1] + d
        if at == 1 and j + 1 < m - 1 and _ang(d, seg[j + 1]) < hard_angle:
            return d + seg[j + 1]
        return d

    def ring_r(j):
        rx, ry, _ = prof[j]
        if rx < 1e-9 and ry < 1e-9:  # pole: borrow neighbour proportions
            k = j + 1 if j + 1 < m else j - 1
            rx, ry, _ = prof[k]
        return max(rx, 1e-9), max(ry, 1e-9)

    def normal(i, j, tan, segj, at):
        rx, ry = ring_r(j)
        s = sec[i % n]
        d = prof_deriv(segj, at)
        a = np.array([tan[0] * rx, tan[1] * ry, 0.0])
        b = np.array([s[0] * d[0], s[1] * d[1], d[2]])
        return np.cross(a, b)

    for j in range(m - 1):
        r0 = prof[j][0] < 1e-9 and prof[j][1] < 1e-9
        r1 = prof[j + 1][0] < 1e-9 and prof[j + 1][1] < 1e-9
        if r0 and r1:
            continue
        for i in range(n):
            i2 = (i + 1) % n
            t_a = vert_t[i] if smooth_u else edge_t[i]
            t_b = vert_t[i2] if smooth_u else edge_t[i]
            v0, v1 = base + j * n + i, base + j * n + i2
            v2, v3 = base + (j + 1) * n + i2, base + (j + 1) * n + i
            n0 = normal(i, j, t_a, j, 0)
            n1 = normal(i2, j, t_b, j, 0)
            n2 = normal(i2, j + 1, t_b, j, 1)
            n3 = normal(i, j + 1, t_a, j, 1)
            if r0:
                mb.add_face([v0, v2, v3], [n0, n2, n3])
            elif r1:
                mb.add_face([v0, v1, v2], [n0, n1, n2])
            else:
                mb.add_face([v0, v1, v2, v3], [n0, n1, n2, n3])
    if cap_bottom and prof[0][0] > 1e-9:
        mb.add_face([base + i for i in reversed(range(n))], [(0, 0, -1)] * n)
    if cap_top and prof[-1][0] > 1e-9:
        mb.add_face([base + (m - 1) * n + i for i in range(n)], [(0, 0, 1)] * n)


def sphere_profile(cz, r, n=8, z_from=None):
    """(r, z) profile of a sphere centred at cz, from its south pole (or z_from) to the top."""
    a0 = -math.pi / 2
    if z_from is not None:
        a0 = math.asin(max(-1.0, min(1.0, (z_from - cz) / r)))
    out = []
    for k in range(n + 1):
        a = a0 + (math.pi / 2 - a0) * k / n
        out.append((r * math.cos(a) if k < n else 0.0, cz + r * math.sin(a)))
    return out


# --------------------------------------------------------------------------- sweep
def sweep(mb: MeshBuilder, path, section, B=(0.0, 1.0, 0.0), smooth=True, closed=False,
          caps=True):
    """Sweep a CCW (N, B) section along a planar path whose plane normal is B."""
    P = np.asarray(path, float)
    K = len(P)
    Bv = _unit(B)
    T = []
    for k in range(K):
        if closed:
            d = P[(k + 1) % K] - P[(k - 1) % K]
        elif k == 0:
            d = P[1] - P[0]
        elif k == K - 1:
            d = P[-1] - P[-2]
        else:
            d = _unit(P[k + 1] - P[k]) + _unit(P[k] - P[k - 1])
        d = d - np.dot(d, Bv) * Bv
        T.append(_unit(d))
    N = [np.cross(Bv, t) for t in T]
    sec = np.asarray(section, float)
    n = len(sec)
    base = mb.add_points([P[k] + a * N[k] + b * Bv for k in range(K) for (a, b) in sec])
    e_n = []
    for i in range(n):
        d = sec[(i + 1) % n] - sec[i]
        e_n.append(_unit((d[1], -d[0])))
    v_n = [_unit(e_n[i - 1] + e_n[i]) for i in range(n)]
    rings = K if closed else K - 1
    for k in range(rings):
        k2 = (k + 1) % K
        for i in range(n):
            i2 = (i + 1) % n
            if smooth:
                ca, cb = v_n[i], v_n[i2]
            else:
                ca = cb = e_n[i]
            nr = [ca[0] * N[k] + ca[1] * Bv, cb[0] * N[k] + cb[1] * Bv,
                  cb[0] * N[k2] + cb[1] * Bv, ca[0] * N[k2] + ca[1] * Bv]
            mb.add_face([base + k * n + i, base + k * n + i2, base + k2 * n + i2,
                         base + k2 * n + i], nr)
    if caps and not closed:
        mb.add_face([base + i for i in reversed(range(n))], [-T[0]] * n)
        mb.add_face([base + (K - 1) * n + i for i in range(n)], [T[-1]] * n)


def plane_path(pts2d, y=0.0):
    """2D (x, z) points -> 3D points in the plane y = const."""
    return [(p[0], y, p[1]) for p in pts2d]


# --------------------------------------------------------------------------- iron parts
PICKET_HW = 0.010


def picket(mb, x, z0, z1, hw=PICKET_HW):
    lathe(mb, [(hw, z0), (hw, z1)], sec_square_chamfer(0.18), cap_bottom=False,
          cap_top=False, center=(x, 0.0))


def spear(mb, x, zb, s=1.0):
    """Collar plus a flattened spear head on top of a picket whose top is at zb."""
    lathe(mb, [(0.0128 * s, zb - 0.004), (0.0128 * s, zb + 0.010 * s),
               (0.0075 * s, zb + 0.016 * s), (0.0075 * s, zb + 0.020 * s)],
          sec_circle(6, math.pi / 6), smooth_u=True, center=(x, 0.0), cap_bottom=False,
          cap_top=False, hard_angle=20)
    head = [(0.0075, 0.018), (0.0245, 0.040), (0.0150, 0.047), (0.0125, 0.062),
            (0.0060, 0.095), (0.0, 0.116)]
    lathe(mb, [(r * s, r * s * 0.38, zb + z * s) for r, z in head], sec_circle(6),
          smooth_u=True, center=(x, 0.0), cap_bottom=True, hard_angle=50)


def rail(mb, x0, x1, z, ha, hb):
    sweep(mb, [(x0, 0.0, z), (x1, 0.0, z)], sec_rect(ha, hb, min(ha, hb) * 0.25),
          smooth=False)


def ring(mb, cx, cz, R, rb, n=10, sides=6):
    pts = [(cx + R * math.cos(2 * math.pi * k / n + math.pi / n), 0.0,
            cz + R * math.sin(2 * math.pi * k / n + math.pi / n)) for k in range(n)]
    sec = [(rb * a, rb * b) for a, b in sec_circle(sides)]
    sweep(mb, pts, sec, smooth=True, closed=True)


def ball(mb, x, y, z_bottom, r, n_u=12, n_v=8, collar=None):
    prof = []
    if collar:
        prof += collar
    prof += sphere_profile(z_bottom + r, r, n_v, z_from=z_bottom + 0.15 * r if collar else None)
    lathe(mb, prof, sec_circle(n_u), smooth_u=True, center=(x, y), hard_angle=55)


def _curl(T, heading, sign, r0, turns, n):
    h = _unit(heading)
    left = np.array([-h[1], h[0]])
    C = np.asarray(T, float) + sign * r0 * left
    v = np.asarray(T, float) - C
    phi0 = math.atan2(v[1], v[0])
    out = []
    for k in range(1, n + 1):
        t = k / n
        phi = phi0 + sign * t * turns * 2 * math.pi
        r = r0 * (1.0 - 0.62 * t)
        out.append(C + r * np.array([math.cos(phi), math.sin(phi)]))
    return out


def _bend(a, b, c):
    u, v = np.asarray(b) - np.asarray(a), np.asarray(c) - np.asarray(b)
    cr = u[0] * v[1] - u[1] * v[0]
    return 1.0 if cr >= 0 else -1.0


def scroll_path(body, r0, turns, n_curl=6):
    """Append volutes that continue the bend at both ends of a 2D body polyline."""
    body = [np.asarray(p, float) for p in body]
    end = _curl(body[-1], body[-1] - body[-2], _bend(body[-3], body[-2], body[-1]), r0,
                turns, n_curl)
    rb = body[::-1]
    start = _curl(rb[-1], rb[-1] - rb[-2], _bend(rb[-3], rb[-2], rb[-1]), r0, turns, n_curl)
    return start[::-1] + body + end


def c_scroll(mb, uc, zc, w, h, facing=1, bar=(0.0032, 0.0065)):
    """A C-scroll in the x-z plane, opening toward +x (facing=1) or -x (facing=-1)."""
    rx, rz = w * 0.36, h * 0.36
    body = []
    for k in range(7):
        th = math.radians(62 + (296 - 62) * k / 6)
        body.append((rx * math.cos(th), rz * math.sin(th)))
    path = scroll_path(body, r0=min(w, h) * 0.24, turns=0.8, n_curl=5)
    pts = [(uc + facing * p[0] - facing * w * 0.06, zc + p[1]) for p in path]
    sweep(mb, plane_path(pts), sec_rect(*bar), smooth=False)


def s_scroll(mb, p0, p1, bulge, r0, bar=(0.0035, 0.007), turns=0.85):
    """An S-scroll from p0 to p1 (x-z plane): cubic S body, volutes at both ends."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    nrm = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-12)
    c1, c2 = p0 + d / 3 + nrm * bulge, p0 + 2 * d / 3 - nrm * bulge
    body = []
    for k in range(9):
        t = k / 8
        body.append((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t * t * c2
                    + t ** 3 * p1)
    path = scroll_path(body, r0=r0, turns=turns, n_curl=7)
    sweep(mb, plane_path(path), sec_rect(*bar), smooth=False)


# --------------------------------------------------------------------------- stone piers
def pier(model: Model, hw: float, cap_top: float, finial: str = "ball"):
    """Limestone pier centred on the local origin; returns the height of its top."""
    sq = sec_square_chamfer(0.05)
    k = hw / 0.25
    zp = 0.24 * min(k, 1.15)  # plinth top
    lathe(model.mb("Plinth"), [(hw * 1.2, 0.0), (hw * 1.2, zp - 0.04), (hw * 1.15, zp - 0.02),
                               (hw * 1.15, zp), (hw * 1.05, zp + 0.03), (hw, zp + 0.05)],
          sq, cap_bottom=False, cap_top=False, hard_angle=20)
    shaft0 = zp + 0.05
    cap_h = 0.22 * min(k, 1.15)
    shaft1 = cap_top - cap_h
    n_course = max(2, round((shaft1 - shaft0) / 0.34))
    g = 0.008
    for c in range(n_course):
        z0 = shaft0 + (shaft1 - shaft0) * c / n_course
        z1 = shaft0 + (shaft1 - shaft0) * (c + 1) / n_course
        prof = []
        if c > 0:
            prof += [(hw - g, z0), (hw, z0 + g)]
        else:
            prof += [(hw, z0)]
        if c < n_course - 1:
            prof += [(hw, z1 - g), (hw - g, z1)]
        else:
            prof += [(hw, z1)]
        lathe(model.mb("CourseA" if c % 2 == 0 else "CourseB"), prof, sq, cap_bottom=False,
              cap_top=False, hard_angle=20)
    s = cap_h / 0.22
    cap = [(hw, shaft1), (hw + 0.02 * k, shaft1 + 0.02 * s), (hw + 0.02 * k, shaft1 + 0.05 * s),
           (hw + 0.03 * k, shaft1 + 0.06 * s), (hw + 0.05 * k, shaft1 + 0.08 * s),
           (hw + 0.065 * k, shaft1 + 0.09 * s), (hw + 0.065 * k, shaft1 + 0.15 * s),
           (hw + 0.05 * k, shaft1 + 0.17 * s), (hw * 0.88, shaft1 + 0.20 * s),
           (hw * 0.40, cap_top)]
    lathe(model.mb("Cap"), cap, sq, cap_bottom=False, cap_top=True, hard_angle=30)
    if finial == "ball":
        rb = 0.085 * k
        collar = [(0.075 * k, cap_top - 0.005), (0.075 * k, cap_top + 0.02 * k),
                  (0.055 * k, cap_top + 0.04 * k), (0.05 * k, cap_top + 0.06 * k),
                  (0.07 * k, cap_top + 0.075 * k)]
        zb = cap_top + 0.07 * k
        prof = collar + sphere_profile(zb + rb, rb, 9, z_from=zb + 0.25 * rb)
        lathe(model.mb("Cap"), prof, sec_circle(16), smooth_u=True, hard_angle=60)
        return zb + 2 * rb
    if finial == "lantern":
        return lantern(model, cap_top, k)
    return cap_top


def lantern(model: Model, z0: float, k: float = 1.0):
    """Square carriage lantern standing on a pier cap; returns its top height."""
    s = 1.15
    iron = model.mb("Iron")
    sq = SEC_SQUARE
    lathe(iron, [(0.10 * s, z0 - 0.005), (0.10 * s, z0 + 0.03), (0.07 * s, z0 + 0.05),
                 (0.035 * s, z0 + 0.06), (0.035 * s, z0 + 0.12), (0.11 * s, z0 + 0.15),
                 (0.11 * s, z0 + 0.175), (0.098 * s, z0 + 0.175)], sq, cap_bottom=False,
          cap_top=True, hard_angle=10)
    g0, g1 = z0 + 0.175, z0 + 0.47
    lathe(model.mb("Glass"), [(0.098 * s, g0), (0.122 * s, g1)], sq, hard_angle=10)
    # corner bars
    for sx_, sy_ in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        a = (sx_ * 0.1 * s, sy_ * 0.1 * s, g0)
        b = (sx_ * 0.124 * s, sy_ * 0.124 * s, g1)
        sweep(iron, [a, b], sec_rect(0.006, 0.006), B=(sy_, -sx_, 0.0), smooth=False)
    lathe(iron, [(0.13 * s, g1), (0.13 * s, g1 + 0.03), (0.16 * s, g1 + 0.035),
                 (0.16 * s, g1 + 0.055), (0.05 * s, g1 + 0.15), (0.028 * s, g1 + 0.155),
                 (0.028 * s, g1 + 0.19), (0.04 * s, g1 + 0.195), (0.04 * s, g1 + 0.205)],
          sq, cap_bottom=True, cap_top=True, hard_angle=10)
    top = g1 + 0.205
    ball(iron, 0.0, 0.0, top - 0.004, 0.022, n_u=10, n_v=6)
    return top + 0.04


# --------------------------------------------------------------------------- assets
def build_panel() -> Model:
    model = Model()
    iron = model.mb("Iron")
    L = SIZES["panel_length"]
    H = SIZES["panel_height"]
    sp = SIZES["picket_spacing"]
    spear_h = 0.116
    z_top_picket = H - spear_h
    z_bottom, z_band, z_rail = 0.14, 1.40, 1.52
    n = int(math.floor((L - 0.1) / sp + 1e-9)) + 1
    xs = [(i - (n - 1) / 2) * sp for i in range(n)]
    for x in xs:
        picket(iron, x, 0.0, z_top_picket)
        spear(iron, x, z_top_picket)
    half = L / 2
    rail(iron, -half, half, z_bottom, 0.016, 0.017)
    rail(iron, -half, half, z_band, 0.011, 0.014)
    rail(iron, -half, half, z_rail, 0.015, 0.016)
    gap = sp - 2 * PICKET_HW
    zc = 0.5 * ((z_band + 0.011) + (z_rail - 0.015))
    for a, b in zip(xs[:-1], xs[1:]):
        ring(iron, 0.5 * (a + b), zc, gap / 2 - 0.0055, 0.0055, n=14, sides=5)
    # a pair of opposed S-scrolls under the band rail at the panel centre (medallion)
    for sgn in (1, -1):
        s_scroll(iron, (sgn * 0.012, 1.17), (sgn * 0.10, 1.385), sgn * 0.02, 0.034)
    return model


def build_pillar() -> Model:
    model = Model()
    hw = SIZES["pillar_width"] / 2
    # cap top so that ball finial top lands on pillar_height
    cap_top = SIZES["pillar_height"] - 0.24 * (hw / 0.25)
    pier(model, hw, cap_top, "ball")
    return model


def arch_z(x, half, h0, h1):
    t = max(-1.0, min(1.0, x / half))
    return h0 + (h1 - h0) * math.cos(t * math.pi / 2) ** 1.2


def build_leaf(model: Model, hinge_x: float, sgn: float, half: float, h0: float, h1: float):
    """One leaf in hinge-local coordinates: x = sgn * u, u from 0 (hinge) to W (meeting)."""
    iron = model.mb("Iron")
    W = half - 0.012
    top = lambda u: arch_z(hinge_x + sgn * u, half, h0, h1)  # noqa: E731
    X = lambda u: sgn * u  # noqa: E731
    stile_hw = 0.025
    u_h, u_m = 0.03, W - stile_hw
    z_b, z_l = 0.12, 0.36
    band_drop = 0.25
    # stiles with ball finials
    for u in (u_h, u_m):
        zt = top(u) + 0.03
        lathe(iron, [(stile_hw, 0.05), (stile_hw, zt)], sec_square_chamfer(0.15),
              center=(X(u), 0.0), cap_bottom=True, cap_top=False)
        lathe(iron, [(stile_hw * 1.25, zt - 0.005), (stile_hw * 1.25, zt + 0.012),
                     (stile_hw * 0.95, zt + 0.02)], sec_square_chamfer(0.15),
              center=(X(u), 0.0), cap_bottom=True, cap_top=True, hard_angle=10)
        ball(iron, X(u), 0.0, zt + 0.018, 0.03, n_u=10, n_v=6)
    # straight rails
    rail(iron, X(u_h), X(u_m), z_b, 0.018, 0.018)
    rail(iron, X(u_h), X(u_m), z_l, 0.013, 0.015)
    # arched rails
    us = np.linspace(u_h, u_m, 17)
    sweep(iron, [(X(u), 0.0, top(u)) for u in us], sec_rect(0.017, 0.018, 0.004), smooth=False)
    sweep(iron, [(X(u), 0.0, top(u) - band_drop) for u in us], sec_rect(0.012, 0.015, 0.003),
          smooth=False)
    # pickets
    sp = SIZES["picket_spacing"]
    pu = []
    u = u_h + sp
    while u < u_m - 0.07:
        pu.append(u)
        u += sp
    for u in pu:
        zt = top(u) + 0.10
        picket(iron, X(u), z_b, zt)
        spear(iron, X(u), zt, s=1.1)
    # rings in the lower band, C-scrolls in the arched band
    edges = [u_h] + pu + [u_m]
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        uc = 0.5 * (a + b)
        ring(iron, X(uc), 0.5 * (z_b + z_l), 0.041, 0.0052, n=11, sides=4)
        zc = top(uc) - band_drop / 2
        c_scroll(iron, X(uc), zc, 0.085, band_drop - 0.035, facing=(1 if i % 2 == 0 else -1))
    # crown: a big S-scroll pair rising toward the meeting stile above the top rail
    um = u_m - 0.02
    s_scroll(iron, (X(um - 0.38), top(um - 0.38) + 0.02), (X(um), top(um) + 0.16),
             sgn * 0.035, 0.045, bar=(0.004, 0.008))
    # hinge barrels and leaf straps
    for zh in (0.45, top(0.0) - 0.45):
        lathe(iron, [(0.0, zh - 0.06), (0.014, zh - 0.055), (0.016, zh - 0.05),
                     (0.016, zh + 0.05), (0.012, zh + 0.06), (0.0, zh + 0.065)],
              sec_circle(8), smooth_u=True, center=(0.0, 0.0), hard_angle=50)
        rail(iron, X(0.0), X(0.32), zh, 0.012, 0.006)
    # meeting-stile latch (drop bolt)
    lathe(iron, [(0.008, 0.0), (0.008, 0.6), (0.012, 0.6), (0.012, 0.64), (0.0, 0.66)],
          sec_circle(6), smooth_u=True, center=(X(u_m - 0.045), 0.0))


def build_gate() -> Model:
    model = Model()
    half = SIZES["gate_width"] / 2
    phw = SIZES["gate_pier_width"] / 2
    pier_x = half + phw * 1.2 + 0.02
    h0, h1 = 1.85, 2.35
    for name, sx in (("PierL", -1), ("PierR", 1)):
        p = model.child(name, (sx * pier_x, 0.0, 0.0))
        pier(p, phw, SIZES["gate_pier_height"], "lantern")
    # pintles: short straps from the pier faces to the hinge barrels (static)
    iron = model.mb("Iron")
    face = pier_x - phw
    for sx in (-1, 1):
        for zh in (0.45, h0 - 0.45):
            for dz in (-0.075, 0.075):
                rail(iron, sx * (face + 0.01), sx * half, zh + dz, 0.008, 0.01)
    for name, sgn, hx in (("LeafL", 1.0, -half), ("LeafR", -1.0, half)):
        leaf = model.child(name, (hx, 0.0, 0.0))
        build_leaf(leaf, hx, sgn, half, h0, h1)
    return model


# --------------------------------------------------------------------------- USDA writer
def _f(v, fmt="%.5g"):
    s = fmt % v
    return "0" if s in ("-0", "0", "-0.0") else s


def _vec(v, fmt="%.5g"):
    return "(" + ",".join(_f(c, fmt) for c in v) + ")"


def _write_material(out, root, name, ind):
    col, rough, metal, extra = MATERIALS[name]
    lin = srgb_to_linear(col)
    p = " " * ind
    out.append(f'{p}def Material "{name}"')
    out.append(f"{p}{{")
    out.append(f"{p}    token outputs:surface.connect = </{root}/Looks/{name}/PreviewSurface.outputs:surface>")
    out.append(f'{p}    def Shader "PreviewSurface"')
    out.append(f"{p}    {{")
    out.append(f'{p}        uniform token info:id = "UsdPreviewSurface"')
    out.append(f"{p}        color3f inputs:diffuseColor = {_vec(lin, '%.4f')}")
    out.append(f"{p}        float inputs:roughness = {rough}")
    out.append(f"{p}        float inputs:metallic = {metal}")
    if "opacity" in extra:
        out.append(f"{p}        float inputs:opacity = {extra['opacity']}")
    if "ior" in extra:
        out.append(f"{p}        float inputs:ior = {extra['ior']}")
    if "emissiveColor" in extra:
        out.append(f"{p}        color3f inputs:emissiveColor = {_vec(srgb_to_linear(extra['emissiveColor']), '%.4f')}")
    out.append(f"{p}        token outputs:surface")
    out.append(f"{p}    }}")
    out.append(f"{p}}}")


def _write_mesh(out, root, name, mb: MeshBuilder, ind):
    p = " " * ind
    pts = np.asarray(mb.points)
    lo, hi = pts.min(0), pts.max(0)
    col = srgb_to_linear(MATERIALS[name][0])
    out.append(f'{p}def Mesh "{name}" (')
    out.append(f'{p}    prepend apiSchemas = ["MaterialBindingAPI"]')
    out.append(f"{p})")
    out.append(f"{p}{{")
    out.append(f"{p}    uniform bool doubleSided = 0")
    out.append(f"{p}    float3[] extent = [{_vec(lo)}, {_vec(hi)}]")
    out.append(f"{p}    int[] faceVertexCounts = [{','.join(map(str, mb.counts))}]")
    out.append(f"{p}    int[] faceVertexIndices = [{','.join(map(str, mb.indices))}]")
    out.append(f"{p}    normal3f[] normals = [{','.join(_vec(n, '%.3g') for n in mb.normals)}] (")
    out.append(f'{p}        interpolation = "faceVarying"')
    out.append(f"{p}    )")
    out.append(f"{p}    point3f[] points = [{','.join(_vec(v) for v in mb.points)}]")
    out.append(f"{p}    color3f[] primvars:displayColor = [{_vec(col, '%.4f')}] (")
    out.append(f'{p}        interpolation = "constant"')
    out.append(f"{p}    )")
    out.append(f'{p}    uniform token orientation = "rightHanded"')
    out.append(f'{p}    uniform token subdivisionScheme = "none"')
    out.append(f"{p}    rel material:binding = </{root}/Looks/{name}>")
    out.append(f"{p}}}")


def _write_model(out, root, model: Model, ind):
    for mat in sorted(model.meshes):
        if model.meshes[mat].counts:
            _write_mesh(out, root, mat, model.meshes[mat], ind)
    for name, t, child in model.children:
        p = " " * ind
        out.append(f'{p}def Xform "{name}"')
        out.append(f"{p}{{")
        out.append(f"{p}    double3 xformOp:translate = {_vec(t)}")
        out.append(f"{p}    float xformOp:rotateZ = 0")
        out.append(f'{p}    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ"]')
        _write_model(out, root, child, ind + 4)
        out.append(f"{p}}}")


def write_usda(path: Path, model: Model, doc: str):
    root = path.stem
    out = ["#usda 1.0", "(", f'    defaultPrim = "{root}"', f'    doc = "{doc}"',
           "    metersPerUnit = 1", '    upAxis = "Z"', ")", ""]
    out.append(f'def Xform "{root}" (')
    out.append('    kind = "component"')
    out.append(")")
    out.append("{")
    out.append('    def Scope "Looks"')
    out.append("    {")
    for mat in sorted(model.materials_used()):
        _write_material(out, root, mat, 8)
    out.append("    }")
    _write_model(out, root, model, 4)
    out.append("}")
    path.write_text("\n".join(out) + "\n")


# --------------------------------------------------------------------------- build
def build(out_dir: Path) -> dict:
    _load_estate_sizes()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assets = {
        "fence_panel.usda": (build_panel(), "Wrought-iron fence panel, 2.5 m along x, origin at base centre"),
        "fence_pillar.usda": (build_pillar(), "Limestone fence pillar with ball finial, origin at base centre"),
        "fence_gate.usda": (build_gate(), "Double-leaf arched iron gate between lantern piers, origin at base centre"),
    }
    manifest = {"files": [], "bbox": {}, "triangles": {}, "root_prims": {}, "notes": {}}
    for fname, (model, doc) in assets.items():
        write_usda(out_dir / fname, model, doc)
        lo, hi = model.bbox()
        manifest["files"].append(fname)
        manifest["bbox"][fname] = [[round(float(v), 4) for v in lo], [round(float(v), 4) for v in hi]]
        manifest["triangles"][fname] = model.triangles()
        manifest["root_prims"][fname] = "/" + Path(fname).stem
    half = SIZES["gate_width"] / 2
    manifest["notes"] = {
        "fence_panel.usda": "rails run the full length x -L/2..L/2; place panels end to end every L along local x, pillars at the joints",
        "fence_gate.usda": f"leaves span x -{half}..{half}; /fence_gate/LeafL and LeafR are Xforms at their hinges (rotateZ to open: LeafL +deg, LeafR -deg swings toward -y)",
    }
    manifest["sizes"] = dict(SIZES)
    return manifest


def main():
    repo = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=repo / "build" / "estate-assets")
    args = ap.parse_args()
    manifest = build(args.out)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
