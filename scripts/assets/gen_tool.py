"""Generate tool_2in1.usda: Kazam's two-in-one end effector for the UR20 flange.

Visual only (NO physics schemas: it is authored under the arm's wrist_3_link,
where a collider or rigid body would alter the articulation).

Local frame = the flange frame: origin at the centre of the flange face, +z
pointing out of the flange (toward the ground when the tool points down), +x
toward the trimmer side arm. Units metres.

Parts
  Wrist    flange adapter (aubergine anodised), aluminium wrist block with
           bevelled superellipse section, cream side panels with screws and a
           Kazam badge, aubergine accent band, vacuum hose looping back to the arm.
  Picker   on the tool axis: claw hub, vacuum tube, black bellows suction cup
           (radius 0.03) whose lip is the pick point at z = 0.25; three curved
           soft fingers at 60/180/300 deg (open, tips at z ~0.23, opening
           diameter 0.24 so a size-5 soccer ball fits), black ribbed rubber tips.
  Trimmer  on an aubergine side arm, axis at x = +0.13: cream motor housing
           with fins, orange half guard on the +x side, dark spool with
           lime line coil, two line stubs and a translucent disc (radius 0.22,
           z = 0.24) standing for the spinning line, plus a brighter rim blur.

Run on its own:
    uv run --with numpy python scripts/assets/gen_tool.py [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
from collections import defaultdict, deque

import numpy as np

NAME = "tool"
STEM = "tool_2in1"

PICK_Z = 0.25  # suction lip (pick point) on the tool axis
TRIM_X = 0.13  # trimmer axis offset along +x
DISC_R = 0.22  # spinning-line disc radius
DISC_Z = 0.24  # spinning-line disc height
FINGER_ANGLES_DEG = (60.0, 180.0, 300.0)  # clear of the trimmer on +x

# name: (sRGB colour, roughness, metallic, opacity, emissive sRGB or None)
MATERIALS = {
    "Aluminium": ((0.80, 0.81, 0.83), 0.38, 0.55, 1.0, None),
    "Anodised": ((0.33, 0.15, 0.29), 0.38, 0.45, 1.0, None),
    "Aubergine": ((0.30, 0.12, 0.26), 0.45, 0.0, 1.0, None),
    "Cream": ((0.95, 0.91, 0.83), 0.50, 0.0, 1.0, None),
    "Orange": ((1.00, 0.42, 0.08), 0.42, 0.0, 1.0, None),
    "Rubber": ((0.07, 0.07, 0.075), 0.85, 0.0, 1.0, None),
    "Spool": ((0.17, 0.17, 0.19), 0.55, 0.0, 1.0, None),
    "Line": ((0.83, 0.94, 0.12), 0.45, 0.0, 1.0, None),
    "Steel": ((0.66, 0.68, 0.71), 0.30, 0.75, 1.0, None),
    "LineBlur": ((0.93, 0.95, 0.88), 0.30, 0.0, 0.16, None),
    "LineBlurRim": ((0.86, 0.95, 0.45), 0.35, 0.0, 0.34, None),
    "StatusLed": ((1.00, 0.45, 0.10), 0.40, 0.0, 1.0, (1.00, 0.45, 0.10)),
}


# --------------------------------------------------------------------------- #
# colour + formatting
# --------------------------------------------------------------------------- #
def _lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _lin3(rgb) -> tuple[float, float, float]:
    return tuple(round(_lin(v), 5) for v in rgb)


def _f(v: float, nd: int = 5) -> str:
    s = f"{v:.{nd}f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "", "-") else s


def _v3(arr, nd: int = 5) -> str:
    return "[" + ", ".join(f"({_f(a, nd)}, {_f(b, nd)}, {_f(c, nd)})" for a, b, c in arr) + "]"


def _ints(arr) -> str:
    return "[" + ", ".join(str(int(i)) for i in arr) + "]"


# --------------------------------------------------------------------------- #
# mesh core
# --------------------------------------------------------------------------- #
class Mesh:
    """Polygon mesh: points (n, 3) and faces (lists of point indices)."""

    def __init__(self, points=None, faces=None):
        self.p = np.zeros((0, 3)) if points is None else np.asarray(points, float)
        self.f: list[list[int]] = [] if faces is None else [list(x) for x in faces]

    def add(self, other: "Mesh") -> "Mesh":
        off = len(self.p)
        self.p = np.vstack([self.p, other.p])
        self.f += [[i + off for i in face] for face in other.f]
        return self

    def xform(self, rot=None, t=(0.0, 0.0, 0.0)) -> "Mesh":
        p = self.p if rot is None else self.p @ np.asarray(rot, float).T
        return Mesh(p + np.asarray(t, float), self.f)

    def tris(self) -> int:
        return sum(len(x) - 2 for x in self.f)


def grid(rings, close_u: bool = True, close_v: bool = False) -> Mesh:
    """Skin a sequence of rings (arrays (N, 3)) or poles (arrays (3,)).
    close_u closes each ring; close_v also skins the last ring to the first."""
    pts, idx = [], []
    for r in rings:
        r = np.asarray(r, float)
        start = sum(len(x) for x in pts)
        if r.ndim == 1:
            pts.append(r[None, :])
            idx.append(start)
        else:
            pts.append(r)
            idx.append(list(range(start, start + len(r))))
    faces = []
    pairs = list(zip(idx[:-1], idx[1:])) + ([(idx[-1], idx[0])] if close_v else [])
    for a, b in pairs:
        if isinstance(a, int) and isinstance(b, int):
            continue
        n = len(b) if isinstance(a, int) else len(a)
        span = range(n) if close_u else range(n - 1)
        for j in span:
            k = (j + 1) % n
            if isinstance(a, int):
                faces.append([a, b[k], b[j]])
            elif isinstance(b, int):
                faces.append([a[j], a[k], b])
            else:
                faces.append([a[j], a[k], b[k], b[j]])
    return Mesh(np.vstack(pts), faces)


def orient(m: Mesh) -> Mesh:
    """Make winding consistent per connected component, then outward
    (positive signed volume) for each closed component."""
    edge_faces = defaultdict(list)
    for fi, face in enumerate(m.f):
        for a, b in zip(face, face[1:] + face[:1]):
            edge_faces[(min(a, b), max(a, b))].append(fi)
    seen = [False] * len(m.f)
    faces = [list(x) for x in m.f]

    def has_dir(face, a, b):
        n = len(face)
        return any(face[i] == a and face[(i + 1) % n] == b for i in range(n))

    for s in range(len(faces)):
        if seen[s]:
            continue
        comp, q = [s], deque([s])
        seen[s] = True
        while q:
            fi = q.popleft()
            face = faces[fi]
            for a, b in zip(face, face[1:] + face[:1]):
                for g in edge_faces[(min(a, b), max(a, b))]:
                    if seen[g]:
                        continue
                    if has_dir(faces[g], a, b):
                        faces[g].reverse()
                    seen[g] = True
                    comp.append(g)
                    q.append(g)
        vol = 0.0
        for fi in comp:
            face = faces[fi]
            p0 = m.p[face[0]]
            for i in range(1, len(face) - 1):
                vol += np.dot(p0, np.cross(m.p[face[i]], m.p[face[i + 1]]))
        if vol < 0:
            for fi in comp:
                faces[fi].reverse()
    return Mesh(m.p, faces)


def signed_volume(m: Mesh) -> float:
    vol = 0.0
    for face in m.f:
        p0 = m.p[face[0]]
        for i in range(1, len(face) - 1):
            vol += np.dot(p0, np.cross(m.p[face[i]], m.p[face[i + 1]]))
    return vol / 6.0


def corner_normals(m: Mesh, crease_deg: float = 48.0) -> np.ndarray:
    """faceVarying normals, smoothed across edges flatter than crease_deg."""
    fn = []
    for face in m.f:
        q = m.p[face]
        n = np.cross(q - q.mean(0), np.roll(q, -1, 0) - q.mean(0)).sum(0)
        fn.append(n)
    fn = np.array(fn)
    unit = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
    inc = defaultdict(list)
    for fi, face in enumerate(m.f):
        for v in face:
            inc[v].append(fi)
    cos_c = math.cos(math.radians(crease_deg))
    out = []
    for fi, face in enumerate(m.f):
        for v in face:
            acc = np.zeros(3)
            for g in inc[v]:
                if np.dot(unit[fi], unit[g]) >= cos_c:
                    acc += fn[g]
            nrm = np.linalg.norm(acc)
            out.append(acc / nrm if nrm > 1e-20 else unit[fi])
    return np.array(out)


# --------------------------------------------------------------------------- #
# shape builders
# --------------------------------------------------------------------------- #
def lathe(profile, segs: int, cx: float = 0.0, cy: float = 0.0, closed: bool = False) -> Mesh:
    """Revolve (r, z) profile points about the vertical axis through (cx, cy).
    Profiles from axis to axis give solids; closed=True revolves a closed loop
    (a ring or annulus)."""
    ang = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    c, s = np.cos(ang), np.sin(ang)
    rings = []
    for r, z in profile:
        if r < 1e-9:
            rings.append(np.array([cx, cy, z]))
        else:
            rings.append(np.stack([cx + r * c, cy + r * s, np.full(segs, z)], 1))
    return orient(grid(rings, close_v=closed))


def resample_closed(pts: np.ndarray, n: int) -> np.ndarray:
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0.0, cum[-1], n, endpoint=False)
    return np.stack([np.interp(t, cum, closed[:, k]) for k in range(2)], 1)


def superellipse(a: float, b: float, e: float, n: int, cx=0.0, cy=0.0) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * math.pi, 720, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    x = a * np.sign(c) * np.abs(c) ** (2.0 / e)
    y = b * np.sign(s) * np.abs(s) ** (2.0 / e)
    return resample_closed(np.stack([x, y], 1), n) + np.array([cx, cy])


def circle_hull(circles, n: int) -> np.ndarray:
    """Convex hull outline (CCW) of several circles [(x, y, r), ...]."""
    pts = []
    t = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False)
    for x, y, r in circles:
        pts.append(np.stack([x + r * np.cos(t), y + r * np.sin(t)], 1))
    pts = np.vstack(pts)
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = np.array(lower[:-1] + upper[:-1])
    return resample_closed(hull, n)


def outline_normals(o: np.ndarray) -> np.ndarray:
    d = np.roll(o, -1, 0) - np.roll(o, 1, 0)
    n = np.stack([d[:, 1], -d[:, 0]], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    # make outward: compare with direction from centroid
    if np.sum(np.einsum("ij,ij->i", n, o - o.mean(0))) < 0:
        n = -n
    return n


def extrude_bevel(outline: np.ndarray, z0: float, z1: float, bevel: float, bseg: int = 2) -> Mesh:
    """Convex outline (N, 2) extruded from z0 to z1 with rounded top/bottom edges."""
    nrm = outline_normals(outline)
    ctr = outline.mean(0)

    def ring(inset, z):
        q = outline - nrm * inset
        return np.column_stack([q, np.full(len(q), z)])

    rings = [np.array([ctr[0], ctr[1], z0])]
    for k in range(bseg + 1):
        ph = 0.5 * math.pi * k / bseg
        rings.append(ring(bevel * (1 - math.sin(ph)), z0 + bevel * (1 - math.cos(ph))))
    for k in range(bseg, -1, -1):
        ph = 0.5 * math.pi * k / bseg
        rings.append(ring(bevel * (1 - math.sin(ph)), z1 - bevel * (1 - math.cos(ph))))
    rings.append(np.array([ctr[0], ctr[1], z1]))
    return orient(grid(rings))


def ellipsoid(c, radii, nu: int = 8, nv: int = 5) -> Mesh:
    rings = [np.array([0.0, 0.0, -1.0])]
    for i in range(1, nv):
        ph = -0.5 * math.pi + math.pi * i / nv
        a = np.linspace(0, 2 * math.pi, nu, endpoint=False)
        rings.append(np.stack([math.cos(ph) * np.cos(a), math.cos(ph) * np.sin(a),
                               np.full(nu, math.sin(ph))], 1))
    rings.append(np.array([0.0, 0.0, 1.0]))
    m = grid(rings)
    m.p = m.p * np.asarray(radii) + np.asarray(c)
    return orient(m)


def rot_to(axis) -> np.ndarray:
    """Rotation matrix taking +z to the given axis."""
    z = np.asarray(axis, float)
    z = z / np.linalg.norm(z)
    ref = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(ref, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def bezier(ctrl, n: int) -> np.ndarray:
    ctrl = np.asarray(ctrl, float)
    t = np.linspace(0.0, 1.0, n)[:, None]
    return ((1 - t) ** 3 * ctrl[0] + 3 * (1 - t) ** 2 * t * ctrl[1]
            + 3 * (1 - t) * t ** 2 * ctrl[2] + t ** 3 * ctrl[3])


def tube(path: np.ndarray, radii, sides: int = 8, caps: bool = True) -> Mesh:
    """Circular tube along a 3D polyline with parallel-transport frames."""
    path = np.asarray(path, float)
    radii = np.broadcast_to(np.asarray(radii, float), (len(path),))
    tang = np.gradient(path, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    ref = np.array([0, 0, 1.0]) if abs(tang[0][2]) < 0.9 else np.array([1.0, 0, 0])
    nrm = np.cross(tang[0], ref)
    nrm /= np.linalg.norm(nrm)
    a = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    rings = []
    if caps:
        rings.append(path[0].copy())
    for k, (p, t) in enumerate(zip(path, tang)):
        nrm = nrm - np.dot(nrm, t) * t
        nrm /= np.linalg.norm(nrm)
        bi = np.cross(t, nrm)
        rings.append(p + radii[k] * (np.outer(np.cos(a), nrm) + np.outer(np.sin(a), bi)))
    if caps:
        rings.append(path[-1].copy())
    return orient(grid(rings))


def sheet_sweep(center, thick: float, th0: float, th1: float, segs: int, cx: float, cy: float) -> Mesh:
    """Partial revolution of a thick sheet whose (r, z) centreline is given."""
    c = np.asarray(center, float)
    d = np.gradient(c, axis=0)
    n2 = np.stack([-d[:, 1], d[:, 0]], 1)
    n2 /= np.linalg.norm(n2, axis=1, keepdims=True)
    side_a = c + n2 * thick / 2
    side_b = c - n2 * thick / 2
    loop = np.vstack([side_a, side_b[::-1]])
    m_pts = len(c)
    rings = []
    for th in np.linspace(th0, th1, segs + 1):
        rings.append(np.stack([cx + loop[:, 0] * math.cos(th), cy + loop[:, 0] * math.sin(th), loop[:, 1]], 1))
    mesh = grid(rings, close_u=True)
    nl = len(loop)
    for base in (0, segs * nl):
        for i in range(m_pts - 1):
            mesh.f.append([base + i, base + i + 1, base + 2 * m_pts - 2 - i, base + 2 * m_pts - 1 - i])
    return orient(mesh)


# --------------------------------------------------------------------------- #
# the tool
# --------------------------------------------------------------------------- #
def build_parts() -> dict[str, list[tuple[str, Mesh, str]]]:
    parts: dict[str, list[tuple[str, Mesh, str]]] = defaultdict(list)

    # ---------------- Wrist ----------------
    flange = lathe([(0, 0.0), (0.044, 0.0), (0.0475, 0.0018), (0.0475, 0.0115),
                    (0.045, 0.0145), (0.0, 0.0145)], 32)
    parts["Wrist"].append(("FlangeAdapter", flange, "Anodised"))

    blk_out = superellipse(0.056, 0.048, 4.0, 40)
    block = extrude_bevel(blk_out, 0.012, 0.100, 0.0065, 2)
    parts["Wrist"].append(("Block", block, "Aluminium"))

    band = extrude_bevel(superellipse(0.0585, 0.0505, 4.0, 36), 0.084, 0.093, 0.002, 1)
    parts["Wrist"].append(("AccentBand", band, "Aubergine"))

    panel_out = superellipse(0.038, 0.025, 3.6, 24)
    rx_m90 = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)  # local z -> +y, local y -> -z
    rx_p90 = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # local z -> -y, local y -> +z
    panels, screws, badges, leds = Mesh(), Mesh(), Mesh(), Mesh()
    for sgn, rot in ((1, rx_m90), (-1, rx_p90)):
        pl = extrude_bevel(panel_out, 0.0, 0.0045, 0.0014, 1)
        panels.add(pl.xform(rot, (0.0, sgn * 0.0455, 0.048)))
        for sx in (-0.031, 0.031):
            for sz in (-0.018, 0.018):
                dome = lathe([(0.0035, 0.0), (0.0030, 0.0012), (0.0016, 0.0021), (0.0, 0.0024)], 5)
                screws.add(dome.xform(rot, (sx, sgn * 0.0498, 0.048 + sz)))
        badge = lathe([(0.0, 0.0), (0.0115, 0.0), (0.0118, 0.0012), (0.0100, 0.0022), (0.0, 0.0024)], 14)
        badges.add(badge.xform(rot, (0.010, sgn * 0.0496, 0.048)))
        led = lathe([(0.0, 0.0), (0.0042, 0.0), (0.0035, 0.0018), (0.0, 0.0024)], 10)
        leds.add(led.xform(rot, (-0.021, sgn * 0.0495, 0.048)))
        # leaf-shaped cream inlay on the aubergine badge (stylised Kazam leaf)
        rz_leaf = np.array([[math.cos(0.7), -math.sin(0.7), 0], [math.sin(0.7), math.cos(0.7), 0], [0, 0, 1]])
        leaf = ellipsoid((0.0, 0.0, 0.0), (0.0078, 0.0033, 0.0011), 10, 3).xform(rz_leaf)
        panels.add(leaf.xform(rot, (0.010, sgn * 0.0516, 0.048)))
    parts["Wrist"].append(("SidePanels", orient(panels), "Cream"))
    parts["Wrist"].append(("PanelScrews", screws, "Steel"))
    parts["Wrist"].append(("Badges", badges, "Aubergine"))
    parts["Wrist"].append(("StatusLeds", leds, "StatusLed"))

    # vacuum hose: leaves the block's -x face, loops back up along the wrist
    fit = lathe([(0.0, 0.0), (0.011, 0.0), (0.011, 0.010), (0.0085, 0.013), (0.0085, 0.016), (0.0, 0.016)], 14)
    fit = fit.xform(rot_to((-1, 0, 0)), (-0.050, 0.0, 0.056))
    parts["Wrist"].append(("HoseFitting", fit, "Aluminium"))
    hp = bezier([(-0.064, 0.0, 0.056), (-0.115, 0.0, 0.060), (-0.118, 0.012, -0.005), (-0.094, 0.018, -0.045)], 26)
    hr = 0.0072 + 0.0011 * (np.arange(len(hp)) % 2)  # corrugation
    hose = tube(hp, hr, sides=8)
    parts["Wrist"].append(("VacuumHose", hose, "Rubber"))
    clip = lathe([(0.0, -0.005), (0.0095, -0.005), (0.0098, 0.005), (0.0, 0.005)], 12)
    tan_end = hp[-1] - hp[-3]
    parts["Wrist"].append(("HoseClip", clip.xform(rot_to(tan_end), hp[-2]), "Aubergine"))

    # ---------------- Picker ----------------
    hub = lathe([(0.0, 0.097), (0.046, 0.097), (0.0515, 0.101), (0.0535, 0.112),
                 (0.0505, 0.122), (0.034, 0.1295), (0.016, 0.131), (0.0, 0.131)], 28)
    parts["Picker"].append(("ClawHub", hub, "Anodised"))
    tube_m = lathe([(0.0, 0.124), (0.0125, 0.124), (0.0125, 0.135), (0.0168, 0.1365),
                    (0.0168, 0.1465), (0.0118, 0.148), (0.0118, 0.195), (0.0, 0.195)], 20)
    parts["Picker"].append(("VacuumTube", tube_m, "Aluminium"))
    cup = lathe([(0.0, 0.191), (0.0135, 0.191), (0.0158, 0.1955),
                 (0.0215, 0.2015), (0.0168, 0.2085), (0.0238, 0.2155), (0.0182, 0.2225),
                 (0.0262, 0.2305), (0.0238, 0.2365), (0.0290, 0.2445), (0.0302, 0.2485),
                 (0.0290, PICK_Z), (0.0255, PICK_Z), (0.0195, 0.2470), (0.0, 0.2462)], 20)
    parts["Picker"].append(("SuctionCup", cup, "Rubber"))

    fingers_body, fingers_tip, pins = Mesh(), Mesh(), Mesh()
    ctrl = np.array([(0.050, 0.114), (0.106, 0.124), (0.146, 0.176), (0.1205, 0.2255)])
    K, M = 30, 8
    tk = np.linspace(0.0, 1.0, K)
    rz = bezier(ctrl, K)
    d = np.gradient(rz, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    u = np.linspace(0, 2 * math.pi, M, endpoint=False)
    cu, su = np.cos(u), np.sin(u)
    se_u = np.sign(cu) * np.abs(cu) ** (2 / 3.2)
    se_v = np.sign(su) * np.abs(su) ** (2 / 3.2)
    split = int(0.55 * (K - 1))
    for ang_deg in FINGER_ANGLES_DEG:
        th = math.radians(ang_deg)
        er = np.array([math.cos(th), math.sin(th), 0.0])
        et = np.array([-math.sin(th), math.cos(th), 0.0])
        ez = np.array([0.0, 0.0, 1.0])
        rings = []
        rings.append(rz[0, 0] * er + rz[0, 1] * ez)
        for k in range(K):
            t = tk[k]
            c3 = rz[k, 0] * er + rz[k, 1] * ez
            T = d[k, 0] * er + d[k, 1] * ez
            N_in = -d[k, 1] * er + d[k, 0] * ez
            w = 0.0165 - 0.0055 * t
            h = 0.0085 - 0.003 * t
            v = h * se_v
            if 0.5 <= t <= 0.98:  # gripping ribs on the inner face
                rib = 0.0024 * (0.5 + 0.5 * math.cos(2 * math.pi * 4.0 * (t - 0.5) / 0.48)) ** 2
                v = v + rib * np.clip(se_v, 0, None) ** 2
            ring = c3 + np.outer(w * se_u, et) + np.outer(v, N_in)
            rings.append(ring)
        c_end = rz[-1, 0] * er + rz[-1, 1] * ez
        T_end = d[-1, 0] * er + d[-1, 1] * ez
        N_end = -d[-1, 1] * er + d[-1, 0] * ez
        w_e, h_e = 0.011, 0.0055
        for ext, sc in ((0.45, 0.78), (0.80, 0.42)):
            rings.append(c_end + T_end * h_e * ext + np.outer(sc * w_e * se_u, et) + np.outer(sc * h_e * se_v, N_end))
        rings.append(c_end + T_end * h_e)
        fm = orient(grid(rings))
        # split faces: ring index of a face = its smallest point index // M
        body, tip = Mesh(fm.p), Mesh(fm.p)
        for face in fm.f:
            ring_idx = (min(face) - 1) // M
            (body if ring_idx < split else tip).f.append(face)
        fingers_body.add(_compact(body))
        fingers_tip.add(_compact(tip))
        pin = lathe([(0.0, -0.019), (0.0068, -0.019), (0.0075, -0.017), (0.0075, 0.017),
                     (0.0068, 0.019), (0.0, 0.019)], 10)
        pins.add(pin.xform(rot_to(et), 0.051 * er + 0.113 * ez))
    parts["Picker"].append(("FingerShells", fingers_body, "Cream"))
    parts["Picker"].append(("FingerPads", fingers_tip, "Rubber"))
    parts["Picker"].append(("FingerPins", pins, "Steel"))

    # ---------------- Trimmer ----------------
    arm_out = circle_hull([(0.0, 0.0, 0.031), (TRIM_X, 0.0, 0.041)], 36)
    side_arm = extrude_bevel(arm_out, 0.062, 0.094, 0.006, 2)
    parts["Trimmer"].append(("SideArm", side_arm, "Aubergine"))
    cap = extrude_bevel(circle_hull([(0.072, 0.0, 0.016), (0.112, 0.0, 0.021)], 24), 0.0575, 0.0625, 0.0018, 1)
    parts["Trimmer"].append(("ArmCover", cap, "Cream"))

    prof = [(0.0, 0.090), (0.0335, 0.090), (0.0375, 0.0935), (0.0375, 0.104)]
    for zf in (0.110, 0.120, 0.130):  # cooling fins
        prof += [(0.0378, zf - 0.0012), (0.0408, zf - 0.0008), (0.0408, zf + 0.0008), (0.0378, zf + 0.0012)]
    prof += [(0.0375, 0.170), (0.0335, 0.1785), (0.0215, 0.1855), (0.0, 0.1865)]
    motor = lathe(prof, 26, TRIM_X, 0.0)
    parts["Trimmer"].append(("MotorHousing", motor, "Cream"))
    mband = lathe([(0.0, 0.146), (0.0392, 0.146), (0.0398, 0.152), (0.0392, 0.158), (0.0, 0.158)], 26, TRIM_X, 0.0)
    parts["Trimmer"].append(("MotorBand", mband, "Aubergine"))
    shaft = lathe([(0.0, 0.184), (0.0075, 0.184), (0.0075, 0.2), (0.0, 0.2)], 14, TRIM_X, 0.0)
    parts["Trimmer"].append(("Shaft", shaft, "Steel"))
    spool = lathe([(0.0, 0.1975), (0.029, 0.1975), (0.0405, 0.2035), (0.0445, 0.2125),
                   (0.0435, 0.2195), (0.0365, 0.2215), (0.0365, 0.2275), (0.0445, 0.2295),
                   (0.0460, 0.2350), (0.0405, 0.2410), (0.0225, 0.2435), (0.0185, 0.2475),
                   (0.0, 0.2480)], 26, TRIM_X, 0.0)
    parts["Trimmer"].append(("Spool", spool, "Spool"))
    coil = lathe([(0.0, 0.2208), (0.0392, 0.2208), (0.0402, 0.2245), (0.0392, 0.2282), (0.0, 0.2282)], 26, TRIM_X, 0.0)
    parts["Trimmer"].append(("LineCoil", coil, "Line"))

    eyelets, stubs = Mesh(), Mesh()
    for sgn in (1, -1):
        eyelets.add(ellipsoid((TRIM_X, sgn * 0.0458, 0.2335), (0.0042, 0.0028, 0.0042), 8, 4))
        sp = np.array([(TRIM_X + 0.004 * sgn * s, sgn * (0.046 + 0.062 * s), 0.2335 + 0.0035 * s * s)
                       for s in np.linspace(0, 1, 6)])
        stubs.add(tube(sp, 0.0016, sides=6))
    parts["Trimmer"].append(("Eyelets", eyelets, "Steel"))
    parts["Trimmer"].append(("LineStubs", stubs, "Line"))

    disc = lathe([(0.0462, DISC_Z - 0.0008), (DISC_R - 0.004, DISC_Z - 0.0008), (DISC_R, DISC_Z),
                  (DISC_R - 0.004, DISC_Z + 0.0008), (0.0462, DISC_Z + 0.0008)], 44, TRIM_X, 0.0, closed=True)
    parts["Trimmer"].append(("LineDisc", disc, "LineBlur"))
    rim = lathe([(0.188, DISC_Z - 0.0014), (DISC_R + 0.0015, DISC_Z - 0.0014),
                 (DISC_R + 0.0015, DISC_Z + 0.0014), (0.188, DISC_Z + 0.0014)], 40, TRIM_X, 0.0, closed=True)
    parts["Trimmer"].append(("LineBlurRim", rim, "LineBlurRim"))

    collar = lathe([(0.0, 0.1715), (0.0455, 0.1715), (0.0465, 0.1765), (0.0455, 0.1815), (0.0, 0.1815)], 26, TRIM_X, 0.0)
    parts["Trimmer"].append(("GuardCollar", collar, "Orange"))
    gc = np.array([(0.044, 0.1795), (0.085, 0.1855), (0.14, 0.1925), (0.195, 0.1985),
                   (0.222, 0.2025), (0.2335, 0.2095), (0.2365, 0.2215), (0.2345, 0.2305)])
    guard = sheet_sweep(gc, 0.0042, math.radians(-82), math.radians(82), 24, TRIM_X, 0.0)
    parts["Trimmer"].append(("HalfGuard", guard, "Orange"))
    ribs = Mesh()
    for a_deg in (-45.0, 0.0, 45.0):
        a = math.radians(a_deg)
        er = np.array([math.cos(a), math.sin(a), 0.0])
        rp = np.array([(TRIM_X, 0.0, 0.0) + er * r + np.array([0, 0, z - 0.0042])
                       for r, z in ((0.05, 0.1805), (0.12, 0.1895), (0.20, 0.1985))])
        ribs.add(tube(rp, np.array([0.0030, 0.0026, 0.0018]), sides=6))
    parts["Trimmer"].append(("GuardRibs", ribs, "Orange"))
    return parts


def _compact(m: Mesh) -> Mesh:
    used = sorted({i for face in m.f for i in face})
    remap = {old: new for new, old in enumerate(used)}
    return Mesh(m.p[used], [[remap[i] for i in face] for face in m.f])


# --------------------------------------------------------------------------- #
# USD writing
# --------------------------------------------------------------------------- #
def _material_block(root: str, name: str) -> str:
    rgb, rough, metal, opac, emis = MATERIALS[name]
    lines = [
        f'        def Material "{name}"',
        "        {",
        f"            token outputs:surface.connect = </{root}/Looks/{name}/Surface.outputs:surface>",
        "",
        '            def Shader "Surface"',
        "            {",
        '                uniform token info:id = "UsdPreviewSurface"',
        f"                color3f inputs:diffuseColor = {_v3([_lin3(rgb)])[1:-1]}",
        f"                float inputs:roughness = {_f(rough)}",
        f"                float inputs:metallic = {_f(metal)}",
    ]
    if opac < 1.0:
        lines.append(f"                float inputs:opacity = {_f(opac)}")
    if emis is not None:
        lines.append(f"                color3f inputs:emissiveColor = {_v3([_lin3(emis)])[1:-1]}")
    lines += ["                token outputs:surface", "            }", "        }"]
    return "\n".join(lines)


def _mesh_block(root: str, group: str, name: str, m: Mesh, mat: str) -> str:
    nrm = corner_normals(m)
    lo, hi = m.p.min(0), m.p.max(0)
    col = _lin3(MATERIALS[mat][0])
    ind = 12 * " "
    return "\n".join([
        f'        def Mesh "{name}" (',
        '            prepend apiSchemas = ["MaterialBindingAPI"]',
        "        )",
        "        {",
        f"{ind}float3[] extent = {_v3([lo, hi])}",
        f"{ind}int[] faceVertexCounts = {_ints([len(x) for x in m.f])}",
        f"{ind}int[] faceVertexIndices = {_ints([i for x in m.f for i in x])}",
        f"{ind}rel material:binding = </{root}/Looks/{mat}>",
        f"{ind}normal3f[] normals = {_v3(nrm, 4)} (",
        f'{ind}    interpolation = "faceVarying"',
        f"{ind})",
        f"{ind}point3f[] points = {_v3(m.p)}",
        f"{ind}color3f[] primvars:displayColor = [{_v3([col])[1:-1]}] (",
        f'{ind}    interpolation = "constant"',
        f"{ind})",
        f"{ind}uniform token subdivisionScheme = \"none\"",
        "        }",
    ])


def write_usda(path: pathlib.Path, parts) -> dict:
    root = path.stem
    used = sorted({mat for meshes in parts.values() for _, _, mat in meshes})
    out = [
        "#usda 1.0",
        "(",
        f'    defaultPrim = "{root}"',
        "    metersPerUnit = 1",
        '    upAxis = "Z"',
        '    doc = """Kazam two-in-one end effector (picker + string trimmer). Visual only, no physics.',
        "    Frame = UR flange: origin at the flange centre, +z out of the flange, +x toward the trimmer.",
        '    Pick point (suction lip) at (0, 0, 0.25); trimmer axis at x = 0.13, line disc r = 0.22 at z = 0.24."""',
        ")",
        "",
        f'def Xform "{root}" (',
        '    kind = "component"',
        ")",
        "{",
        '    def Scope "Looks"',
        "    {",
        "\n\n".join(_material_block(root, n) for n in used),
        "    }",
    ]
    tri_total = 0
    lo_all, hi_all = np.full(3, np.inf), np.full(3, -np.inf)
    for group, meshes in parts.items():
        out += ["", f'    def Xform "{group}"', "    {"]
        blocks = []
        for name, m, mat in meshes:
            assert np.isfinite(m.p).all(), name
            tri_total += m.tris()
            lo_all = np.minimum(lo_all, m.p.min(0))
            hi_all = np.maximum(hi_all, m.p.max(0))
            blocks.append(_mesh_block(root, group, name, m, mat))
        out.append("\n\n".join(blocks))
        out.append("    }")
    out += ["}", ""]
    path.write_text("\n".join(out))
    return {"triangles": tri_total, "bbox": [lo_all.round(5).tolist(), hi_all.round(5).tolist()]}


def build(out_dir: pathlib.Path) -> dict:
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = build_parts()
    fname = f"{STEM}.usda"
    info = write_usda(out_dir / fname, parts)
    return {
        "files": [fname],
        "bbox": {fname: info["bbox"]},
        "triangles": {fname: info["triangles"]},
        "root_prim": f"/{STEM}",
        "frame": "UR flange: origin flange centre, +z out of flange, +x toward trimmer",
        "pick_point": [0.0, 0.0, PICK_Z],
        "trimmer_axis_xy": [TRIM_X, 0.0],
        "trimmer_disc": {"radius": DISC_R, "z": DISC_Z},
        "physics": False,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=pathlib.Path,
                    default=pathlib.Path(__file__).resolve().parents[2] / "build" / "estate-assets")
    args = ap.parse_args()
    print(json.dumps(build(args.out), indent=2))
