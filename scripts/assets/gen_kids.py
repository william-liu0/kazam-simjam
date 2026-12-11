"""Two cartoon children (toy-figure style, rounded, friendly) as USD ASCII.

kid_a.usda: 1.10 m, red T-shirt, blue shorts, messy brown hair.
kid_b.usda: 1.25 m, blue jersey with a white "10", dark trousers, blond hair
under a red baseball cap.

Both are posed mid-stride (left leg and right arm forward) so they read as
jogging while the mission slides them along. Origin between the feet on the
ground, facing +x, Z up, metres. The root prim is a KINEMATIC rigid body with
one guide-purpose Cube collider (0.30 x 0.38 x height, centred at half height).

Self-contained (standard library + numpy); deterministic.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

NAME = "kids"

# ----------------------------------------------------------------- helpers


def _lin(hexcol: str) -> tuple[float, float, float]:
    """sRGB hex -> linear RGB."""
    h = hexcol.lstrip("#")
    out = []
    for i in (0, 2, 4):
        c = int(h[i : i + 2], 16) / 255.0
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return tuple(out)  # type: ignore[return-value]


def _sp(x, e):
    return np.sign(x) * np.abs(x) ** e


def _norm(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n < 1e-12, 1.0, n)


def _rot_y(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rot_x(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rot_z(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _frame(n, up=(0.0, 0.0, 1.0)):
    """Rotation whose columns are (side, up-tangent, n): local z -> n."""
    n = _norm(n)
    up = np.asarray(up, float)
    ut = up - np.dot(up, n) * n
    if np.linalg.norm(ut) < 1e-6:
        ut = np.array([1.0, 0, 0]) - n[0] * n
    ut = _norm(ut)
    side = np.cross(ut, n)
    return np.stack([side, ut, n], axis=1)


def _grid(rings, pole0=None, pole1=None, closed=False):
    """Quad grid over rings (nr, nu, 3) wrapping in u; optional poles.

    Rings run from the 'bottom' to the 'top' of the surface and u turns
    counter-clockwise about that direction, so faces point outward.
    """
    nr, nu, _ = rings.shape
    pts = [rings.reshape(-1, 3)]
    faces = []

    def vid(r, i):
        return (r % nr) * nu + (i % nu)

    last = nr if closed else nr - 1
    for r in range(last):
        for i in range(nu):
            faces.append((vid(r, i), vid(r, i + 1), vid(r + 1, i + 1), vid(r + 1, i)))
    base = nr * nu
    if pole0 is not None:
        p0 = base
        pts.append(np.asarray(pole0, float)[None])
        base += 1
        for i in range(nu):
            faces.append((p0, vid(0, i + 1), vid(0, i)))
    if pole1 is not None:
        p1 = base
        pts.append(np.asarray(pole1, float)[None])
        for i in range(nu):
            faces.append((vid(nr - 1, i), vid(nr - 1, i + 1), p1))
    return np.concatenate(pts), faces


def _xf(pts, R=None, t=(0.0, 0.0, 0.0)):
    p = np.asarray(pts, float)
    if R is not None:
        p = p @ np.asarray(R).T
    return p + np.asarray(t, float)


def superellipsoid(center, radii, R=None, nu=20, nv=12, e1=1.0, e2=1.0, radial=None):
    """Superellipsoid (e=1 ellipsoid, e<1 squarer) about local z.

    radial(ph, th) -> multiplier array, for noise-displaced blobs.
    """
    a, b, c = radii
    th = np.linspace(-math.pi / 2, math.pi / 2, nv + 1)[1:-1]
    ph = np.linspace(0, 2 * math.pi, nu, endpoint=False)
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    ct, st = np.cos(TH), np.sin(TH)
    x = a * _sp(ct, e1) * _sp(np.cos(PH), e2)
    y = b * _sp(ct, e1) * _sp(np.sin(PH), e2)
    z = c * _sp(st, e1)
    rings = np.stack([x, y, z], axis=-1)
    if radial is not None:
        rings = rings * radial(PH, TH)[..., None]
    pts, faces = _grid(rings, (0, 0, -c), (0, 0, c))
    return _xf(pts, R, center), faces


def tube(path, radii, nu=12, cap0="round", cap1="round", ncap=3, closed=False, sub=2):
    """Tapered tube along a polyline (Catmull-Rom smoothed) with caps.

    cap: 'round' (hemisphere), 'flat' (disc) or None (open).
    """
    P = np.asarray(path, float)
    r = np.asarray(radii, float)
    if r.ndim == 0:
        r = np.full(len(P), float(r))
    if sub > 1 and len(P) > 2:
        P, r = _catmull(P, r, sub, closed)
    n = len(P)
    if closed:
        T = _norm(np.roll(P, -1, 0) - np.roll(P, 1, 0))
    else:
        T = np.empty_like(P)
        T[1:-1] = P[2:] - P[:-2]
        T[0] = P[1] - P[0]
        T[-1] = P[-1] - P[-2]
        T = _norm(T)
    a = np.array([0.0, 0.0, 1.0]) if abs(T[0][2]) < 0.9 else np.array([1.0, 0, 0])
    N = [_norm(np.cross(T[0], a))]
    for i in range(1, n):
        v = N[-1] - np.dot(N[-1], T[i]) * T[i]
        if np.linalg.norm(v) < 1e-8:
            v = _norm(np.cross(T[i], a))
        N.append(_norm(v))
    N = np.array(N)
    B = np.cross(T, N)
    ph = np.linspace(0, 2 * math.pi, nu, endpoint=False)
    cph, sph = np.cos(ph), np.sin(ph)

    def ring(c, rad, Ni, Bi):
        return c + rad * (cph[:, None] * Ni + sph[:, None] * Bi)

    rings = [ring(P[i], r[i], N[i], B[i]) for i in range(n)]
    pole0 = pole1 = None
    if not closed:
        if cap0 == "round":
            pre = []
            for k in range(1, ncap):
                ang = -math.pi / 2 + k * (math.pi / 2) / ncap
                pre.append(ring(P[0] + T[0] * r[0] * math.sin(ang), r[0] * math.cos(ang), N[0], B[0]))
            rings = pre + rings
            pole0 = P[0] - T[0] * r[0]
        elif cap0 == "flat":
            rings = [ring(P[0], r[0] * 0.85, N[0], B[0])] + rings
            pole0 = P[0] - T[0] * r[0] * 0.08
        if cap1 == "round":
            for k in range(1, ncap):
                ang = k * (math.pi / 2) / ncap
                rings.append(ring(P[-1] + T[-1] * r[-1] * math.sin(ang), r[-1] * math.cos(ang), N[-1], B[-1]))
            pole1 = P[-1] + T[-1] * r[-1]
        elif cap1 == "flat":
            rings.append(ring(P[-1], r[-1] * 0.85, N[-1], B[-1]))
            pole1 = P[-1] + T[-1] * r[-1] * 0.08
    return _grid(np.array(rings), pole0, pole1, closed=closed)


def _catmull(P, r, sub, closed):
    n = len(P)
    outP, outr = [], []
    segs = n if closed else n - 1
    for i in range(segs):
        p0 = P[(i - 1) % n] if closed else P[max(i - 1, 0)]
        p1 = P[i % n]
        p2 = P[(i + 1) % n]
        p3 = P[(i + 2) % n] if closed else P[min(i + 2, n - 1)]
        r1, r2 = r[i % n], r[(i + 1) % n]
        for k in range(sub):
            t = k / sub
            t2, t3 = t * t, t * t * t
            q = 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
            outP.append(q)
            outr.append(r1 + (r2 - r1) * t)
    if not closed:
        outP.append(P[-1])
        outr.append(r[-1])
    return np.array(outP), np.array(outr)


def _compact(pts, faces):
    used = sorted({i for f in faces for i in f})
    remap = {o: n for n, o in enumerate(used)}
    return pts[used], [tuple(remap[i] for i in f) for f in faces]


def _vertex_normals(pts, faces):
    nrm = np.zeros_like(pts)
    for f in faces:
        p = pts[list(f)]
        if len(f) == 3:
            fn = np.cross(p[1] - p[0], p[2] - p[0])
        else:
            fn = np.cross(p[2] - p[0], p[3] - p[1])
        for i in f:
            nrm[i] += fn
    return _norm(nrm)


class Group:
    """Pieces that share one material; becomes one Mesh prim."""

    def __init__(self):
        self.pts: list[np.ndarray] = []
        self.faces: list[tuple] = []
        self.n = 0

    def add(self, piece):
        pts, faces = piece
        self.pts.append(np.asarray(pts, float))
        self.faces.extend(tuple(i + self.n for i in f) for f in faces)
        self.n += len(pts)

    def arrays(self):
        return np.concatenate(self.pts), self.faces


# ------------------------------------------------------------------- figure


def _head_surface(hc, hr, ph_deg, th_deg, out=0.0):
    """Point and normal on the head ellipsoid (+x is the face)."""
    ph, th = math.radians(ph_deg), math.radians(th_deg)
    d = np.array([math.cos(th) * math.cos(ph), math.cos(th) * math.sin(ph), math.sin(th)])
    p = d * np.asarray(hr)
    n = _norm(d / np.asarray(hr))
    return np.asarray(hc) + p + n * out, n


def _limb(root, a1, a2, L1, L2, abduct=0.0, side=1.0):
    """Two-bone chain in the x-z plane, angles from straight down (+ = forward)."""
    def dirv(a):
        a = math.radians(a)
        d = np.array([math.sin(a), 0.0, -math.cos(a)])
        return _rot_x(side * abduct) @ d
    j = np.asarray(root, float) + L1 * dirv(a1)
    e = j + L2 * dirv(a2)
    return j, e


def _hair_shell(hc, hr, hairline, thick, noise, nu=36, nv=26, R=None):
    """Hair cap: head ellipsoid pushed out where th > hairline(ph); faces fully
    under the scalp are dropped."""
    th = np.linspace(-math.pi / 2, math.pi / 2, nv + 1)[1:-1]
    ph = np.linspace(0, 2 * math.pi, nu, endpoint=False)
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    phd = np.degrees((PH + math.pi) % (2 * math.pi) - math.pi)
    hl = hairline(phd)
    thd = np.degrees(TH)
    m = np.clip((thd - hl) / 7.0, 0.0, 1.0)
    m = m * m * (3 - 2 * m)
    mult = 0.975 + m * (thick + noise(PH, TH))
    d = np.stack([np.cos(TH) * np.cos(PH), np.cos(TH) * np.sin(PH), np.sin(TH)], -1)
    rings = d * np.asarray(hr) * mult[..., None]
    top_mult = 0.975 + thick + float(noise(np.array(0.0), np.array(math.pi / 2)))
    pts, faces = _grid(rings, (0, 0, -hr[2] * 0.97), (0, 0, hr[2] * top_mult))
    vis = np.concatenate([m.reshape(-1) > 0.02, [False, True]])
    faces = [f for f in faces if any(vis[i] for i in f)]
    pts, faces = _compact(pts, faces)
    return _xf(pts, R, hc), faces


def _noise_fn(seed, amp, nterms=7):
    rng = np.random.default_rng(seed)
    terms = [(rng.uniform(2, 7), rng.uniform(2, 6), rng.uniform(0, 6.28), rng.uniform(0.5, 1.0)) for _ in range(nterms)]
    tot = sum(t[3] for t in terms)

    def f(PH, TH):
        s = 0.0
        for kp, kt, off, w in terms:
            s = s + w * np.sin(kp * PH + off) * np.cos(kt * TH + off * 0.7)
        return amp * s / tot

    return f


KIDS = {
    "kid_a": dict(
        height=1.10,
        skin="#f2c29b", shirt="#d7262b", trim="#ffffff", legwear="#2d55b5",
        hair="#6b4426", shoe="#273a6e", sole="#f4f4f4", sock="#f7f7f7",
        shorts=True, cap=None, number=None, hair_style="messy", seed=11,
    ),
    "kid_b": dict(
        height=1.25,
        skin="#c98d62", shirt="#2a6fd6", trim="#ffffff", legwear="#2b2d38",
        hair="#e8c560", shoe="#1e1e22", sole="#f2f2f2", sock="#f7f7f7",
        shorts=False, cap="#d8392b", number="10", hair_style="capped", seed=23,
    ),
}


def build_kid(spec):
    """Return {material_name: (pts, faces)} in metres, origin between feet."""
    G: dict[str, Group] = {}
    lean_set: set[str] = set()

    def add(mat, piece, lean=True):
        G.setdefault(mat + ("@lean" if lean else ""), Group()).add(piece)

    # reference figure is ~1 m tall; it is scaled to spec height at the end
    L1 = L2 = 0.18
    ankle_z = 0.066
    fa1, fa2 = 28.0, 8.0          # front (left) leg
    ba1, ba2 = -20.0, -62.0       # back (right) leg
    hip_z = ankle_z + L1 * math.cos(math.radians(fa1)) + L2 * math.cos(math.radians(fa2))
    hip_y = 0.072
    pelvis_c = np.array([0.0, 0.0, hip_z + 0.03])
    lean = _rot_y(7.0)

    def leanp(p):
        return (np.asarray(p) - pelvis_c) @ lean.T + pelvis_c

    # ---- legs
    legs = {}
    for side, (a1, a2) in ((1.0, (fa1, fa2)), (-1.0, (ba1, ba2))):
        hip = np.array([0.0, side * hip_y, hip_z])
        knee, ankle = _limb(hip, a1, a2, L1, L2)
        legs[side] = (hip, knee, ankle)
        mid = (hip + knee) / 2
        path = [hip + np.array([0, 0, 0.03]), mid, knee, (knee + ankle) / 2, ankle + np.array([0, 0, 0.01])]
        if spec["shorts"]:
            add("Skin", tube(path, [0.054, 0.052, 0.046, 0.042, 0.038], nu=12), lean=False)
            # short leg over the thigh, flat hem
            sp = [hip + np.array([0, 0, 0.05]), hip + 0.45 * (knee - hip), hip + 0.62 * (knee - hip)]
            add("Legwear", tube(sp, [0.068, 0.066, 0.064], nu=14, cap0="round", cap1="flat", sub=1), lean=False)
            # sock
            sk = [ankle + np.array([0, 0, -0.005]), ankle + 0.3 * (knee - ankle)]
            add("Sock", tube(sk, [0.043, 0.044], nu=12, cap0=None, cap1="flat", sub=1), lean=False)
        else:
            add("Legwear", tube(path, [0.062, 0.060, 0.054, 0.050, 0.048], nu=12), lean=False)
            cuff = [ankle + np.array([0, 0, 0.0]), ankle + 0.12 * (knee - ankle)]
            add("Legwear", tube(cuff, [0.053, 0.053], nu=12, cap0="flat", cap1="flat", sub=1), lean=False)

    # ---- shoes (foot frame: x forward, origin at ankle)
    def shoe_parts():
        body = superellipsoid((0.032, 0, -0.028), (0.088, 0.046, 0.034), nu=16, nv=8, e1=0.6, e2=0.75)
        toe = superellipsoid((0.075, 0, -0.035), (0.05, 0.044, 0.03), nu=12, nv=6)
        sole = superellipsoid((0.034, 0, -0.054), (0.094, 0.05, 0.013), nu=16, nv=5, e1=0.35, e2=0.7)
        tongue = superellipsoid((0.045, 0, -0.008), (0.04, 0.03, 0.014), _rot_y(-25), nu=8, nv=4)
        return [("Shoe", body), ("Shoe", toe), ("Sole", sole), ("Sole", tongue)]

    feet_x = []
    for side, (hip, knee, ankle) in legs.items():
        parts = shoe_parts()
        if side > 0:
            pitch = -4.0  # heel-strike, toe slightly up
        else:
            # push-off: pitch toes down until the sole just touches the ground
            pitch = 0.0
            for cand in np.linspace(0, 80, 161):
                Rr = _rot_y(cand)
                zmin = min(float((_xf(p, Rr, ankle))[:, 2].min()) for _, (p, _f) in parts)
                if zmin <= 0.0:
                    pitch = cand
                    break
        Rr = _rot_y(pitch)
        for mat, (p, f) in parts:
            add(mat, (_xf(p, Rr, ankle), f), lean=False)
        feet_x.append(ankle[0] + 0.03)

    # ---- pelvis / shorts
    add("Legwear", superellipsoid(pelvis_c, (0.098, 0.135, 0.085), nu=20, nv=10, e1=0.75, e2=0.85), lean=False)

    # ---- torso (T-shirt)
    torso_c = np.array([0.0, 0.0, hip_z + 0.19])
    tr = (0.108, 0.150, 0.165)
    te1, te2 = 0.6, 0.8

    def torso_radial(PH, TH):
        # slightly wider chest, gentle tummy
        return 1.0 + 0.04 * np.sin(TH) - 0.0 * PH

    add("Shirt", superellipsoid(torso_c, tr, nu=22, nv=14, e1=te1, e2=te2, radial=torso_radial))
    # waist hem
    hem_z = torso_c[2] - tr[2] * 0.78
    ang = np.linspace(0, 2 * math.pi, 16, endpoint=False)
    loop = np.stack([0.104 * np.cos(ang), 0.138 * np.sin(ang), np.full_like(ang, hem_z)], -1)
    add("Shirt", tube(loop, 0.013, nu=6, closed=True, sub=1))
    # collar
    top_z = torso_c[2] + tr[2] * 1.02
    loop = np.stack([0.046 * np.cos(ang), 0.05 * np.sin(ang), np.full_like(ang, top_z - 0.012)], -1)
    add("Trim", tube(loop, 0.012, nu=6, closed=True, sub=1))

    # ---- neck and head
    add("Skin", tube([[0, 0, top_z - 0.04], [0, 0, top_z + 0.035]], [0.042, 0.04], nu=12, cap0=None, cap1=None, sub=1))
    hr = (0.130, 0.128, 0.136)
    hc = np.array([0.006, 0.0, top_z + 0.03 + hr[2] * 0.85])
    add("Skin", superellipsoid(hc, hr, nu=26, nv=16, e1=0.95, e2=1.0))
    # ears
    for s in (1, -1):
        p, n = _head_surface(hc, hr, 90 * s, -4, out=-0.004)
        add("Skin", superellipsoid(p, (0.022, 0.032, 0.012), _frame(n), nu=8, nv=6))
    # nose
    p, n = _head_surface(hc, hr, 0, -9, out=-0.003)
    add("Skin", superellipsoid(p, (0.017, 0.015, 0.014), _frame(n), nu=10, nv=6))
    # eyes: glossy black ovals with a white catch-light
    for s in (1, -1):
        p, n = _head_surface(hc, hr, 25 * s, 2, out=-0.002)
        add("Eye", superellipsoid(p, (0.019, 0.028, 0.008), _frame(n), nu=12, nv=6))
        q, n2 = _head_surface(hc, hr, 25 * s - 4 * s, 8, out=0.005)
        add("White", superellipsoid(q, (0.006, 0.006, 0.003), _frame(n2), nu=6, nv=4))
        # eyebrow arc
        brow = []
        for k in np.linspace(-1, 1, 6):
            bp, _ = _head_surface(hc, hr, 25 * s + 9 * k, 17 - 2 * k * k - 1.2 * k * s, out=0.0)
            brow.append(bp)
        add("Brow", tube(brow, 0.0055, nu=6, ncap=2, sub=1))
        # blush
        p, n = _head_surface(hc, hr, 43 * s, -14, out=-0.002)
        add("Blush", superellipsoid(p, (0.024, 0.016, 0.005), _frame(n), nu=10, nv=4))
    # smile
    smile = []
    for k in np.linspace(-1, 1, 9):
        sp_, _ = _head_surface(hc, hr, 24 * k, -26 + 7 * k * k, out=0.0)
        smile.append(sp_)
    add("Mouth", tube(smile, 0.0065, nu=6, ncap=2, sub=1))

    # ---- hair
    rng_seed = spec["seed"]
    if spec["hair_style"] == "messy":
        def hairline(phd):
            base = 0.75 + 28.5 * np.cos(np.radians(phd)) - 7.25 * np.cos(2 * np.radians(phd))
            front = np.clip(np.cos(np.radians(phd)) * 1.6 - 0.6, 0, 1)
            fringe = 9.0 * front * np.abs(np.sin(np.radians(phd) * 7.0)) ** 0.7
            return base - 8.0 * front + fringe

        add("Hair", _hair_shell(hc, hr, hairline, 0.085, _noise_fn(rng_seed, 0.05), nu=30, nv=22))
        # tufts on the crown
        rng = np.random.default_rng(rng_seed)
        for k in range(7):
            ph = rng.uniform(-150, 150) + 180 * (k % 2)
            th = rng.uniform(55, 80)
            base, n = _head_surface(hc, hr * np.array(1.04), ph, th)
            tipdir = _norm(n + np.array([-0.5, 0, 0.3]) + rng.normal(0, 0.25, 3))
            ln = rng.uniform(0.04, 0.06)
            mid = base + tipdir * ln * 0.5 + np.array([-0.01, 0, 0.0])
            add("Hair", tube([base - n * 0.01, mid, base + tipdir * ln], [0.018, 0.012, 0.003], nu=8, cap1="round", ncap=2, sub=2))
    else:
        def hairline(phd):
            base = -2.0 + 22.0 * np.cos(np.radians(phd)) - 6.0 * np.cos(2 * np.radians(phd))
            back = np.clip(-np.cos(np.radians(phd)), 0, 1)
            locks = 7.0 * back * np.abs(np.sin(np.radians(phd) * 9.0))
            return base - locks

        add("Hair", _hair_shell(hc, hr, hairline, 0.06, _noise_fn(rng_seed, 0.025), nu=28, nv=18))
        # cap crown: rows from the cap line to the top, first row tucked in
        nu = 28
        ph = np.linspace(0, 2 * math.pi, nu, endpoint=False)
        phd = np.degrees((ph + math.pi) % (2 * math.pi) - math.pi)
        capline = 6.0 + 20.0 * np.cos(np.radians(phd)) * 0.5 + 10.0 * np.cos(np.radians(phd))
        rows = []
        vs = [0.0, 0.0, 0.1, 0.25, 0.42, 0.6, 0.76, 0.9]
        for j, v in enumerate(vs):
            th = np.radians(capline + v * (90 - capline))
            mult = 0.985 if j == 0 else 1.085 - 0.01 * v
            d = np.stack([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), np.sin(th)], -1)
            rows.append(d * np.asarray(hr) * mult)
        rows = np.array(rows)
        pts, faces = _grid(rows, None, (0, 0, hr[2] * 1.075))
        add("Cap", (_xf(pts, None, hc), faces))
        # brim, drooping slightly, partly inside the crown
        p, n = _head_surface(hc, hr, 0, capline[0] - 1, out=0.0)
        Rb = _rot_y(14.0)
        add("Cap", superellipsoid(p + np.array([0.05, 0, -0.004]), (0.075, 0.105, 0.0085), Rb, nu=20, nv=5, e1=0.6, e2=0.9))
        # button on top
        add("Cap", superellipsoid(hc + np.array([0, 0, hr[2] * 1.07]), (0.012, 0.012, 0.008), nu=10, nv=6))

    # ---- arms (right arm forward, left arm back), short sleeves, round hands
    sh_z = torso_c[2] + 0.105
    for side, (a1, a2) in ((-1.0, (42.0, 92.0)), (1.0, (-34.0, 18.0))):
        shoulder = np.array([0.0, side * 0.148, sh_z])
        elbow, wrist = _limb(shoulder, a1, a2, 0.135, 0.12, abduct=10.0, side=side)
        path = [shoulder, (shoulder + elbow) / 2, elbow, (elbow + wrist) / 2, wrist]
        add("Skin", tube(path, [0.042, 0.04, 0.036, 0.034, 0.032], nu=10))
        sl = [shoulder + np.array([0, 0, 0.004]), shoulder + 0.5 * (elbow - shoulder), shoulder + 0.62 * (elbow - shoulder)]
        add("Shirt", tube(sl, [0.058, 0.055, 0.053], nu=12, cap0="round", cap1="flat", sub=1))
        fd = _norm(wrist - elbow)
        hcen = wrist + fd * 0.03
        add("Skin", superellipsoid(hcen, (0.036, 0.042, 0.046), _frame(fd, up=(0, side, 0)), nu=10, nv=6))
        # thumb
        tdir = _norm(fd * 0.4 + np.array([0.0, -side, 0.0]) * -0.2 + np.array([0.6, 0, 0.5]))
        add("Skin", tube([hcen, hcen + tdir * 0.042], [0.014, 0.012], nu=8, ncap=2, sub=1))

    # ---- number on the jersey (front small, back large)
    if spec["number"]:
        def on_torso(y, z, front):
            zz = (z - torso_c[2]) / tr[2]
            base = max(1e-6, 1 - abs(zz) ** (2 / te1)) ** (te1 / te2) - abs(y / tr[1]) ** (2 / te2)
            x = tr[0] * max(base, 1e-6) ** (te2 / 2)
            rad = 1.0 + 0.04 * zz  # matches torso_radial (sin(th) ~ zz)
            return np.array([(x * rad - 0.35 * rt) * (1 if front else -1), y * rad, z])

        def glyphs(text, cx, cz, w, h, gap, front):
            out = []
            total = len(text) * w + (len(text) - 1) * gap
            dirs = 1 if front else -1  # reading direction along y
            for i, ch in enumerate(text):
                c0 = -total / 2 + w / 2 + i * (w + gap)
                gy = cx + dirs * c0
                if ch == "1":
                    out.append(([(gy, cz - h / 2), (gy, cz + h / 2)], False))
                    out.append(([(gy - dirs * w * 0.35, cz + h * 0.25), (gy, cz + h / 2)], False))
                elif ch == "0":
                    a = np.linspace(0, 2 * math.pi, 16, endpoint=False)
                    out.append(([(gy + w / 2 * math.cos(t), cz + h / 2 * math.sin(t)) for t in a], True))
            return out

        for front, (w, h, rt, cz) in ((True, (0.045, 0.07, 0.0075, torso_c[2] + 0.04)), (False, (0.07, 0.12, 0.009, torso_c[2] + 0.01))):
            for strokes, closed in glyphs(spec["number"], 0.0, cz, w, h, w * 0.35, front):
                pts3 = [on_torso(y, z, front) for y, z in strokes]
                if closed:
                    add("Number", tube(pts3, rt, nu=6, closed=True, sub=1))
                else:
                    add("Number", tube(pts3, rt, nu=6, ncap=2, sub=1))

    # ---- assemble: lean the upper body, centre between the feet, scale
    out = {}
    shift = np.array([-(feet_x[0] + feet_x[1]) / 2, 0.0, 0.0])
    for key, g in G.items():
        mat, _, leanflag = key.partition("@")
        pts, faces = g.arrays()
        if leanflag:
            pts = leanp(pts)
        pts = pts + shift
        if mat in out:
            p0, f0 = out[mat]
            off = len(p0)
            out[mat] = (np.concatenate([p0, pts]), f0 + [tuple(i + off for i in f) for f in faces])
        else:
            out[mat] = (pts, faces)
    zmax = max(float(p[:, 2].max()) for p, _ in out.values())
    zmin = min(float(p[:, 2].min()) for p, _ in out.values())
    s = spec["height"] / (zmax - zmin)
    for mat in out:
        p, f = out[mat]
        p = p.copy()
        p[:, 2] -= zmin
        out[mat] = (p * s, f)
    del lean_set
    return out


# ---------------------------------------------------------------- USD writer

MATS = {
    # name: (spec key or hex, roughness, metallic)
    "Skin": ("skin", 0.55, 0.0),
    "Shirt": ("shirt", 0.8, 0.0),
    "Trim": ("trim", 0.8, 0.0),
    "Legwear": ("legwear", 0.85, 0.0),
    "Hair": ("hair", 0.6, 0.0),
    "Shoe": ("shoe", 0.5, 0.0),
    "Sole": ("sole", 0.7, 0.0),
    "Sock": ("sock", 0.9, 0.0),
    "Cap": ("cap", 0.7, 0.0),
    "Number": ("#fafafa", 0.6, 0.0),
    "Eye": ("#141418", 0.15, 0.0),
    "White": ("#ffffff", 0.2, 0.0),
    "Brow": ("#3a2516", 0.7, 0.0),
    "Mouth": ("#6e2a2a", 0.5, 0.0),
    "Blush": ("#f3999a", 0.6, 0.0),
}


def _f(x):
    s = f"{x:.5f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _v3(a):
    return "[" + ", ".join(f"({_f(p[0])}, {_f(p[1])}, {_f(p[2])})" for p in a) + "]"


def _write_kid(name, spec, out_dir: pathlib.Path):
    parts = build_kid(spec)
    H = spec["height"]
    root = name
    L = []
    L.append("#usda 1.0")
    L.append("(")
    L.append(f'    defaultPrim = "{root}"')
    L.append("    metersPerUnit = 1")
    L.append('    upAxis = "Z"')
    L.append(f'    doc = "Kazam estate: cartoon child {name}, {H:.2f} m, origin between the feet, facing +x. Generated by scripts/assets/gen_kids.py"')
    L.append(")")
    L.append("")
    L.append(f'def Xform "{root}" (')
    L.append('    prepend apiSchemas = ["PhysicsRigidBodyAPI"]')
    L.append(")")
    L.append("{")
    L.append("    bool physics:kinematicEnabled = 1")
    L.append("    bool physics:rigidBodyEnabled = 1")
    L.append("")
    L.append('    def Scope "Looks"')
    L.append("    {")
    for mat in parts:
        key, rough, metal = MATS[mat]
        col = _lin(key if key.startswith("#") else spec[key])
        L.append(f'        def Material "{mat}"')
        L.append("        {")
        L.append(f"            token outputs:surface.connect = </{root}/Looks/{mat}/Surface.outputs:surface>")
        L.append("")
        L.append('            def Shader "Surface"')
        L.append("            {")
        L.append('                uniform token info:id = "UsdPreviewSurface"')
        L.append(f"                color3f inputs:diffuseColor = ({_f(col[0])}, {_f(col[1])}, {_f(col[2])})")
        L.append(f"                float inputs:roughness = {rough}")
        L.append(f"                float inputs:metallic = {metal}")
        L.append("                token outputs:surface")
        L.append("            }")
        L.append("        }")
    L.append("    }")
    L.append("")
    L.append('    def Xform "Figure"')
    L.append("    {")
    tri_total = 0
    allpts = []
    for mat, (pts, faces) in parts.items():
        assert np.isfinite(pts).all()
        nrm = _vertex_normals(pts, faces)
        counts = [len(f) for f in faces]
        tri_total += sum(c - 2 for c in counts)
        idx = [i for f in faces for i in f]
        col = _lin(MATS[mat][0] if MATS[mat][0].startswith("#") else spec[MATS[mat][0]])
        lo, hi = pts.min(0), pts.max(0)
        allpts.append(pts)
        L.append(f'        def Mesh "{mat}" (')
        L.append('            prepend apiSchemas = ["MaterialBindingAPI"]')
        L.append("        )")
        L.append("        {")
        L.append("            uniform bool doubleSided = 0")
        L.append(f"            float3[] extent = [({_f(lo[0])}, {_f(lo[1])}, {_f(lo[2])}), ({_f(hi[0])}, {_f(hi[1])}, {_f(hi[2])})]")
        L.append("            int[] faceVertexCounts = [" + ", ".join(map(str, counts)) + "]")
        L.append("            int[] faceVertexIndices = [" + ", ".join(map(str, idx)) + "]")
        L.append(f"            rel material:binding = </{root}/Looks/{mat}>")
        L.append("            normal3f[] normals = " + _v3(nrm) + ' (')
        L.append('                interpolation = "vertex"')
        L.append("            )")
        L.append("            point3f[] points = " + _v3(pts))
        L.append(f"            color3f[] primvars:displayColor = [({_f(col[0])}, {_f(col[1])}, {_f(col[2])})] (")
        L.append('                interpolation = "constant"')
        L.append("            )")
        L.append('            uniform token subdivisionScheme = "none"')
        L.append("        }")
    L.append("    }")
    L.append("")
    L.append('    def Cube "Collider" (')
    L.append('        prepend apiSchemas = ["PhysicsCollisionAPI"]')
    L.append("    )")
    L.append("    {")
    L.append("        double size = 1")
    L.append('        uniform token purpose = "guide"')
    L.append(f"        float3[] extent = [(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)]")
    L.append(f"        double3 xformOp:translate = (0, 0, {_f(H / 2)})")
    L.append(f"        float3 xformOp:scale = (0.3, 0.38, {_f(H)})")
    L.append('        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]')
    L.append("    }")
    L.append("}")
    L.append("")
    path = out_dir / f"{name}.usda"
    path.write_text("\n".join(L))
    P = np.concatenate(allpts)
    lo, hi = P.min(0), P.max(0)
    return path.name, [[round(float(v), 4) for v in lo], [round(float(v), 4) for v in hi]], tri_total


def build(out_dir: pathlib.Path) -> dict:
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files, bbox, tris = [], {}, {}
    for name, spec in KIDS.items():
        fn, bb, nt = _write_kid(name, spec, out_dir)
        files.append(fn)
        bbox[fn] = bb
        tris[fn] = nt
    return {
        "files": files,
        "bbox": bbox,
        "triangles": tris,
        "root_prims": {f: f[:-5] for f in files},
        "physics": "root is a kinematic rigid body; one guide-purpose Cube collider 0.30 x 0.38 x height",
        "origin": "between the feet on the ground, facing +x",
    }


if __name__ == "__main__":
    repo = pathlib.Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=pathlib.Path, default=repo / "build" / "estate-assets")
    args = ap.parse_args()
    manifest = build(args.out)
    json.dump(manifest, sys.stdout, indent=2)
    print()
