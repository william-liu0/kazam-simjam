"""Generate fountain.usda: a classical three-tier weathered limestone garden fountain.

Octagonal basin (corner radius 2.2 m, moulded rim 0.55 m high) holding a glossy
translucent water surface with ripple rings, a lathed baluster pedestal, a lobed
second bowl (r 1.0 m, rim at 1.4 m), a third bowl (r 0.5 m, rim at 2.2 m) and a
pineapple finial with a small umbrella jet (top about 2.84 m). Water overflows
both bowls as a thin translucent sheet plus individual strands, and lands in
foam rings. Stone uses a procedurally generated tileable limestone texture
(fountain_limestone.png) with per-part tint.

Origin: centre of the basin on the ground (z = 0), Z up, metres, +x faces a flat
side of the octagon. Root prim: /fountain. Static scenery (no physics authored).

Standalone: uv run --with numpy python scripts/assets/gen_fountain.py [--out DIR]
"""
from __future__ import annotations

import argparse
import math
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

NAME = "fountain"
TEX_NAME = "fountain_limestone.png"

# Dimensions (estate.FOUNTAIN overrides if present).
BASIN_R = 2.2        # octagon corner radius
RIM_H = 0.55
BOWL2_R, BOWL2_Z = 1.0, 1.4
BOWL3_R, BOWL3_Z = 0.5, 2.2

try:  # optional shared source of truth
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from kazam import estate as _estate  # type: ignore

    _F = getattr(_estate, "FOUNTAIN", None)
    if isinstance(_F, dict):
        BASIN_R = float(_F.get("basin_radius", BASIN_R))
        RIM_H = float(_F.get("rim_height", RIM_H))
except Exception:  # noqa: BLE001 - estate.py may be absent or half-written
    pass


# ----------------------------------------------------------------- colour utils
def srgb_to_linear(c):
    c = np.asarray(c, dtype=float)
    if c.max() > 1.0:
        c = c / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# ----------------------------------------------------------------- PNG writer
def write_png(path: Path, img: np.ndarray) -> None:
    img = np.clip(img, 0, 255).astype(np.uint8)
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def tile_noise(rng, size, gx, gy):
    """Periodic value noise (size x size) with gx x gy lattice cells, values 0..1."""
    grid = rng.random((gy, gx))
    x = np.arange(size) * gx / size
    y = np.arange(size) * gy / size
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    fx = x - x0
    fy = y - y0
    fx = fx * fx * (3 - 2 * fx)
    fy = fy * fy * (3 - 2 * fy)
    x1 = (x0 + 1) % gx
    y1 = (y0 + 1) % gy
    a = grid[np.ix_(y0, x0)]
    b = grid[np.ix_(y0, x1)]
    c = grid[np.ix_(y1, x0)]
    d = grid[np.ix_(y1, x1)]
    fx = fx[None, :]
    fy = fy[:, None]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def make_limestone(size=512, seed=7):
    rng = np.random.default_rng(seed)
    n = np.zeros((size, size))
    amp_sum = 0.0
    for g, a in ((4, 1.0), (8, 0.6), (16, 0.4), (32, 0.25), (64, 0.15), (128, 0.08)):
        n += a * tile_noise(rng, size, g, g)
        amp_sum += a
    n /= amp_sum                                    # ~0.5 mean
    base = np.array([203, 195, 176], float)       # warm limestone (sRGB)
    dark = np.array([142, 137, 124], float)
    img = base[None, None] * (1 - 0.0) + 0 * dark
    t = np.clip((n - 0.5) * 2.2, -1, 1)
    img = base + t[..., None] * np.array([22, 21, 18])
    # vertical weathering streaks (image rows = v = down the profile)
    s = tile_noise(rng, size, 96, 3) * tile_noise(rng, size, 24, 2)
    streak = np.clip((s - 0.32) * 3.0, 0, 1)
    img = img * (1 - 0.30 * streak[..., None]) + dark * 0.30 * streak[..., None]
    # lichen blotches (yellow-grey-green) and dark pits
    lic = tile_noise(rng, size, 20, 20) * 0.6 + tile_noise(rng, size, 48, 48) * 0.4
    lm = np.clip((lic - 0.66) * 6.0, 0, 1)[..., None]
    img = img * (1 - 0.55 * lm) + np.array([168, 170, 128]) * 0.55 * lm
    pits = tile_noise(rng, size, 128, 128)
    pm = np.clip((pits - 0.80) * 8.0, 0, 1)[..., None]
    img = img * (1 - 0.35 * pm) + np.array([105, 101, 92]) * 0.35 * pm
    # fine grain
    img += (rng.random((size, size, 1)) - 0.5) * 10
    return img


# ----------------------------------------------------------------- geometry
class Mesh:
    def __init__(self, name, points, counts, indices, material, uv=None,
                 double_sided=False, color=(0.6, 0.6, 0.6), crease=40.0):
        self.name = name
        self.points = np.asarray(points, float)
        self.counts = np.asarray(counts, int)
        self.indices = np.asarray(indices, int)
        self.material = material
        self.uv = None if uv is None else np.asarray(uv, float)
        self.double_sided = double_sided
        self.color = color
        self.normals = facevarying_normals(self.points, self.counts, self.indices, crease)

    @property
    def triangles(self):
        return int(np.sum(self.counts - 2))


def facevarying_normals(P, counts, idx, crease_deg):
    nf = len(counts)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    face_of = np.repeat(np.arange(nf), counts)
    # Newell face normals (area weighted)
    nxt = np.arange(len(idx)) + 1
    ends = starts + counts
    nxt[ends - 1] = starts
    a = P[idx]
    b = P[idx[nxt]]
    cr = np.cross(a, b)
    fn = np.zeros((nf, 3))
    np.add.at(fn, face_of, cr)
    fn *= 0.5
    ln = np.linalg.norm(fn, axis=1)
    fu = fn / np.maximum(ln, 1e-12)[:, None]
    # weld coincident vertices (seams) for adjacency
    key = np.round(P / 1e-5).astype(np.int64)
    _, wid = np.unique(key, axis=0, return_inverse=True)
    wid = wid.reshape(-1)
    w_fv = wid[idx]
    order = np.argsort(w_fv, kind="stable")
    ws = w_fv[order]
    fs = face_of[order]
    nw = wid.max() + 1
    deg = np.bincount(ws, minlength=nw)
    maxdeg = deg.max()
    first = np.concatenate([[0], np.cumsum(deg)[:-1]])
    slot = np.arange(len(ws)) - first[ws]
    adj = -np.ones((nw, maxdeg), int)
    adj[ws, slot] = fs
    # dedupe faces that hit the same welded vertex twice (degenerate quads)
    cand = adj[w_fv]                                  # (nfv, maxdeg)
    valid = cand >= 0
    cand_c = np.where(valid, cand, 0)
    dots = np.einsum("kj,kmj->km", fu[face_of], fu[cand_c])
    cosc = math.cos(math.radians(crease_deg))
    use = valid & (dots >= cosc)
    # remove duplicate face ids in a row
    srt = np.sort(np.where(use, cand, -1), axis=1)
    dup = np.zeros_like(use)
    dup[:, 1:] = (srt[:, 1:] == srt[:, :-1]) & (srt[:, 1:] >= 0)
    srt_valid = (srt >= 0) & ~dup
    acc = np.einsum("km,kmj->kj", srt_valid.astype(float), fn[np.where(srt >= 0, srt, 0)])
    l2 = np.linalg.norm(acc, axis=1)
    bad = l2 < 1e-12
    acc[bad] = fu[face_of][bad]
    return acc / np.maximum(np.linalg.norm(acc, axis=1), 1e-12)[:, None]


def dedupe(pts, eps=1e-6):
    out = [pts[0]]
    for p in pts[1:]:
        if abs(p[0] - out[-1][0]) > eps or abs(p[1] - out[-1][1]) > eps:
            out.append(p)
    return out


def arc(cx, cz, r, a0, a1, n):
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
             cz + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def lathe(profile, nseg, octagon=False, lobes=0, lobe_amp=0.0, lobe_weight=None,
          tile=0.7, flip=False, uv=True, theta0=0.0):
    """Revolve a (d, z) profile around Z. Returns points, counts, indices, uv.

    octagon: d is the distance from the axis to the face plane (exact polygon offset),
    faces point at theta = k*45 deg. lobes: radial modulation (1 + amp*w*cos(lobes*theta)).
    """
    prof = np.asarray(dedupe(profile), float)
    npf = len(prof)
    th = theta0 + np.arange(nseg + 1) * 2 * math.pi / nseg
    if octagon:
        phi = (th + math.pi / 8) % (math.pi / 4) - math.pi / 8
        k = 1.0 / np.cos(phi)
    else:
        k = np.ones_like(th)
    w = np.zeros(npf) if lobe_weight is None else np.asarray(lobe_weight, float)
    d = prof[:, 0][:, None] * k[None, :]
    if lobes:
        d = d * (1 + lobe_amp * w[:, None] * np.cos(lobes * th)[None, :])
    X = d * np.cos(th)[None, :]
    Y = d * np.sin(th)[None, :]
    Z = np.repeat(prof[:, 1][:, None], nseg + 1, axis=1)
    pts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
    cols = nseg + 1
    i, j = np.meshgrid(np.arange(npf - 1), np.arange(nseg), indexing="ij")
    v00 = (i * cols + j).ravel()
    v01 = (i * cols + j + 1).ravel()
    v11 = ((i + 1) * cols + j + 1).ravel()
    v10 = ((i + 1) * cols + j).ravel()
    quads = np.stack([v00, v01, v11, v10], axis=1)
    if flip:
        quads = quads[:, ::-1]
    counts = np.full(len(quads), 4)
    uvs = None
    if uv:
        seg = np.linalg.norm(np.diff(prof, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)]) / tile
        rmax = max(prof[:, 0].max(), 0.05)
        urep = max(1, round(2 * math.pi * rmax / tile))
        U = np.repeat((np.arange(cols) / nseg * urep)[None, :], npf, axis=0)
        V = np.repeat(-s[:, None], cols, axis=1)
        uvs = np.stack([U, V], axis=-1).reshape(-1, 2)
    return pts, counts, quads.ravel(), uvs


def tube(path, half_w, half_t, sides=6, theta=0.0, flip=False):
    """Flattened tube along a polyline lying in the vertical plane at azimuth theta.
    half_w: tangential half-widths per path point; half_t: half-thickness per point."""
    path = np.asarray(path, float)
    n = len(path)
    T = np.gradient(path, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1), 1e-12)[:, None]
    S = np.array([-math.sin(theta), math.cos(theta), 0.0])
    N = np.cross(S[None, :], T)
    N /= np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]
    ph = np.arange(sides) * 2 * math.pi / sides
    hw = np.asarray(half_w, float)[:, None, None]
    ht = np.asarray(half_t, float)[:, None, None]
    ring = (path[:, None, :] + hw * np.cos(ph)[None, :, None] * S[None, None, :]
            + ht * np.sin(ph)[None, :, None] * N[:, None, :])
    pts = ring.reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(sides), indexing="ij")
    jn = (j + 1) % sides
    q = np.stack([(i * sides + j).ravel(), ((i + 1) * sides + j).ravel(),
                  ((i + 1) * sides + jn).ravel(), (i * sides + jn).ravel()], axis=1)
    if flip:
        q = q[:, ::-1]
    return pts, np.full(len(q), 4), q.ravel()


def merge(parts):
    P, C, I = [], [], []
    off = 0
    for p, c, i in parts:
        P.append(p)
        C.append(c)
        I.append(np.asarray(i) + off)
        off += len(p)
    return np.concatenate(P), np.concatenate(C), np.concatenate(I)


# ----------------------------------------------------------------- the fountain
def build_meshes():
    meshes = []
    rng = np.random.default_rng(42)
    ap = BASIN_R * math.cos(math.pi / 8)          # octagon apothem (2.033)
    sR = ap / 2.033                                # scale profile if basin size changes
    hs = RIM_H / 0.55

    # --- basin (octagonal, moulded rim) -----------------------------------
    def B(d, z):
        return (d * sR, z * hs)

    prof = [B(2.033, 0.0), B(2.033, 0.07)]
    prof += [B(*p) for p in arc(2.013, 0.07, 0.02, 0, 90, 3)]           # plinth bevel
    prof += [B(1.975, 0.09), B(1.975, 0.105)]
    prof += [B(*p) for p in arc(1.975, 0.13, 0.025, -90, 0, 3)][1:]        # cove up
    prof += [B(1.945, 0.13), B(1.935, 0.16)]                                # wall
    prof += [B(1.93, 0.36), B(1.935, 0.385)]
    prof += [B(*p) for p in arc(1.935, 0.41, 0.025, -90, 0, 3)][1:]        # cove out
    prof += [B(1.985, 0.43)]
    prof += [B(*p) for p in arc(1.993, 0.475, 0.045, -80, 90, 8)]           # bullnose
    prof += [B(1.96, 0.52), B(1.955, 0.535)]
    prof += [B(*p) for p in arc(1.935, 0.53, 0.02, 15, 90, 3)][1:]         # top round
    prof += [B(1.76, 0.55)]
    prof += [B(*p) for p in arc(1.76, 0.525, 0.025, 90, 180, 3)][1:]       # inner round
    prof += [B(1.735, 0.40), B(1.735, 0.12), B(1.70, 0.10), B(0.30, 0.10)]
    p, c, i, uv = lathe(prof, 80, octagon=True)
    meshes.append(Mesh("Basin", p, c, i, "StoneA", uv, color=(0.80, 0.76, 0.69)))

    # --- basin water: ripples where the bowl-2 sheet lands, foam ring ---------
    land1 = BOWL2_R * 1.03 + 0.45 * math.sqrt(2 * (BOWL2_Z - 0.02 - 0.45 * hs) / 9.81)
    wz1 = 0.455 * hs
    ds = list(np.arange(0.26, 0.85, 0.08)) + list(np.arange(0.85, 1.62, 0.028)) + \
        list(np.arange(1.62, 1.74 * sR, 0.05)) + [1.745 * sR]
    wprof = [(d, wz1) for d in ds][::-1]
    p, c, i, _ = lathe(wprof, 80, octagon=True, flip=False, uv=False)
    r = np.hypot(p[:, 0], p[:, 1])
    p[:, 2] += 0.006 * np.exp(-((r - land1) / 0.28) ** 2) * np.cos(2 * math.pi * (r - land1) / 0.11)
    p[:, 2] += 0.003 * np.exp(-((r - 0.33) / 0.2) ** 2) * np.cos(2 * math.pi * (r - 0.33) / 0.08)
    meshes.append(Mesh("BasinWater", p, c, i, "Water", color=(0.17, 0.42, 0.40), crease=80))

    # --- pedestal 1 (baluster) ---------------------------------------------
    ped = [(0.50, 0.08), (0.50, 0.17)]
    ped += arc(0.48, 0.17, 0.02, 0, 90, 2)[1:]
    ped += [(0.45, 0.19)]
    ped += arc(0.45, 0.23, 0.04, -90, 90, 6)[1:]                            # torus
    ped += [(0.38, 0.27), (0.35, 0.30), (0.33, 0.34)]
    belly = [(0.33 + 0.05 * math.sin(math.pi * t) - 0.13 * t ** 2, 0.34 + 0.56 * t)
             for t in np.linspace(0, 1, 12)[1:]]
    ped += belly                                                            # vase -> neck
    ped += [(0.19, 0.92)]
    ped += arc(0.19, 0.95, 0.03, -90, 90, 4)[1:]                            # neck ring
    ped += [(0.18, 0.99), (0.20, 1.02), (0.24, 1.06)]
    p, c, i, uv = lathe(ped, 40)
    meshes.append(Mesh("Pedestal1", p, c, i, "StoneB", uv, color=(0.78, 0.75, 0.68)))

    # --- bowl 2 (lobed underside / gadroons) -------------------------------
    R2, Z2 = BOWL2_R, BOWL2_Z
    ts = np.linspace(0, 1, 16)
    under = [(0.22 + (R2 - 0.22) * math.sin(t * math.pi / 2),
              Z2 - 0.36 + 0.33 * (1 - math.cos(t * math.pi / 2))) for t in ts]
    wts = [math.sin(math.pi * t) ** 1.5 for t in ts]
    lip = arc(R2, Z2 - 0.005, 0.022, -80, 90, 6)[1:]                        # rounded lip
    lip += [(R2 - 0.04, Z2 + 0.017)]
    lip += arc(R2 - 0.05, Z2 + 0.005, 0.012, 90, 180, 2)[1:]
    inner = [(R2 - 0.065 - (R2 - 0.18) * math.sin(t * math.pi / 2),
              Z2 - 0.02 - 0.16 * (1 - math.cos(t * math.pi / 2))) for t in np.linspace(0, 1, 9)[1:]]
    prof2 = under + lip + inner
    wt2 = wts + [0.0] * (len(lip) + len(inner))
    p, c, i, uv = lathe(prof2, 80, lobes=16, lobe_amp=0.045, lobe_weight=wt2)
    meshes.append(Mesh("Bowl2", p, c, i, "StoneC", uv, color=(0.80, 0.77, 0.70), crease=50))

    wz2 = Z2 + 0.008
    wprof2 = [(d, wz2) for d in np.linspace(0.10, R2 - 0.045, 17)][::-1]
    p, c, i, _ = lathe(wprof2, 64, uv=False)
    land2 = BOWL3_R * 1.03 + 0.35 * math.sqrt(2 * (BOWL3_Z - 0.01 - wz2) / 9.81)
    r = np.hypot(p[:, 0], p[:, 1])
    p[:, 2] += 0.004 * np.exp(-((r - land2) / 0.18) ** 2) * np.cos(2 * math.pi * (r - land2) / 0.09)
    meshes.append(Mesh("Bowl2Water", p, c, i, "Water", color=(0.17, 0.42, 0.40), crease=80))

    # --- pedestal 2 ----------------------------------------------------------
    ped2 = [(0.17, Z2 - 0.12), (0.17, Z2 + 0.03)]
    ped2 += arc(0.17, Z2 + 0.06, 0.03, -90, 90, 4)[1:]
    ped2 += [(0.14, Z2 + 0.10)]
    bel2 = [(0.13 + 0.035 * math.sin(math.pi * t) - 0.06 * t ** 2, Z2 + 0.10 + 0.40 * t)
            for t in np.linspace(0, 1, 10)[1:]]
    ped2 += bel2
    ped2 += arc(0.085, BOWL3_Z - 0.20, 0.022, -90, 90, 3)[1:]
    ped2 += [(0.09, BOWL3_Z - 0.17), (0.13, BOWL3_Z - 0.14)]
    p, c, i, uv = lathe(ped2, 40)
    meshes.append(Mesh("Pedestal2", p, c, i, "StoneB", uv, color=(0.78, 0.75, 0.68)))

    # --- bowl 3 --------------------------------------------------------------
    R3, Z3 = BOWL3_R, BOWL3_Z
    ts = np.linspace(0, 1, 12)
    under3 = [(0.12 + (R3 - 0.12) * math.sin(t * math.pi / 2),
               Z3 - 0.22 + 0.205 * (1 - math.cos(t * math.pi / 2))) for t in ts]
    wts3 = [math.sin(math.pi * t) ** 1.5 for t in ts]
    lip3 = arc(R3, Z3 - 0.004, 0.016, -80, 90, 5)[1:]
    lip3 += [(R3 - 0.03, Z3 + 0.012)]
    lip3 += arc(R3 - 0.038, Z3 + 0.003, 0.009, 90, 180, 2)[1:]
    inner3 = [(R3 - 0.047 - (R3 - 0.13) * math.sin(t * math.pi / 2),
               Z3 - 0.01 - 0.10 * (1 - math.cos(t * math.pi / 2))) for t in np.linspace(0, 1, 7)[1:]]
    prof3 = under3 + lip3 + inner3
    wt3 = wts3 + [0.0] * (len(lip3) + len(inner3))
    p, c, i, uv = lathe(prof3, 64, lobes=12, lobe_amp=0.06, lobe_weight=wt3, tile=0.5)
    meshes.append(Mesh("Bowl3", p, c, i, "StoneC", uv, color=(0.80, 0.77, 0.70), crease=50))

    wz3 = Z3 + 0.006
    wprof3 = [(d, wz3) for d in np.linspace(0.05, R3 - 0.035, 12)][::-1]
    p, c, i, _ = lathe(wprof3, 48, uv=False)
    r = np.hypot(p[:, 0], p[:, 1])
    p[:, 2] += 0.003 * np.exp(-((r - 0.38) / 0.1) ** 2) * np.cos(2 * math.pi * (r - 0.38) / 0.07)
    meshes.append(Mesh("Bowl3Water", p, c, i, "Water", color=(0.17, 0.42, 0.40), crease=80))

    # --- finial: collar, stem, pineapple, spout --------------------------------
    fin = [(0.075, Z3 - 0.11), (0.075, Z3 + 0.02)]
    fin += arc(0.075, Z3 + 0.045, 0.025, -90, 90, 4)[1:]
    fin += [(0.06, Z3 + 0.08), (0.048, Z3 + 0.12), (0.05, Z3 + 0.14), (0.07, Z3 + 0.15)]
    nbody = 16
    for t in np.linspace(0, 1, nbody + 1)[1:]:
        ang = math.pi * t
        fin.append((0.012 + 0.085 * math.sin(ang) ** 0.9, Z3 + 0.15 + 0.24 * (1 - math.cos(ang)) / 2))
    fin += [(0.03, Z3 + 0.40), (0.018, Z3 + 0.42), (0.012, Z3 + 0.425)]
    p, c, i, uv = lathe(fin, 32, tile=0.4)
    # pineapple diamond bumps on the body band
    zz = p[:, 2]
    band = (zz > Z3 + 0.16) & (zz < Z3 + 0.385)
    th = np.arctan2(p[:, 1], p[:, 0])
    bump = 1 + 0.07 * np.abs(np.sin(4 * th + 40 * zz) * np.sin(4 * th - 40 * zz)) ** 0.5
    p[band, 0] *= bump[band]
    p[band, 1] *= bump[band]
    meshes.append(Mesh("Finial", p, c, i, "StoneB", uv, color=(0.78, 0.75, 0.68), crease=55))

    # --- falling water ---------------------------------------------------------
    def sheet(r0, z0, z1, vh, nseg, name, rows=7, frac=0.45):
        prof_s = []
        tmax = math.sqrt(2 * (z0 - z1) * frac / 9.81)
        for t in np.linspace(0, tmax, rows):
            prof_s.append((r0 + vh * t, z0 - 4.905 * t * t))
        p, c, i, _ = lathe(prof_s, nseg, uv=False, flip=True)    # normals face outward
        return Mesh(name, p, c, i, "WaterSheet", double_sided=True,
                    color=(0.75, 0.88, 0.90), crease=80)

    meshes.append(sheet(R2 + 0.02, Z2 - 0.005, wz1, 0.45, 96, "Sheet2"))
    meshes.append(sheet(R3 + 0.014, Z3 - 0.004, wz2, 0.35, 64, "Sheet3"))

    def strands(r0, z0, z1, vh, n, hw, name):
        parts = []
        tmax = math.sqrt(2 * (z0 - z1) / 9.81)
        for k in range(n):
            th0 = 2 * math.pi * (k + rng.uniform(-0.3, 0.3)) / n
            v = vh * rng.uniform(0.85, 1.15)
            ts_ = np.linspace(0, tmax, 11)
            rr = r0 + 0.004 + v * ts_
            zz = z0 - 4.905 * ts_ ** 2
            wob = 0.006 * np.sin(ts_ * 40 + k)
            path = np.stack([rr * np.cos(th0) - wob * np.sin(th0),
                             rr * np.sin(th0) + wob * np.cos(th0), zz], axis=1)
            w0 = hw * rng.uniform(0.7, 1.3)
            half_w = w0 * (1 - 0.45 * ts_ / tmax)
            half_t = np.full(len(ts_), 0.006)
            parts.append(tube(path, half_w, half_t, 6, th0))
        p, c, i = merge(parts)
        return Mesh(name, p, c, i, "WaterFall", color=(0.70, 0.86, 0.90), crease=70)

    meshes.append(strands(R2 + 0.02, Z2 - 0.005, wz1, 0.45, 24, 0.035, "Strands2"))
    meshes.append(strands(R3 + 0.014, Z3 - 0.004, wz2, 0.35, 15, 0.024, "Strands3"))

    # central jet: vertical column and umbrella arcs into bowl 3
    top = Z3 + 0.62
    parts = []
    zc = np.linspace(Z3 + 0.41, top, 8)
    col = np.stack([np.zeros_like(zc), np.zeros_like(zc), zc], axis=1)
    parts.append(tube(col, np.linspace(0.010, 0.016, 8), np.linspace(0.010, 0.016, 8), 8, 0.0))
    narc = 10
    for k in range(narc):
        th0 = 2 * math.pi * (k + 0.5) / narc
        vz, vh = 0.6, 0.85 * rng.uniform(0.92, 1.08)
        tl = (vz + math.sqrt(vz * vz + 4 * 4.905 * (top - wz3))) / (2 * 4.905)
        ts_ = np.linspace(0, tl, 11)
        rr = 0.012 + vh * ts_
        zz = top + vz * ts_ - 4.905 * ts_ ** 2
        path = np.stack([rr * np.cos(th0), rr * np.sin(th0), zz], axis=1)
        parts.append(tube(path, np.linspace(0.008, 0.005, 11), np.linspace(0.006, 0.004, 11), 6, th0))
    p, c, i = merge(parts)
    meshes.append(Mesh("Jet", p, c, i, "WaterFall", color=(0.70, 0.86, 0.90), crease=70))

    # --- foam rings where water lands ------------------------------------------
    def foam(rc, z, width, nseg, name):
        th = np.arange(nseg + 1) * 2 * math.pi / nseg
        jit = 0.25 * width * (np.sin(th * 7) * 0.5 + np.sin(th * 13 + 1.0) * 0.3
                              + rng.uniform(-0.4, 0.4, nseg + 1))
        jit[-1] = jit[0]
        radii = [rc - width + jit, rc - width * 0.3, rc + width * 0.35, rc + width + jit[::-1]]
        rows = len(radii)
        pts = np.concatenate([np.stack([rr * np.cos(th), rr * np.sin(th),
                                        np.full(nseg + 1, z)], axis=1) for rr in radii])
        cols = nseg + 1
        i_, j_ = np.meshgrid(np.arange(rows - 1), np.arange(nseg), indexing="ij")
        q = np.stack([(i_ * cols + j_).ravel(), (i_ * cols + j_ + 1).ravel(),
                      ((i_ + 1) * cols + j_ + 1).ravel(), ((i_ + 1) * cols + j_).ravel()], axis=1)
        q = q[:, ::-1]                                  # face up (+z)
        return Mesh(name, pts, np.full(len(q), 4), q.ravel(), "Foam",
                    color=(0.92, 0.95, 0.95), crease=80)

    meshes.append(foam(land1, wz1 + 0.009, 0.07, 96, "Foam1"))
    meshes.append(foam(land2, wz2 + 0.007, 0.05, 72, "Foam2"))
    meshes.append(foam(0.38, wz3 + 0.005, 0.03, 48, "Foam3"))

    # --- a few lily pads in the basin -------------------------------------------
    parts = []
    for k in range(5):
        ang = rng.uniform(0, 2 * math.pi)
        rr = rng.uniform(0.55, 0.85) if k % 2 else rng.uniform(1.42, 1.58)
        cx, cy = rr * math.cos(ang), rr * math.sin(ang)
        rad = rng.uniform(0.09, 0.14)
        notch = rng.uniform(0, 2 * math.pi)
        n = 14
        tt = notch + 0.35 + np.arange(n + 1) * (2 * math.pi - 0.7) / n
        rim = np.stack([cx + rad * np.cos(tt), cy + rad * np.sin(tt), np.full(n + 1, wz1 + 0.012)], axis=1)
        cen = np.array([[cx, cy, wz1 + 0.016]])
        pts = np.concatenate([cen, rim])
        tris = np.array([[0, a + 1, a + 2] for a in range(n)])
        parts.append((pts, np.full(n, 3), tris.ravel()))
    p, c, i = merge(parts)
    meshes.append(Mesh("LilyPads", p, c, i, "Lily", double_sided=True, color=(0.24, 0.42, 0.16)))
    return meshes


# ----------------------------------------------------------------- USDA writer
def fmt3(a, nd=4):
    f = f"({{:.{nd}f}}, {{:.{nd}f}}, {{:.{nd}f}})"
    return ", ".join(f.format(*v) for v in a)


def fmt2(a, nd=4):
    f = f"({{:.{nd}f}}, {{:.{nd}f}})"
    return ", ".join(f.format(*v) for v in a)


def lin3(rgb):
    v = srgb_to_linear(rgb)
    return f"({v[0]:.4f}, {v[1]:.4f}, {v[2]:.4f})"


MATERIALS = {
    # name: (kind, params)
    "StoneA": ("tex", {"tint": (1.00, 0.98, 0.95), "rough": 0.88}),
    "StoneB": ("tex", {"tint": (0.97, 0.97, 0.96), "rough": 0.85}),
    "StoneC": ("tex", {"tint": (1.02, 1.00, 0.96), "rough": 0.86}),
    "Water": ("plain", {"rgb": (58, 120, 118), "rough": 0.04, "opacity": 0.72, "ior": 1.33}),
    "WaterSheet": ("plain", {"rgb": (200, 228, 234), "rough": 0.08, "opacity": 0.20, "ior": 1.33}),
    "WaterFall": ("plain", {"rgb": (205, 232, 238), "rough": 0.10, "opacity": 0.55, "ior": 1.33}),
    "Foam": ("plain", {"rgb": (238, 244, 244), "rough": 0.55, "opacity": 0.48, "ior": 1.0}),
    "Lily": ("plain", {"rgb": (72, 112, 44), "rough": 0.45, "opacity": 1.0, "ior": 1.5}),
}


def material_usda(name, kind, prm, root):
    base = f"/{root}/Looks/{name}"
    L = [f'        def Material "{name}"', "        {",
         f"            token outputs:surface.connect = <{base}/Surface.outputs:surface>",
         "", '            def Shader "Surface"', "            {",
         '                uniform token info:id = "UsdPreviewSurface"']
    if kind == "tex":
        L.append(f"                color3f inputs:diffuseColor.connect = <{base}/Tex.outputs:rgb>")
        L.append(f"                float inputs:roughness = {prm['rough']}")
        L.append("                float inputs:metallic = 0")
    else:
        L.append(f"                color3f inputs:diffuseColor = {lin3(prm['rgb'])}")
        L.append(f"                float inputs:roughness = {prm['rough']}")
        L.append("                float inputs:metallic = 0")
        L.append(f"                float inputs:opacity = {prm['opacity']}")
        L.append(f"                float inputs:ior = {prm['ior']}")
    L += ["                token outputs:surface", "            }"]
    if kind == "tex":
        t = prm["tint"]
        L += ["", '            def Shader "Tex"', "            {",
              '                uniform token info:id = "UsdUVTexture"',
              f"                asset inputs:file = @./{TEX_NAME}@",
              f"                float2 inputs:st.connect = <{base}/StReader.outputs:result>",
              '                token inputs:sourceColorSpace = "sRGB"',
              f"                float4 inputs:scale = ({t[0]}, {t[1]}, {t[2]}, 1)",
              '                token inputs:wrapS = "repeat"',
              '                token inputs:wrapT = "repeat"',
              "                float3 outputs:rgb", "            }",
              "", '            def Shader "StReader"', "            {",
              '                uniform token info:id = "UsdPrimvarReader_float2"',
              '                string inputs:varname = "st"',
              "                float2 outputs:result", "            }"]
    L.append("        }")
    return "\n".join(L)


def mesh_usda(m: Mesh, root):
    pts = m.points
    lo, hi = pts.min(0), pts.max(0)
    L = [f'        def Mesh "{m.name}" (',
         '            prepend apiSchemas = ["MaterialBindingAPI"]', "        )", "        {",
         f"            float3[] extent = [({lo[0]:.4f}, {lo[1]:.4f}, {lo[2]:.4f}), "
         f"({hi[0]:.4f}, {hi[1]:.4f}, {hi[2]:.4f})]",
         f"            int[] faceVertexCounts = [{', '.join(map(str, m.counts.tolist()))}]",
         f"            int[] faceVertexIndices = [{', '.join(map(str, m.indices.tolist()))}]",
         f"            point3f[] points = [{fmt3(pts)}]",
         f"            normal3f[] normals = [{fmt3(m.normals, 3)}] (",
         '                interpolation = "faceVarying"', "            )",
         f"            color3f[] primvars:displayColor = [{lin3(np.array(m.color) * 255)}] (",
         '                interpolation = "constant"', "            )"]
    if m.uv is not None:
        L += [f"            texCoord2f[] primvars:st = [{fmt2(m.uv)}] (",
              '                interpolation = "vertex"', "            )"]
    L += ['            uniform token subdivisionScheme = "none"',
          f"            uniform bool doubleSided = {1 if m.double_sided else 0}",
          f"            rel material:binding = </{root}/Looks/{m.material}>", "        }"]
    return "\n".join(L)


def write_usda(path: Path, meshes, root):
    used = sorted({m.material for m in meshes})
    out = ["#usda 1.0", "(",
           f'    defaultPrim = "{root}"', "    metersPerUnit = 1", '    upAxis = "Z"',
           '    doc = "Kazam estate: three-tier limestone fountain (gen_fountain.py)"', ")", "",
           f'def Xform "{root}" (', '    kind = "component"', ")", "{",
           '    def Scope "Looks"', "    {"]
    out.append("\n\n".join(material_usda(n, *MATERIALS[n], root) for n in used))
    out += ["    }", "", '    def Xform "Geom"', "    {"]
    out.append("\n\n".join(mesh_usda(m, root) for m in meshes))
    out += ["    }", "}", ""]
    path.write_text("\n".join(out))


# ----------------------------------------------------------------- entry points
def build(out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_png(out_dir / TEX_NAME, make_limestone())
    meshes = build_meshes()
    usda = out_dir / f"{NAME}.usda"
    write_usda(usda, meshes, NAME)
    allp = np.concatenate([m.points for m in meshes])
    if not np.all(np.isfinite(allp)):
        raise ValueError("non-finite points in fountain")
    lo, hi = allp.min(0), allp.max(0)
    tris = sum(m.triangles for m in meshes)
    return {
        "files": [usda.name, TEX_NAME],
        "bbox": {usda.name: [[round(float(v), 4) for v in lo], [round(float(v), 4) for v in hi]]},
        "triangles": {usda.name: tris},
        "root_prim": f"/{NAME}",
        "origin": "basin centre on the ground, Z up, +x faces an octagon side",
        "parts": {m.name: m.triangles for m in meshes},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parents[2] / "build" / "estate-assets")
    a = ap.parse_args(argv)
    info = build(a.out)
    print(info)


if __name__ == "__main__":
    main()
