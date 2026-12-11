#!/usr/bin/env python3
"""Tall lawn grass: tiles of individual blades, and blocks of 2 x 2 tiles.

    uv run --with numpy python scripts/assets/gen_grass.py [--out build/estate-assets]

Writes grass_tile_a/b/c.usda (0.40 x 0.97 m, three random layouts), grass_block_a/b/c.usda (0.80 x 1.94 m:
four tile references each, the prop the mission sinks when the deck passes) and grass_edge.usda (0.40 x 0.36 m,
blades hanging over the -y side like an edge nobody has trimmed). Origin: centre of the footprint on the
ground. Blades are tapered, bent ribbons 0.06-0.155 m tall in soft clumps of taller and shorter patches;
blades along each side lean out 3-5 cm past the footprint so seams between tiles and the wall of uncut
grass break up (the edge tile: up to 6 cm over -y, at most 2 cm over +y). No point lies above 0.155 m.
Visuals only: no physics.
"""

import argparse
import math
import pathlib
import random
import sys

NAME = "grass"
ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
try:
    from kazam import estate as _E
    TILE, EDGE_TILE, TALL = _E.GRASS_TILE, _E.GRASS_EDGE_TILE, _E.GRASS_TALL_M
except Exception:                                   # the generator also runs without the package
    TILE, EDGE_TILE, TALL = (0.40, 0.97), (0.40, 0.36), 0.16

DENSITY = 2300          # blades per square metre
EDGE_EXTRA = 0.03       # a few extra blades along the tile's sides, as a fraction of DENSITY
ZMAX = min(TALL, 0.155)  # hard ceiling: a cut tile sinks 0.15 m and must vanish into the 3.5 cm turf
OVERHANG = 0.06         # how far edge-tile blades reach past the -y side (the sidewalk)
SIDE_REACH = (0.03, 0.05)  # how far blades along an ordinary side lean past the footprint
EDGE_BAND = 0.045       # blades rooted this close to a side may lean outward over it
EDGE_LEAN_P = 0.5       # the share of those that do (all of them would draw bright seams seen from above)


def _lin(c: float) -> float:
    """sRGB -> linear."""
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _blade(rng, x, y, h, yaw, lean, width, bend, base, tip):
    """One blade as 7 points and 5 triangles: a ribbon of three segments that tapers and bends over."""
    cx, sx = math.cos(yaw), math.sin(yaw)               # the direction the blade leans toward
    px, py = -sx, cx                                    # across the blade
    pts, cols = [], []
    levels = [(0.0, 1.0), (0.38, 0.85), (0.74, 0.55), (1.0, 0.0)]
    for f, wf in levels:
        out = h * math.tan(lean) * (f ** bend)          # horizontal run grows faster near the tip
        z = h * f * (1.0 - 0.22 * (f ** 2) * math.sin(lean))
        mx, my = x + cx * out, y + sx * out
        c = [base[i] + (tip[i] - base[i]) * (f ** 0.8) for i in range(3)]
        if wf > 0.0:
            hw = width * wf / 2
            pts += [(mx - px * hw, my - py * hw, z), (mx + px * hw, my + py * hw, z)]
            cols += [c, c]
        else:
            pts.append((mx, my, z))
            cols.append(c)
    faces = [(0, 1, 3), (0, 3, 2), (2, 3, 5), (2, 5, 4), (4, 5, 6)]
    return pts, cols, faces


def _clump_field(rng, lx, ly):
    """Soft clumps: a smooth height offset in [-1, 1] over the tile (taller and shorter patches)."""
    bumps = [(rng.uniform(-lx / 2 - 0.05, lx / 2 + 0.05), rng.uniform(-ly / 2 - 0.05, ly / 2 + 0.05),
              rng.uniform(0.05, 0.11), rng.choice((-1.0, 1.0)) * rng.uniform(0.6, 1.0))
             for _ in range(max(5, int(lx * ly * 26)))]

    def f(x, y):
        v = sum(a * math.exp(-((x - bx) ** 2 + (y - by) ** 2) / (2 * r * r)) for bx, by, r, a in bumps)
        return math.tanh(1.3 * v)
    return f


def _tile(seed: int, size, edge: bool):
    rng = random.Random(seed)
    lx, ly = size
    # per-side overhang limits (-x, +x, -y, +y); the edge tile may hang 6 cm over the sidewalk (-y), 2 cm at +y
    lim = {"-x": SIDE_REACH[1], "+x": SIDE_REACH[1], "-y": OVERHANG if edge else SIDE_REACH[1],
           "+y": 0.02 if edge else SIDE_REACH[1]}
    field = _clump_field(rng, lx, ly)
    n = int(DENSITY * lx * ly)
    n_edge = int(DENSITY * EDGE_EXTRA * lx * ly)
    pts, cols, faces = [], [], []
    tufts = [(rng.uniform(-lx / 2, lx / 2), rng.uniform(-ly / 2, ly / 2), rng.uniform(0, 2 * math.pi))
             for _ in range(max(6, n // 9))]
    for i in range(n + n_edge):
        if i >= n:                                      # extra blades rooted along a side
            side = rng.choice(("-x", "+x", "-y", "+y"))
            d = rng.uniform(0.0, EDGE_BAND)
            if side in ("-x", "+x"):
                x = (d - lx / 2) if side == "-x" else (lx / 2 - d)
                y = rng.uniform(-ly / 2, ly / 2)
            else:
                y = (d - ly / 2) if side == "-y" else (ly / 2 - d)
                x = rng.uniform(-lx / 2, lx / 2)
            yaw = rng.uniform(0, 2 * math.pi)
        elif rng.random() < 0.72:                       # most blades grow in tufts
            tx, ty, tyaw = rng.choice(tufts)
            x = tx + rng.gauss(0, 0.012)
            y = ty + rng.gauss(0, 0.012)
            yaw = tyaw + rng.gauss(0, 1.2)
        else:
            x, y, yaw = rng.uniform(-lx / 2, lx / 2), rng.uniform(-ly / 2, ly / 2), rng.uniform(0, 2 * math.pi)
        x = min(lx / 2, max(-lx / 2, x))
        y = min(ly / 2, max(-ly / 2, y))
        c = field(x, y)                                 # -1 (short patch) .. 1 (tall patch)
        r = rng.random()
        if r < 0.04:                                    # a few seed stalks stand tallest
            h, lean, width = rng.uniform(0.135, ZMAX), rng.uniform(0.03, 0.18), rng.uniform(0.0025, 0.004)
        else:
            h = min(ZMAX - 0.004, max(0.062, 0.108 + 0.034 * c + rng.gauss(0, 0.011)))
            lean, width = rng.uniform(0.10, 0.62), rng.uniform(0.004, 0.0075)
        # blades near a side lean out over it, so tile seams and the wall of uncut grass break up
        dist = {"-x": x + lx / 2, "+x": lx / 2 - x, "-y": y + ly / 2, "+y": ly / 2 - y}
        near = min(dist, key=dist.get)
        if edge and y < -ly / 2 + 0.16:                 # the blades along the sidewalk flop over it
            yaw = -math.pi / 2 + rng.gauss(0, 0.45)
            lean = rng.uniform(0.45, 0.85)
        elif dist[near] < EDGE_BAND and r >= 0.04 and lim[near] > 0.025 and rng.random() < EDGE_LEAN_P:
            out_yaw = {"-x": math.pi, "+x": 0.0, "-y": -math.pi / 2, "+y": math.pi / 2}[near]
            yaw = out_yaw + rng.gauss(0, 0.35)
            want = dist[near] + rng.uniform(*SIDE_REACH)    # horizontal run that puts the tip 3-5 cm outside
            lean = min(1.15, math.atan2(want, h * 0.9))
        g = rng.gauss(0, 0.035) + 0.012 * c             # taller patches are a touch lusher
        base = (0.070 + g * 0.3, 0.215 + g, 0.040)
        tip = (0.330 + g + rng.uniform(-0.05, 0.07), 0.560 + g + rng.uniform(-0.06, 0.06), 0.130 + rng.uniform(0, 0.05))
        if r > 0.965:                                   # the odd dry blade
            tip = (0.62, 0.58, 0.30)
        if r < 0.04:
            tip = (0.52, 0.56, 0.24)
        bend = rng.uniform(1.5, 2.3)
        # keep the blade inside the per-side overhang limits by easing its lean, never by squashing points
        for _ in range(40):
            p, cl, f = _blade(rng, x, y, h, yaw, lean, width, bend, base, tip)
            xs_, ys_ = [q[0] for q in p], [q[1] for q in p]
            if (min(xs_) >= -lx / 2 - lim["-x"] and max(xs_) <= lx / 2 + lim["+x"]
                    and min(ys_) >= -ly / 2 - lim["-y"] and max(ys_) <= ly / 2 + lim["+y"]):
                break
            lean *= 0.85
        else:
            continue                                    # could not fit (should not happen): drop the blade
        p = [(a, b, min(z, ZMAX)) for a, b, z in p]
        o = len(pts)
        pts += p
        cols += cl
        faces += [(a + o, b + o, d + o) for a, b, d in f]
    return pts, cols, faces


def _write_tile(path: pathlib.Path, stem: str, pts, cols, faces) -> None:
    f3 = lambda t: "(%s)" % ", ".join("%.4g" % round(v, 4) for v in t)                 # noqa: E731
    lin = [tuple(_lin(min(1.0, max(0.0, v))) for v in c) for c in cols]
    xs, ys, zs = zip(*pts)
    text = f'''#usda 1.0
(
    defaultPrim = "{stem}"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "{stem}" (
    kind = "component"
)
{{
    def Mesh "blades"
    {{
        uniform bool doubleSided = 1
        float3[] extent = [({min(xs):.4f}, {min(ys):.4f}, {min(zs):.4f}), ({max(xs):.4f}, {max(ys):.4f}, {max(zs):.4f})]
        int[] faceVertexCounts = [{", ".join("3" for _ in faces)}]
        int[] faceVertexIndices = [{", ".join("%d, %d, %d" % f for f in faces)}]
        point3f[] points = [{", ".join(f3(p) for p in pts)}]
        color3f[] primvars:displayColor = [{", ".join(f3(c) for c in lin)}] (
            interpolation = "vertex"
        )
        uniform token subdivisionScheme = "none"
    }}
}}
'''
    path.write_text(text)


def _write_block(path: pathlib.Path, stem: str, files) -> None:
    """Four tile references in a 2 x 2 block; every other one is turned round so the pattern does not repeat."""
    lx, ly = TILE
    kids = []
    for i, (dx, dy) in enumerate([(-lx / 2, -ly / 2), (lx / 2, -ly / 2), (-lx / 2, ly / 2), (lx / 2, ly / 2)]):
        kids.append(f'''    def Xform "t{i}" (
        instanceable = true
        prepend references = @./{files[i % len(files)]}@
    )
    {{
        float xformOp:rotateZ = {180 if i in (1, 2) else 0}
        double3 xformOp:translate = ({dx:.4f}, {dy:.4f}, 0)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ"]
    }}
''')
    path.write_text(f'''#usda 1.0
(
    defaultPrim = "{stem}"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "{stem}"
{{
{chr(10).join(kids)}}}
''')


def build(out_dir: pathlib.Path) -> dict:
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files, tris, bbox = [], {}, {}
    for k, letter in enumerate("abc"):
        stem = f"grass_tile_{letter}"
        pts, cols, faces = _tile(1101 + k * 97, TILE, edge=False)
        _write_tile(out_dir / f"{stem}.usda", stem, pts, cols, faces)
        files.append(f"{stem}.usda")
        tris[f"{stem}.usda"] = len(faces)
        xs, ys, zs = zip(*pts)
        bbox[f"{stem}.usda"] = [[min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)]]
    pts, cols, faces = _tile(2203, EDGE_TILE, edge=True)
    _write_tile(out_dir / "grass_edge.usda", "grass_edge", pts, cols, faces)
    files.append("grass_edge.usda")
    tris["grass_edge.usda"] = len(faces)
    xs, ys, zs = zip(*pts)
    bbox["grass_edge.usda"] = [[min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)]]
    order = {"a": ["grass_tile_a.usda", "grass_tile_b.usda", "grass_tile_c.usda", "grass_tile_a.usda"],
             "b": ["grass_tile_b.usda", "grass_tile_c.usda", "grass_tile_a.usda", "grass_tile_c.usda"],
             "c": ["grass_tile_c.usda", "grass_tile_a.usda", "grass_tile_b.usda", "grass_tile_b.usda"]}
    for letter, tiles in order.items():
        stem = f"grass_block_{letter}"
        _write_block(out_dir / f"{stem}.usda", stem, tiles)
        files.append(f"{stem}.usda")
        tris[f"{stem}.usda"] = sum(tris[t] for t in tiles)
        tb = [bbox[t] for t in tiles]                  # tiles are turned by 0 or 180 deg: use the widest reach
        rx = max(max(-v[0][0], v[1][0]) for v in tb) - TILE[0] / 2
        ry = max(max(-v[0][1], v[1][1]) for v in tb) - TILE[1] / 2
        bbox[f"{stem}.usda"] = [[-TILE[0] - rx, -TILE[1] - ry, 0.0], [TILE[0] + rx, TILE[1] + ry,
                                                                     max(v[1][2] for v in tb)]]
    return {"files": files, "triangles": tris, "bbox": bbox, "tall_m": TALL, "max_z_m": ZMAX}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / "build" / "estate-assets"))
    args = ap.parse_args()
    entry = build(pathlib.Path(args.out))
    for f in entry["files"]:
        print(f"{f}: {entry['triangles'][f]} triangles")


if __name__ == "__main__":
    main()
