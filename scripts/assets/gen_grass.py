#!/usr/bin/env python3
"""Tall lawn grass: tiles of individual blades, and blocks of 2 x 2 tiles.

    uv run --with numpy python scripts/assets/gen_grass.py [--out build/estate-assets]

Writes grass_tile_a/b/c.usda (0.40 x 0.97 m, three random layouts), grass_block_a/b/c.usda (0.80 x 1.94 m:
four tile references each, the prop the mission sinks when the deck passes) and grass_edge.usda (0.40 x 0.36 m,
blades hanging over the -y side like an edge nobody has trimmed). Origin: centre of the footprint on the
ground. Blades are tapered, bent ribbons up to 0.16 m tall. Visuals only: no physics.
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
OVERHANG = 0.06         # how far edge blades reach past the -y side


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


def _tile(seed: int, size, edge: bool):
    rng = random.Random(seed)
    lx, ly = size
    n = int(DENSITY * lx * ly)
    pts, cols, faces = [], [], []
    tufts = [(rng.uniform(-lx / 2, lx / 2), rng.uniform(-ly / 2, ly / 2), rng.uniform(0, 2 * math.pi))
             for _ in range(max(6, n // 9))]
    for i in range(n):
        if rng.random() < 0.72:                         # most blades grow in tufts
            tx, ty, tyaw = rng.choice(tufts)
            x = tx + rng.gauss(0, 0.012)
            y = ty + rng.gauss(0, 0.012)
            yaw = tyaw + rng.gauss(0, 1.2)
        else:
            x, y, yaw = rng.uniform(-lx / 2, lx / 2), rng.uniform(-ly / 2, ly / 2), rng.uniform(0, 2 * math.pi)
        x = min(lx / 2, max(-lx / 2, x))
        y = min(ly / 2, max(-ly / 2, y))
        r = rng.random()
        if r < 0.04:                                    # a few seed stalks stand tallest
            h, lean, width = rng.uniform(0.135, TALL), rng.uniform(0.03, 0.18), rng.uniform(0.0025, 0.004)
        else:
            h = min(TALL - 0.005, max(0.07, rng.gauss(0.112, 0.02)))
            lean, width = rng.uniform(0.10, 0.62), rng.uniform(0.004, 0.0075)
        if edge and y < -ly / 2 + 0.16:                 # the blades along the sidewalk flop over it
            yaw = -math.pi / 2 + rng.gauss(0, 0.45)
            lean = rng.uniform(0.45, 0.85)
        g = rng.gauss(0, 0.035)
        base = (0.070 + g * 0.3, 0.215 + g, 0.040)
        tip = (0.330 + g + rng.uniform(-0.05, 0.07), 0.560 + g + rng.uniform(-0.06, 0.06), 0.130 + rng.uniform(0, 0.05))
        if r > 0.965:                                   # the odd dry blade
            tip = (0.62, 0.58, 0.30)
        if r < 0.04:
            tip = (0.52, 0.56, 0.24)
        p, c, f = _blade(rng, x, y, h, yaw, lean, width, rng.uniform(1.5, 2.3), base, tip)
        # keep every blade inside the height limit and, for the edge tile, inside the overhang
        if edge:
            p = [(a, max(b, -ly / 2 - OVERHANG), min(z, TALL)) for a, b, z in p]
        else:
            p = [(a, b, min(z, TALL)) for a, b, z in p]
        o = len(pts)
        pts += p
        cols += c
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
        bbox[f"{stem}.usda"] = [[-TILE[0], -TILE[1], 0.0], [TILE[0], TILE[1], TALL]]
    return {"files": files, "triangles": tris, "bbox": bbox, "tall_m": TALL}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / "build" / "estate-assets"))
    args = ap.parse_args()
    entry = build(pathlib.Path(args.out))
    for f in entry["files"]:
        print(f"{f}: {entry['triangles'][f]} triangles")


if __name__ == "__main__":
    main()
