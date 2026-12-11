"""Generate ball.usda: a classic soccer ball (radius 0.11 m) for the Kazam estate.

Truncated-icosahedron pattern (12 black pentagons, 20 white hexagons) projected
onto a sphere. Each panel is a slightly puffed spherical patch whose rim rolls
down into a V-groove shared with its neighbour (watertight); the outer band of
every panel is a separate dark "Seams" mesh, so the stitching reads as recessed
dark grooves. Glossy leather look via UsdPreviewSurface clearcoat.

Physics is authored on the root prim (dynamic rigid body, 0.43 kg, hollow-shell
inertia, damping) with ONE Sphere collider child (radius 0.11, purpose guide)
and a physics material (friction 0.8, restitution 0.3).

Origin: the ball's centre. Run on its own:
    uv run --with numpy python scripts/assets/gen_ball.py [--out DIR]
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib

import numpy as np

NAME = "ball"

RADIUS = 0.11  # m, size-5 ball
MASS = 0.43  # kg
SEAM_DEPTH = 0.0024  # how far the panel rims dip below the outer surface
PUFF = 0.0006  # extra bulge at panel centres (real panels are slightly domed)
BEVEL_START = 0.80  # radial fraction where the rim starts rolling into the seam
# radial rows of each panel sector (0 = panel centre, 1 = panel rim); crowded
# near the rim so the seam bevel is crisp with few triangles. The outermost
# band (ROWS[-2]..1) becomes the dark seam mesh; neighbouring panels share
# their rim points exactly, so the ball surface is watertight and the seam is
# a V-groove.
ROWS = (0.0, 0.42, 0.76, 0.955, 1.0)

WHITE_SRGB = (0.95, 0.95, 0.93)
BLACK_SRGB = (0.05, 0.05, 0.06)
SEAM_SRGB = (0.10, 0.10, 0.11)


# --------------------------------------------------------------------------- #
# colour + formatting helpers (private; no usdlib dependency)
# --------------------------------------------------------------------------- #
def _lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _lin3(rgb) -> tuple[float, float, float]:
    return tuple(round(_lin(v), 5) for v in rgb)


def _f(v: float) -> str:
    s = f"{v:.6f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _vec3_list(arr: np.ndarray) -> str:
    return "[" + ", ".join(f"({_f(a)}, {_f(b)}, {_f(c)})" for a, b, c in arr) + "]"


def _int_list(arr) -> str:
    return "[" + ", ".join(str(int(i)) for i in arr) + "]"


# --------------------------------------------------------------------------- #
# geometry
# --------------------------------------------------------------------------- #
def _icosahedron() -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    phi = (1.0 + 5.0 ** 0.5) / 2.0
    v = []
    for a, b in itertools.product((-1.0, 1.0), repeat=2):
        v += [(0.0, a, b * phi), (a, b * phi, 0.0), (b * phi, 0.0, a)]
    v = np.array(v)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    edge = min(np.linalg.norm(v[0] - v[j]) for j in range(1, 12))
    faces = []
    for i, j, k in itertools.combinations(range(12), 3):
        if all(
            abs(np.linalg.norm(v[p] - v[q]) - edge) < 1e-6
            for p, q in ((i, j), (j, k), (i, k))
        ):
            n = np.cross(v[j] - v[i], v[k] - v[i])
            if np.dot(n, v[i] + v[j] + v[k]) < 0:
                j, k = k, j
            faces.append((i, j, k))
    assert len(faces) == 20
    return v, faces


def _truncated_icosahedron() -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return (pentagons, hexagons) as lists of (n, 3) unit-sphere corner arrays
    ordered counter-clockwise seen from outside."""
    v, faces = _icosahedron()
    corner = {}  # (i, j) -> point one third along edge i->j

    def pt(i: int, j: int) -> np.ndarray:
        if (i, j) not in corner:
            corner[(i, j)] = v[i] + (v[j] - v[i]) / 3.0
        return corner[(i, j)]

    hexagons = []
    for i, j, k in faces:
        poly = [pt(i, j), pt(j, i), pt(j, k), pt(k, j), pt(k, i), pt(i, k)]
        hexagons.append(np.array(poly))

    pentagons = []
    for i in range(12):
        nbrs = sorted({b for f in faces if i in f for b in f if b != i})
        # order neighbours counter-clockwise around axis v[i]
        axis = v[i]
        ref = v[nbrs[0]] - np.dot(v[nbrs[0]], axis) * axis
        ref /= np.linalg.norm(ref)
        side = np.cross(axis, ref)

        def ang(n: int) -> float:
            d = v[n] - np.dot(v[n], axis) * axis
            return float(np.arctan2(np.dot(d, side), np.dot(d, ref)))

        nbrs.sort(key=ang)
        pentagons.append(np.array([pt(i, n) for n in nbrs]))

    # project to the unit sphere
    norm = lambda p: p / np.linalg.norm(p, axis=1, keepdims=True)  # noqa: E731
    return [norm(p) for p in pentagons], [norm(h) for h in hexagons]


def _radius_profile(s: float) -> float:
    """Surface radius at radial fraction s (0 centre .. 1 rim)."""
    dome = PUFF * (1.0 - s * s)
    t = max(0.0, (s - BEVEL_START) / (1.0 - BEVEL_START))
    dip = SEAM_DEPTH * (t ** 1.6)  # rolls over the rim into the groove
    return RADIUS + dome - dip


def _panel_mesh(corners: np.ndarray):
    """Triangulate one spherical panel as len(corners) sector fans on a
    non-uniform triangular grid. Returns (points, triangles, is_rim) local to
    the panel; is_rim marks triangles of the outermost (seam) band."""
    centre = corners.mean(axis=0)
    centre /= np.linalg.norm(centre)
    n = len(ROWS) - 1
    pts: list[np.ndarray] = []
    index: dict = {}

    def add(key, p):
        if key not in index:
            index[key] = len(pts)
            pts.append(p)
        return index[key]

    tris: list[tuple[int, int, int]] = []
    rim: list[bool] = []
    m = len(corners)
    for e in range(m):
        a, b = corners[e], corners[(e + 1) % m]
        grid = {}
        for k in range(n + 1):
            s = ROWS[k]
            for j in range(k + 1):
                # shared keys: centre, and the radial edges between sectors
                if k == 0:
                    key = ("c",)
                elif j == 0:
                    key = ("r", e, k)
                elif j == k:
                    key = ("r", (e + 1) % m, k)
                else:
                    key = ("s", e, k, j)
                edge_pt = a + (b - a) * (j / k) if k else a
                p = centre + s * (edge_pt - centre)
                p = p / np.linalg.norm(p) * _radius_profile(s)
                grid[(k, j)] = add(key, p)
        for k in range(n):
            for j in range(k + 1):
                # counter-clockwise seen from outside (corners are CCW)
                tris.append((grid[(k, j)], grid[(k + 1, j)], grid[(k + 1, j + 1)]))
                rim.append(k == n - 1)
                if j < k:
                    tris.append((grid[(k, j)], grid[(k + 1, j + 1)], grid[(k, j + 1)]))
                    rim.append(k == n - 1)
    return np.array(pts), np.array(tris), np.array(rim)


def _vertex_normals(pts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    nrm = np.zeros_like(pts)
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    fn = np.cross(b - a, c - a)
    for i in range(3):
        np.add.at(nrm, tris[:, i], fn)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    return nrm


def _compact(pts, nrm, col, tris):
    """Keep only the vertices `tris` uses; return (pts, tris, nrm, col)."""
    used = np.unique(tris)
    remap = -np.ones(len(pts), dtype=int)
    remap[used] = np.arange(len(used))
    return pts[used], remap[tris], nrm[used], col[used]


def _merge_panels(polys: list[np.ndarray], seed: int, base_srgb):
    """Merge panels into a panel mesh and a seam (rim band) mesh, each as
    (points, tris, normals, colours). Normals are computed per panel over the
    whole panel so shading is smooth into the groove and creased at its
    bottom. Per-panel shade variation (worn leather) goes in displayColor."""
    rng = np.random.default_rng(seed)
    seam_lin = np.array(_lin3(SEAM_SRGB))
    groups = {False: [[], [], [], []], True: [[], [], [], []]}
    offsets = {False: 0, True: 0}
    for poly in polys:
        p, t, rim = _panel_mesh(poly)
        nrm = _vertex_normals(p, t)
        shade = 1.0 + rng.uniform(-0.035, 0.02)
        base = np.clip(np.array(_lin3(base_srgb)) * shade, 0.0, 1.0)
        for is_rim in (False, True):
            col = np.tile(seam_lin if is_rim else base, (len(p), 1))
            cp, ct, cn, cc = _compact(p, nrm, col, t[rim == is_rim])
            g = groups[is_rim]
            g[0].append(cp)
            g[1].append(ct + offsets[is_rim])
            g[2].append(cn)
            g[3].append(cc)
            offsets[is_rim] += len(cp)
    out = []
    for is_rim in (False, True):
        out.append(tuple(np.vstack(a) for a in groups[is_rim]))
    return out[0], out[1]


# --------------------------------------------------------------------------- #
# USDA writing
# --------------------------------------------------------------------------- #
def _mesh_block(name: str, pts, tris, nrm, col, material: str, indent: str) -> str:
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    i2 = indent + "    "
    return (
        f'{indent}def Mesh "{name}" (\n'
        f'{i2}prepend apiSchemas = ["MaterialBindingAPI"]\n'
        f"{indent})\n"
        f"{indent}{{\n"
        f"{i2}uniform bool doubleSided = 0\n"
        f"{i2}float3[] extent = [({_f(lo[0])}, {_f(lo[1])}, {_f(lo[2])}), "
        f"({_f(hi[0])}, {_f(hi[1])}, {_f(hi[2])})]\n"
        f"{i2}int[] faceVertexCounts = {_int_list([3] * len(tris))}\n"
        f"{i2}int[] faceVertexIndices = {_int_list(tris.reshape(-1))}\n"
        f"{i2}rel material:binding = <{material}>\n"
        f"{i2}normal3f[] normals = {_vec3_list(nrm)} (\n"
        f'{i2}    interpolation = "vertex"\n'
        f"{i2})\n"
        f"{i2}point3f[] points = {_vec3_list(pts)}\n"
        f"{i2}color3f[] primvars:displayColor = {_vec3_list(col)} (\n"
        f'{i2}    interpolation = "vertex"\n'
        f"{i2})\n"
        f'{i2}uniform token subdivisionScheme = "none"\n'
        f"{indent}}}\n"
    )


def _preview_material(name: str, srgb, roughness: float, clearcoat: float) -> str:
    r, g, b = _lin3(srgb)
    root = f"/{NAME}/Looks/{name}"
    return f'''        def Material "{name}"
        {{
            token outputs:surface.connect = <{root}/Shader.outputs:surface>

            def Shader "Shader"
            {{
                uniform token info:id = "UsdPreviewSurface"
                float inputs:clearcoat = {_f(clearcoat)}
                float inputs:clearcoatRoughness = 0.08
                color3f inputs:diffuseColor = ({_f(r)}, {_f(g)}, {_f(b)})
                float inputs:metallic = 0
                float inputs:opacity = 1
                float inputs:roughness = {_f(roughness)}
                float inputs:specular = 0.5
                token outputs:surface
            }}
        }}
'''


def build(out_dir: pathlib.Path) -> dict:
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pentagons, hexagons = _truncated_icosahedron()
    # tilt the pattern so a hexagon/pentagon layout (not an axis) faces the
    # overview camera; purely cosmetic and deterministic
    ang = np.radians(17.0)
    rot = np.array(
        [[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]]
    )
    pentagons = [p @ rot.T for p in pentagons]
    hexagons = [h @ rot.T for h in hexagons]

    (wp, wt, wn, wc), wseam = _merge_panels(hexagons, seed=7, base_srgb=WHITE_SRGB)
    (bp, bt, bn, bc), bseam = _merge_panels(pentagons, seed=11, base_srgb=BLACK_SRGB)
    sp = np.vstack([wseam[0], bseam[0]])
    st = np.vstack([wseam[1], bseam[1] + len(wseam[0])])
    sn = np.vstack([wseam[2], bseam[2]])
    sc = np.vstack([wseam[3], bseam[3]])

    for arr in (wp, wn, bp, bn, sp, sn):
        assert np.isfinite(arr).all()

    looks = f"/{NAME}/Looks"
    body = "".join(
        [
            _mesh_block("WhitePanels", wp, wt, wn, wc, f"{looks}/WhiteLeather", "        "),
            _mesh_block("BlackPanels", bp, bt, bn, bc, f"{looks}/BlackLeather", "        "),
            _mesh_block("Seams", sp, st, sn, sc, f"{looks}/Seam", "        "),
        ]
    )
    materials = "".join(
        [
            _preview_material("WhiteLeather", WHITE_SRGB, 0.32, 0.6),
            _preview_material("BlackLeather", BLACK_SRGB, 0.30, 0.6),
            _preview_material("Seam", SEAM_SRGB, 0.7, 0.0),
        ]
    )
    # hollow thin shell: I = 2/3 m r^2
    inertia = 2.0 / 3.0 * MASS * RADIUS * RADIUS
    r = RADIUS
    text = f'''#usda 1.0
(
    defaultPrim = "{NAME}"
    doc = "Kazam estate soccer ball (gen_ball.py). Radius {_f(RADIUS)} m, origin at centre."
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "{NAME}" (
    kind = "component"
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysxRigidBodyAPI"]
)
{{
    bool physics:rigidBodyEnabled = 1
    bool physics:kinematicEnabled = 0
    float physics:mass = {_f(MASS)}
    point3f physics:centerOfMass = (0, 0, 0)
    float3 physics:diagonalInertia = ({_f(inertia)}, {_f(inertia)}, {_f(inertia)})
    quatf physics:principalAxes = (1, 0, 0, 0)
    float physxRigidBody:angularDamping = 2.0
    float physxRigidBody:linearDamping = 0.2

    def Sphere "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
    )
    {{
        float3[] extent = [(-{_f(r)}, -{_f(r)}, -{_f(r)}), ({_f(r)}, {_f(r)}, {_f(r)})]
        bool physics:collisionEnabled = 1
        uniform token purpose = "guide"
        double radius = {_f(r)}
        rel material:binding:physics = </{NAME}/PhysicsMaterials/BallRubber> (
            bindMaterialAs = "strongerThanDescendants"
        )
    }}

    def Xform "Visual"
    {{
{body}    }}

    def Scope "Looks"
    {{
{materials}    }}

    def Scope "PhysicsMaterials"
    {{
        def Material "BallRubber" (
            prepend apiSchemas = ["PhysicsMaterialAPI"]
        )
        {{
            float physics:dynamicFriction = 0.8
            float physics:restitution = 0.3
            float physics:staticFriction = 0.8
        }}
    }}
}}
'''
    path = out_dir / f"{NAME}.usda"
    path.write_text(text)

    allp = np.vstack([wp, bp, sp])
    lo = [min(float(allp[:, i].min()), -r) for i in range(3)]
    hi = [max(float(allp[:, i].max()), r) for i in range(3)]
    ntri = len(wt) + len(bt) + len(st)
    return {
        "files": [path.name],
        "bbox": {path.name: [[round(x, 4) for x in lo], [round(x, 4) for x in hi]]},
        "triangles": {path.name: int(ntri)},
        "root_prim": f"/{NAME}",
        "origin": "ball centre",
        "physics": {
            "rigid_body": True,
            "mass": MASS,
            "collider": "Sphere r=0.11 (guide)",
            "friction": 0.8,
            "restitution": 0.3,
        },
        "rest_height_z": RADIUS,
    }


def main() -> None:
    repo = pathlib.Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=pathlib.Path, default=repo / "build" / "estate-assets")
    args = ap.parse_args()
    print(json.dumps(build(args.out), indent=2))


if __name__ == "__main__":
    main()
