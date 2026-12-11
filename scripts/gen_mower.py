#!/usr/bin/env python3
"""Generate the Kazam mower robot (URDF and meshes) for Isaac Sim.

No mesh files are kept in this repo. This script builds them from the dimensions in
DESIGN_JSON at the bottom of this file, so the robot can be rebuilt and changed by anyone.

Run, from the repo root:

  uv run --with numpy --with trimesh --with matplotlib python scripts/gen_mower.py --size xl --out /tmp/kazam-mower

Without --out it writes to a new temporary folder and prints its path. Do not write inside the
repo except to build/, which is ignored by git.

Sizes: xl is the car-sized mower used by the Sim Jam entry (3.0 m long, 2.16 m wide, 78-inch deck,
1,210 kg). m60 is a smaller 60-inch version.

It writes, into --out:
  kazam_mower.urdf          odom -> base_x_joint (prismatic x) -> base_y_joint (prismatic y)
                            -> base_yaw_joint (revolute z) -> base_link (+ fixed arm_mount link)
  meshes/shell.obj, .stl    the cream body shell (a closed superellipsoid half)
  meshes/bumper.obj, .stl   the soft front bumper, a tube bent around the nose
  kazam_mower_full.glb      the whole coloured body in one file, for a quick look
  preview.png               front three-quarter and side views, with a 1.78 m person for scale
                            (skip with --no-preview; needs matplotlib)
  manifest.json             triangle counts, masses, mount point, collider list

scripts/upload_robot.py runs this script and uploads kazam_mower.urdf and meshes/*.obj as the
Viam File (archive package) kazam-mower-urdf that machine-configs/isaac.json downloads.

Frame: base_link, x forward, y left, z up, metres, origin on the ground under the midpoint of the
rear axle. The three base joints are virtual: viam-labs:isaac-sim moves the body by driving them.

Details:
- The URDF refers to meshes/shell.obj and meshes/bumper.obj relative to itself, so ship the URDF
  and the meshes/ folder together. Bump --build-stamp on every upload.
- Colliders on base_link are simple: boxes for the chassis, deck, shell and bumper, and cylinders
  for the 4 tyres, shrunk so nothing touches the ground (bottom 3 cm above it). Everything else is
  visual only.
- arm_mount is a fixed child link (prim /World/mower/arm_mount). Its origin is the top of the
  0.30 x 0.30 x 0.02 m steel plate on the roof: xl (0.64, -0.40, 1.3955) m, m60 (0.40, -0.16, 0.9399) m.
  The trim-arm frame in the machine config uses the same point in mm, with parent mower-joints.
- base_link mass is the design total minus the plate (xl 1195.9 + 14.1 kg). Centre of mass and
  inertia come from the design data.
- Colours are sRGB values. Whether Isaac's URDF importer reads them as sRGB or linear is unchecked.
"""
import argparse
import json
import math
import os
import sys
import tempfile

import numpy as np
import trimesh

COLLIDER_FLOOR = 0.03      # no collider below 3 cm: nothing touches the floor
PLATE_DENSITY = 7850.0     # steel mounting plate
CYL_SECTIONS = 28


# ----------------------------------------------------------------------------- geometry helpers
def sgnpow(v, e):
    return np.sign(v) * np.abs(v) ** e


def rot_for_axis(axis):
    """4x4 rotation taking a z-aligned primitive onto the given axis; plus URDF rpy for it."""
    if axis == "x":
        return trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0]), (0.0, math.pi / 2, 0.0)
    if axis == "y":
        return trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]), (math.pi / 2, 0.0, 0.0)
    return np.eye(4), (0.0, 0.0, 0.0)


def shell_mesh(part, n_eta=18, n_omega=64):
    """Upper half of the superellipsoid, closed by a flat bottom, with the wheel-arch clamp."""
    xc, yc, z0 = part["pos"]
    a, b, c = part["semi_axes"]
    e1, e2 = part["e1_vertical"], part["e2_horizontal"]
    clamp = part.get("wheel_arch_clamp")
    # denser rings near the equator (steep wall) and near the roof edge
    eta = np.linspace(0.0, 1.0, n_eta) ** 1.0 * (math.pi / 2)
    eta = eta[:-1]                                    # pole added separately
    omega = np.linspace(-math.pi, math.pi, n_omega, endpoint=False)
    E, W = np.meshgrid(eta, omega, indexing="ij")
    x = xc + a * sgnpow(np.cos(E), e1) * sgnpow(np.cos(W), e2)
    y = yc + b * sgnpow(np.cos(E), e1) * sgnpow(np.sin(W), e2)
    z = z0 + c * sgnpow(np.sin(E), e1)
    if clamp:
        m = (x < clamp["if_x_below"]) & (z < clamp["if_z_below"])
        y = np.where(m, np.clip(y, -clamp["clamp_abs_y_to"], clamp["clamp_abs_y_to"]), y)
    verts = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    pole = len(verts)
    bottom = pole + 1
    verts = np.vstack([verts, [xc, yc, z0 + c], [xc, yc, z0]])
    faces = []
    idx = lambda i, j: i * n_omega + (j % n_omega)
    for i in range(len(eta) - 1):
        for j in range(n_omega):
            p00, p01, p10, p11 = idx(i, j), idx(i, j + 1), idx(i + 1, j), idx(i + 1, j + 1)
            faces += [[p00, p01, p11], [p00, p11, p10]]
    top = len(eta) - 1
    for j in range(n_omega):
        faces.append([idx(top, j), idx(top, j + 1), pole])
        faces.append([idx(0, j + 1), idx(0, j), bottom])
    m = trimesh.Trimesh(verts, np.array(faces), process=True)
    m.fix_normals()
    return m


def bumper_mesh(part, shell, n_arc=24, n_ring=12):
    """Capsule-section tube bent around the nose: straight middle along y, ends swept back."""
    cx, cy, cz = part["pos"]
    r = part["radius"]
    half = part["length"] / 2.0
    # path in the xy plane: straight segment |y| <= 0.55*half, then quarter-ish arcs swept back
    straight = 0.55 * half
    bend_r = max(half - straight, 1e-3) * 1.6
    path = []
    for t in np.linspace(-1, 1, n_arc):
        s = t * half
        if abs(s) <= straight:
            path.append((cx, cy + s))
        else:
            ang = (abs(s) - straight) / bend_r          # radians swept
            sign = 1 if s > 0 else -1
            px = cx - bend_r * (1 - math.cos(ang))
            py = cy + sign * (straight + bend_r * math.sin(ang))
            path.append((px, py))
    path = np.array(path)
    tang = np.gradient(path, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    normal = np.stack([tang[:, 1], -tang[:, 0]], axis=1)  # points outward (+x at the middle)
    verts = []
    th = np.linspace(0, 2 * math.pi, n_ring, endpoint=False)
    for (px, py), (nx, ny) in zip(path, normal):
        for t in th:
            # slightly taller than deep: a soft bumper band
            verts.append((px + r * math.cos(t) * nx, py + r * math.cos(t) * ny, cz + 1.25 * r * math.sin(t)))
    verts = np.array(verts)
    faces = []
    for i in range(len(path) - 1):
        for j in range(n_ring):
            a0, a1 = i * n_ring + j, i * n_ring + (j + 1) % n_ring
            b0, b1 = a0 + n_ring, a1 + n_ring
            faces += [[a0, a1, b1], [a0, b1, b0]]
    c0 = len(verts)
    c1 = c0 + 1
    verts = np.vstack([verts, [*path[0], cz], [*path[-1], cz]])
    last = (len(path) - 1) * n_ring
    for j in range(n_ring):
        faces.append([c0, (j + 1) % n_ring, j])
        faces.append([c1, last + j, last + (j + 1) % n_ring])
    m = trimesh.Trimesh(verts, np.array(faces), process=True)
    m.fix_normals()
    return m


def primitive_mesh(part):
    s = part["shape"]
    pos = np.array(part["pos"], float)
    if s == "box":
        m = trimesh.creation.box(extents=part["size"])
    elif s == "cylinder":
        m = trimesh.creation.cylinder(radius=part["radius"], height=part["length"], sections=CYL_SECTIONS)
        m.apply_transform(rot_for_axis(part["axis"])[0])
    elif s == "capsule":
        m = trimesh.creation.capsule(height=part["length"], radius=part["radius"], count=[12, 12])
        m.apply_transform(rot_for_axis(part["axis"])[0])
    else:
        raise ValueError(s)
    m.apply_translation(pos)
    return m


def rim_mesh(part, t=0.014):
    """A pinstripe slab drawn as its 4 edge bands (what is visible outside the part it wraps)."""
    sx, sy, sz = part["size"]
    x, y, z = part["pos"]
    bands = []
    for ex, ey, ox, oy in ((sx, t, 0, sy / 2 - t / 2), (sx, t, 0, -sy / 2 + t / 2),
                           (t, sy, sx / 2 - t / 2, 0), (t, sy, -sx / 2 + t / 2, 0)):
        b = trimesh.creation.box(extents=(ex, ey, sz)); b.apply_translation((x + ox, y + oy, z)); bands.append(b)
    return trimesh.util.concatenate(bands)


def shell_height(sp, x, y):
    """z of the shell top surface at (x, y) (the superellipsoid's own equation), or None if outside."""
    xc, yc, z0 = sp["pos"]; a, b, c = sp["semi_axes"]; e1, e2 = sp["e1_vertical"], sp["e2_horizontal"]
    r = (abs((x - xc) / a) ** (2 / e2) + abs((y - yc) / b) ** (2 / e2)) ** (e2 / e1)
    return None if r >= 1 else z0 + c * (1 - r) ** (e1 / 2)


def snap_to_shell(parts, sp):
    """Sit the grab handles on the shell surface (the design data puts them at a fixed z that floats where
    the roof curves away). Edits the part dicts in place; returns {name: (old_z, new_z)}."""
    out = {}
    for p in parts:
        if p["name"].startswith("handle_"):
            x, y, z = p["pos"]
            h = shell_height(sp, x, y)
            if h is not None:
                nz = round(h + p["radius"] * 0.6, 4)
                out[p["name"]] = (z, nz)
                p["pos"] = [x, y, nz]
    return out


# ----------------------------------------------------------------------------- URDF writing
def f(v):
    return " ".join(f"{x:.5g}" for x in v)


def origin(xyz, rpy=(0, 0, 0)):
    return f'<origin xyz="{f(xyz)}" rpy="{f(rpy)}"/>'


def urdf_geom_for_part(part):
    """List of (origin_xyz, rpy, geometry_xml) for a primitive part. Capsule -> cylinder + 2 spheres."""
    s = part["shape"]
    p = part["pos"]
    if s == "box":
        return [(p, (0, 0, 0), f'<box size="{f(part["size"])}"/>')]
    if s == "cylinder":
        rpy = rot_for_axis(part["axis"])[1]
        return [(p, rpy, f'<cylinder radius="{part["radius"]:.5g}" length="{part["length"]:.5g}"/>')]
    if s == "capsule":
        rpy = rot_for_axis(part["axis"])[1]
        ax = {"x": 0, "y": 1, "z": 2}[part["axis"]]
        out = [(p, rpy, f'<cylinder radius="{part["radius"]:.5g}" length="{part["length"]:.5g}"/>')]
        for sgn in (-1, 1):
            q = list(p)
            q[ax] += sgn * part["length"] / 2
            out.append((q, (0, 0, 0), f'<sphere radius="{part["radius"]:.5g}"/>'))
        return out
    raise ValueError(s)


def box_inertia(m, sx, sy, sz):
    return (m * (sy * sy + sz * sz) / 12, m * (sx * sx + sz * sz) / 12, m * (sx * sx + sy * sy) / 12)


def build_colliders(parts_by_name, shell_part):
    """A few boxes and cylinders, none below COLLIDER_FLOOR. Returns list of (name, xyz, rpy, geom_xml)."""
    cols = []
    for nm in ("chassis", "deck"):
        p = parts_by_name[nm]
        sx, sy, sz = p["size"]
        x, y, z = p["pos"]
        lo = max(z - sz / 2, COLLIDER_FLOOR)
        hi = z + sz / 2
        cols.append((nm, (x, y, (lo + hi) / 2), (0, 0, 0), f'<box size="{f((sx, sy, hi - lo))}"/>'))
    # shell as a box: x0..x1, +-b, z0..top
    xc, _, z0 = shell_part["pos"]
    a, b, c = shell_part["semi_axes"]
    cols.append(("shell", (xc, 0, z0 + c / 2), (0, 0, 0), f'<box size="{f((2 * a, 2 * b, c))}"/>'))
    # bumper as a box around the capsule
    bp = parts_by_name["bumper"]
    r, L = bp["radius"], bp["length"]
    cols.append(("bumper", bp["pos"], (0, 0, 0), f'<box size="{f((2 * r, L + 2 * r, 2.5 * r))}"/>'))
    # tyres and casters: cylinders shrunk so their bottom clears the floor by COLLIDER_FLOOR
    for nm, p in parts_by_name.items():
        if p.get("collider") and p["shape"] == "cylinder" and ("tyre" in nm):
            rr = p["pos"][2] - COLLIDER_FLOOR
            cols.append((nm, p["pos"], rot_for_axis(p["axis"])[1],
                         f'<cylinder radius="{rr:.5g}" length="{p["length"]:.5g}"/>'))
    return cols


def write_urdf(path, size_key, sz, palette, parts, shell_part, plate, mesh_rel, args):
    mb = sz["mass_budget"]
    total = float(mb["total_kg"])
    px, py, pz = plate["size"]
    plate_mass = round(PLATE_DENSITY * px * py * pz, 2)
    base_mass = total - plate_mass
    com = mb["com_m"]
    I = mb["approx_inertia_about_com_kgm2"]
    mount_xyz = (plate["pos"][0], plate["pos"][1], plate["pos"][2] + pz / 2)  # top of the plate
    parts_by_name = {p["name"]: p for p in parts}

    L = ['<?xml version="1.0"?>',
         f'<!-- Kazam mower, size {size_key}: generated by scripts/gen_mower.py. Do not edit by hand. -->',
         f'<!-- build: {args.build_stamp} (bump on every upload so the module re-imports) -->',
         '<!-- Frame: x forward, y left, z up, metres; base_link origin on the ground under the rear-axle midpoint. -->',
         '<robot name="kazam_mower">']
    for key, col in palette.items():
        rgb = col["use"]
        L.append(f'  <material name="{key}"><color rgba="{f(rgb)} 1"/></material>')
    tiny = '<inertial><mass value="0.01"/><inertia ixx="1e-05" iyy="1e-05" izz="1e-05" ixy="0" ixz="0" iyz="0"/></inertial>'
    for ln in ("odom", "base_x_link", "base_y_link"):
        L.append(f'  <link name="{ln}">{tiny}</link>')
    lim = 'effort="100000"'
    L += ['  <joint name="base_x_joint" type="prismatic">' + origin((0, 0, 0)) +
          '<parent link="odom"/><child link="base_x_link"/><axis xyz="1 0 0"/>'
          f'<limit lower="-50" upper="50" {lim} velocity="5"/><dynamics damping="0" friction="0"/></joint>',
          '  <joint name="base_y_joint" type="prismatic">' + origin((0, 0, 0)) +
          '<parent link="base_x_link"/><child link="base_y_link"/><axis xyz="0 1 0"/>'
          f'<limit lower="-50" upper="50" {lim} velocity="5"/><dynamics damping="0" friction="0"/></joint>',
          '  <joint name="base_yaw_joint" type="revolute">' + origin((0, 0, 0)) +
          '<parent link="base_y_link"/><child link="base_link"/><axis xyz="0 0 1"/>'
          f'<limit lower="-6.28318531" upper="6.28318531" {lim} velocity="3"/><dynamics damping="0" friction="0"/></joint>']

    L.append('  <link name="base_link">')
    L.append(f'    <!-- {base_mass:.1f} kg (design total {total:.0f} kg minus the {plate_mass} kg mount plate); inertia about the COM from the design data -->')
    L.append(f'    <inertial>{origin(com)}<mass value="{base_mass:.2f}"/>'
             f'<inertia ixx="{I["ixx"]}" iyy="{I["iyy"]}" izz="{I["izz"]}" ixy="0" ixz="0" iyz="0"/></inertial>')
    # visuals
    L.append(f'    <visual name="shell">{origin((0, 0, 0))}<geometry><mesh filename="{mesh_rel["shell"]}"/></geometry><material name="shell_cream"/></visual>')
    L.append(f'    <visual name="bumper">{origin((0, 0, 0))}<geometry><mesh filename="{mesh_rel["bumper"]}"/></geometry><material name="bumper_black"/></visual>')
    for p in parts:
        if p["shape"] == "superellipsoid_upper_half" or p["name"] in ("bumper", "arm_mount_plate"):
            continue
        for k, (xyz, rpy, g) in enumerate(urdf_geom_for_part(p)):
            nm = p["name"] + (f"_{k}" if k else "")
            L.append(f'    <visual name="{nm}">{origin(xyz, rpy)}<geometry>{g}</geometry><material name="{p["color"]}"/></visual>')
    # colliders
    cols = build_colliders(parts_by_name, shell_part)
    for nm, xyz, rpy, g in cols:
        L.append(f'    <collision name="{nm}_col">{origin(xyz, rpy)}<geometry>{g}</geometry></collision>')
    L.append('  </link>')

    # arm mount: a separate fixed link so it gets a stable prim path /World/mower/arm_mount
    ixx, iyy, izz = box_inertia(plate_mass, px, py, pz)
    L.append('  <link name="arm_mount">')
    L.append(f'    <inertial>{origin((0, 0, -pz / 2))}<mass value="{plate_mass}"/>'
             f'<inertia ixx="{ixx:.4g}" iyy="{iyy:.4g}" izz="{izz:.4g}" ixy="0" ixz="0" iyz="0"/></inertial>')
    L.append(f'    <visual>{origin((0, 0, -pz / 2))}<geometry><box size="{f(plate["size"])}"/></geometry><material name="{plate["color"]}"/></visual>')
    L.append(f'    <collision>{origin((0, 0, -pz / 2))}<geometry><box size="{f(plate["size"])}"/></geometry></collision>')
    L.append('  </link>')
    L.append(f'  <joint name="arm_mount_fixed" type="fixed">{origin(mount_xyz)}<parent link="base_link"/><child link="arm_mount"/></joint>')

    sensors = []
    if args.sensor_links:
        for fname, link in (("eye-left", "eye_left"), ("eye-right", "eye_right"), ("lidar", "lidar_link")):
            fr = sz["frames"][fname]
            pitch = math.radians(fr.get("pitch_down_deg", 0.0))
            L.append(f'  <link name="{link}"><inertial><mass value="0.2"/><inertia ixx="1e-04" iyy="1e-04" izz="1e-04" ixy="0" ixz="0" iyz="0"/></inertial></link>')
            L.append(f'  <joint name="{link}_fixed" type="fixed">{origin(fr["translation_m"], (0, pitch, 0))}<parent link="base_link"/><child link="{link}"/></joint>')
            sensors.append(link)
    L.append('</robot>')
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")
    return dict(base_mass=base_mass, plate_mass=plate_mass, mount_xyz=mount_xyz, colliders=[c[0] for c in cols],
                sensor_links=sensors, visual_count=sum(1 for l in L if "<visual" in l))


# ----------------------------------------------------------------------------- preview
def shade(mesh, rgb, light):
    n = mesh.face_normals
    lam = np.clip(n @ light, 0, 1)
    k = 0.38 + 0.62 * lam
    return np.clip(np.outer(k, rgb), 0, 1)


def person_mesh(x, y, h=1.78):
    legs = trimesh.creation.box(extents=(0.22, 0.36, h * 0.47)); legs.apply_translation((x, y, h * 0.235))
    torso = trimesh.creation.box(extents=(0.26, 0.46, h * 0.36)); torso.apply_translation((x, y, h * 0.47 + h * 0.18))
    head = trimesh.creation.icosphere(subdivisions=2, radius=h * 0.07); head.apply_translation((x, y, h - h * 0.07))
    return trimesh.util.concatenate([legs, torso, head])


def render_preview(path, items, size_key, ext, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    light = np.array([0.55, 0.45, 0.85]); light /= np.linalg.norm(light)
    fig = plt.figure(figsize=(16, 8.4), dpi=100, facecolor="#dfe9d6")
    views = [(fig.add_axes([-0.06, -0.12, 0.78, 1.16], projection="3d"), 35, 13, "three-quarter front (as shot1)", False),
             (fig.add_axes([0.62, 0.24, 0.40, 0.74], projection="3d"), 90, 0, "side, with 1.78 m person", True)]
    x0, x1 = ext["x"]; hw = ext["hw"]; top = ext["top"]
    for ax, azim, elev, label, with_person in views:
        ax.set_proj_type("ortho" if with_person else "persp", **({} if with_person else {"focal_length": 0.6}))
        d = np.array([math.cos(math.radians(elev)) * math.cos(math.radians(azim)),
                      math.cos(math.radians(elev)) * math.sin(math.radians(azim)),
                      math.sin(math.radians(elev))])
        tris, cols = [], []
        its = list(items)
        if with_person:
            its.append(("person", person_mesh(x0 - 0.7, 0.0), np.array([0.35, 0.42, 0.55])))
        for _, m, rgb in its:
            if _ != "shell" and max(m.extents) > 0.5:   # split big faces so the painter's sort works
                v, fc = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=0.09)
                m = trimesh.Trimesh(v, fc, process=False)
            keep = (m.face_normals @ d) > 1e-6         # back-face culling
            tris.append(m.vertices[m.faces[keep]])
            cols.append(shade(m, rgb, light)[keep])
        tris = np.concatenate(tris); cols = np.concatenate(cols)
        ax.computed_zorder = False
        gx = (x0 - (1.3 if with_person else 0.6), x1 + 0.6); gy = (-hw - 0.8, hw + 0.8)
        ground = Poly3DCollection([[(gx[0], gy[0], 0), (gx[1], gy[0], 0), (gx[1], gy[1], 0), (gx[0], gy[1], 0)]],
                                  facecolor=(0.42, 0.62, 0.30), edgecolor="none", zorder=0)
        ax.add_collection3d(ground)
        pc = Poly3DCollection(tris, facecolors=cols, edgecolors=cols, linewidths=0.15, zorder=1)
        pc.set_sort_zpos(None)
        ax.add_collection3d(pc)
        span = max(gx[1] - gx[0], gy[1] - gy[0])
        cx, cy = (gx[0] + gx[1]) / 2, 0
        if with_person:
            ax.set_xlim(gx); ax.set_ylim(-span / 2, span / 2); ax.set_zlim(0, span)
            ax.set_zlim(0, span * 0.6); ax.set_box_aspect((1, 1, 0.6), zoom=1.3)
        else:
            span = (x1 - x0) * 1.25
            cx = (x0 + x1) / 2
            ax.set_xlim(cx - span / 2, cx + span / 2); ax.set_ylim(-span / 2, span / 2); ax.set_zlim(0, span * 0.5)
            ax.set_box_aspect((1, 1, 0.5), zoom=1.25)
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        ax.set_facecolor(fig.get_facecolor())
        ax.set_title(label, fontsize=11, y=0.98)
    fig.text(0.66, 0.22, title, fontsize=11, family="monospace", va="top")
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", choices=["m60", "xl"], default="xl")
    ap.add_argument("--out", help="output folder (default: a new temporary folder)")
    ap.add_argument("--design", help="a design JSON file to use instead of DESIGN_JSON below")
    ap.add_argument("--build-stamp", default="0.0.1")
    ap.add_argument("--sensor-links", action="store_true",
                    help="also emit fixed links eye_left, eye_right, lidar_link at the design's sensor frames")
    ap.add_argument("--no-preview", action="store_true")
    args = ap.parse_args()

    if args.design:
        with open(args.design) as fh:
            design = json.load(fh)
    else:
        design = json.loads(DESIGN_JSON)
    sz = design["sizes"][args.size]
    palette = design["palette"]
    parts = sz["parts"]
    shell_part = next(p for p in parts if p["shape"] == "superellipsoid_upper_half")
    plate = next(p for p in parts if p["name"] == "arm_mount_plate")
    bumper_part = next(p for p in parts if p["name"] == "bumper")

    out = os.path.abspath(args.out) if args.out else tempfile.mkdtemp(prefix="kazam-mower-")
    os.makedirs(os.path.join(out, "meshes"), exist_ok=True)

    shell = shell_mesh(shell_part)
    snapped = snap_to_shell(parts, shell_part)
    bumper = bumper_mesh(bumper_part, shell)
    for nm, m in (("shell", shell), ("bumper", bumper)):
        m.export(os.path.join(out, "meshes", f"{nm}.obj"), include_normals=True)
        m.export(os.path.join(out, "meshes", f"{nm}.stl"))
    mesh_rel = {"shell": "meshes/shell.obj", "bumper": "meshes/bumper.obj"}

    info = write_urdf(os.path.join(out, "kazam_mower.urdf"), args.size, sz, palette, parts, shell_part,
                      plate, mesh_rel, args)

    # coloured body for preview / glb
    items = [("shell", shell, np.array(palette["shell_cream"]["use"])),
             ("bumper", bumper, np.array(palette["bumper_black"]["use"]))]
    for p in parts:
        if p["shape"] == "superellipsoid_upper_half" or p["name"] == "bumper":
            continue
        if "pinstripe" in p["name"]:
            items.append((p["name"], rim_mesh(p), np.array(palette[p["color"]]["use"])))
        else:
            items.append((p["name"], primitive_mesh(p), np.array(palette[p["color"]]["use"])))
    scene = trimesh.Scene()
    for nm, m, rgb in items:
        mm = m.copy()
        mm.visual.face_colors = np.append(np.array(rgb) * 255, 255).astype(np.uint8)
        scene.add_geometry(mm, geom_name=nm)
    scene.export(os.path.join(out, "kazam_mower_full.glb"))
    total_tris = int(sum(len(m.faces) for _, m, _ in items))

    allv = np.vstack([m.vertices for _, m, _ in items])
    ext = {"x": (float(allv[:, 0].min()), float(allv[:, 0].max())), "hw": float(np.abs(allv[:, 1]).max()),
           "top": float(allv[:, 2].max())}
    manifest = {
        "size": args.size, "label": sz.get("label"),
        "files": ["kazam_mower.urdf", "meshes/shell.obj", "meshes/shell.stl", "meshes/bumper.obj",
                  "meshes/bumper.stl", "kazam_mower_full.glb", "preview.png"],
        "triangles": {"shell": int(len(shell.faces)), "bumper": int(len(bumper.faces)),
                      "preview_total_incl_primitives": total_tris},
        "watertight": {"shell": bool(shell.is_watertight), "bumper": bool(bumper.is_watertight)},
        "extent_m": {"x": ext["x"], "half_width": ext["hw"], "top": ext["top"]},
        "mass_kg": {"base_link": round(info["base_mass"], 2), "arm_mount": info["plate_mass"],
                    "total": sz["mass_budget"]["total_kg"], "com": sz["mass_budget"]["com_m"]},
        "arm_mount_link_origin_m": [round(v, 4) for v in info["mount_xyz"]],
        "trim_arm_frame_mm_parent_mower_joints": [round(v * 1000, 1) for v in info["mount_xyz"]],
        "colliders_on_base_link": info["colliders"],
        "sensor_links": info["sensor_links"],
        "handles_snapped_z": snapped,
        "urdf_visual_elements": info["visual_count"],
    }
    with open(os.path.join(out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)

    if not args.no_preview:
        title = (f"Kazam mower {args.size.upper()}  (gen_mower.py)\n"
                 f"L {ext['x'][1] - ext['x'][0]:.2f} m  W {2 * ext['hw']:.2f} m  H {ext['top']:.2f} m\n"
                 f"mass {sz['mass_budget']['total_kg']} kg, COM {sz['mass_budget']['com_m']}\n"
                 f"arm_mount {manifest['arm_mount_link_origin_m']} m\n"
                 f"shell {manifest['triangles']['shell']} tris, bumper {manifest['triangles']['bumper']} tris")
        render_preview(os.path.join(out, "preview.png"), items, args.size, ext, title)
    print(json.dumps(manifest, indent=2))
    print(f"Wrote {out}", file=sys.stderr)


# ----------------------------------------------------------------------------- design data
# Dimensions, masses and colours of both sizes, in base_link metres. Edit these to change the robot.
DESIGN_JSON = r"""
{
 "palette": {
  "shell_cream": {"use": [0.91, 0.84, 0.76]},
  "chassis_aubergine": {"use": [0.34, 0.21, 0.24]},
  "accent_yellow": {"use": [0.92, 0.66, 0.24]},
  "hub_yellow": {"use": [0.92, 0.66, 0.24]},
  "bumper_black": {"use": [0.13, 0.11, 0.11]},
  "tyre_black": {"use": [0.1, 0.09, 0.09]},
  "lens_grey": {"use": [0.7, 0.69, 0.67]},
  "camera_glass": {"use": [0.04, 0.04, 0.05]},
  "lidar_band": {"use": [0.2, 0.12, 0.15]},
  "beacon_amber": {"use": [0.95, 0.62, 0.15]},
  "estop_red": {"use": [0.74, 0.25, 0.16]}
 },
 "sizes": {
  "m60": {
   "label": "Kazam M60 as drawn (60-inch deck)",
   "mass_budget": {"total_kg": 538, "com_m": [0.51, 0.0, 0.353], "approx_inertia_about_com_kgm2": {"ixx": 43.5, "iyy": 143.7, "izz": 133.6}},
   "frames": {"eye-left": {"parent": "base_link", "translation_m": [1.392, 0.45, 0.71], "pitch_down_deg": 20.0, "quat_wxyz_xforward": [0.98481, 0.0, 0.17365, 0.0]}, "eye-right": {"parent": "base_link", "translation_m": [1.392, -0.45, 0.71], "pitch_down_deg": 20.0, "quat_wxyz_xforward": [0.98481, 0.0, 0.17365, 0.0]}, "lidar": {"parent": "base_link", "translation_m": [1.02, -0.06, 0.97], "note": "scan plane at window band centre"}},
   "parts": [
    {"name": "rear_tyre_left", "shape": "cylinder", "pos": [0, 0.61, 0.36], "color": "tyre_black", "collider": true, "radius": 0.36, "length": 0.28, "axis": "y"},
    {"name": "rear_hub_left", "shape": "cylinder", "pos": [0, 0.73, 0.36], "color": "hub_yellow", "collider": false, "radius": 0.17, "length": 0.05, "axis": "y"},
    {"name": "caster_tyre_left", "shape": "cylinder", "pos": [1.4, 0.49, 0.15], "color": "tyre_black", "collider": true, "radius": 0.15, "length": 0.16, "axis": "y"},
    {"name": "caster_hub_left", "shape": "cylinder", "pos": [1.4, 0.49, 0.15], "color": "hub_yellow", "collider": false, "radius": 0.0825, "length": 0.17, "axis": "y"},
    {"name": "caster_fork_left", "shape": "box", "pos": [1.4375, 0.49, 0.338], "color": "chassis_aubergine", "collider": false, "size": [0.195, 0.11000000000000001, 0.09599999999999997]},
    {"name": "caster_arm_left", "shape": "box", "pos": [1.3875, 0.49, 0.356], "color": "chassis_aubergine", "collider": false, "size": [0.2749999999999998, 0.1, 0.08]},
    {"name": "roller_front_left", "shape": "cylinder", "pos": [1.17, 0.825, 0.06], "color": "tyre_black", "collider": false, "radius": 0.04, "length": 0.05, "axis": "y"},
    {"name": "roller_rear_left", "shape": "cylinder", "pos": [0.5, 0.825, 0.06], "color": "tyre_black", "collider": false, "radius": 0.04, "length": 0.05, "axis": "y"},
    {"name": "rear_tyre_right", "shape": "cylinder", "pos": [0, -0.61, 0.36], "color": "tyre_black", "collider": true, "radius": 0.36, "length": 0.28, "axis": "y"},
    {"name": "rear_hub_right", "shape": "cylinder", "pos": [0, -0.73, 0.36], "color": "hub_yellow", "collider": false, "radius": 0.17, "length": 0.05, "axis": "y"},
    {"name": "caster_tyre_right", "shape": "cylinder", "pos": [1.4, -0.49, 0.15], "color": "tyre_black", "collider": true, "radius": 0.15, "length": 0.16, "axis": "y"},
    {"name": "caster_hub_right", "shape": "cylinder", "pos": [1.4, -0.49, 0.15], "color": "hub_yellow", "collider": false, "radius": 0.0825, "length": 0.17, "axis": "y"},
    {"name": "caster_fork_right", "shape": "box", "pos": [1.4375, -0.49, 0.338], "color": "chassis_aubergine", "collider": false, "size": [0.195, 0.11000000000000001, 0.09599999999999997]},
    {"name": "caster_arm_right", "shape": "box", "pos": [1.3875, -0.49, 0.356], "color": "chassis_aubergine", "collider": false, "size": [0.2749999999999998, 0.1, 0.08]},
    {"name": "roller_front_right", "shape": "cylinder", "pos": [1.17, -0.825, 0.06], "color": "tyre_black", "collider": false, "radius": 0.04, "length": 0.05, "axis": "y"},
    {"name": "roller_rear_right", "shape": "cylinder", "pos": [0.5, -0.825, 0.06], "color": "tyre_black", "collider": false, "radius": 0.04, "length": 0.05, "axis": "y"},
    {"name": "deck", "shape": "box", "pos": [0.82, 0, 0.135], "color": "chassis_aubergine", "collider": true, "size": [0.8, 1.6, 0.12]},
    {"name": "deck_pinstripe", "shape": "box", "pos": [0.82, 0, 0.1], "color": "accent_yellow", "collider": false, "size": [0.812, 1.612, 0.022]},
    {"name": "spindle_0", "shape": "cylinder", "pos": [0.82, -0.5333, 0.225], "color": "lens_grey", "collider": false, "radius": 0.07, "length": 0.06, "axis": "z"},
    {"name": "spindle_1", "shape": "cylinder", "pos": [0.9, 0.0, 0.225], "color": "lens_grey", "collider": false, "radius": 0.07, "length": 0.06, "axis": "z"},
    {"name": "spindle_2", "shape": "cylinder", "pos": [0.82, 0.5333, 0.225], "color": "lens_grey", "collider": false, "radius": 0.07, "length": 0.06, "axis": "z"},
    {"name": "chassis", "shape": "box", "pos": [0.55, 0, 0.37], "color": "chassis_aubergine", "collider": true, "size": [1.5, 0.8799999999999999, 0.30000000000000004]},
    {"name": "chassis_pinstripe", "shape": "box", "pos": [0.6, 0, 0.49], "color": "accent_yellow", "collider": false, "size": [1.54, 1.112, 0.02]},
    {"name": "bumper", "shape": "capsule", "pos": [1.48, 0, 0.42], "color": "bumper_black", "collider": true, "radius": 0.08, "length": 0.94, "axis": "y"},
    {"name": "shell", "shape": "superellipsoid_upper_half", "pos": [0.62, 0, 0.48], "color": "shell_cream", "collider": true, "semi_axes": [0.88, 0.55, 0.44000000000000006], "e1_vertical": 0.35, "e2_horizontal": 0.5, "wheel_arch_clamp": {"if_x_below": 0.42, "if_z_below": 0.77, "clamp_abs_y_to": 0.44}, "collider_note": "use a box collider (x0..x1, +-shell_hw, z0..top) or convex hull; not the mesh"},
    {"name": "headlight_bezel_left", "shape": "cylinder", "pos": [1.4554, 0.34, 0.64], "color": "chassis_aubergine", "collider": false, "radius": 0.115, "length": 0.05, "axis": "x"},
    {"name": "headlight_lens_left", "shape": "cylinder", "pos": [1.4704, 0.34, 0.64], "color": "lens_grey", "collider": false, "radius": 0.085, "length": 0.04, "axis": "x"},
    {"name": "eye_cam_left", "shape": "cylinder", "pos": [1.3775, 0.45, 0.71], "color": "camera_glass", "collider": false, "radius": 0.018, "length": 0.03, "axis": "x"},
    {"name": "headlight_bezel_right", "shape": "cylinder", "pos": [1.4554, -0.34, 0.64], "color": "chassis_aubergine", "collider": false, "radius": 0.115, "length": 0.05, "axis": "x"},
    {"name": "headlight_lens_right", "shape": "cylinder", "pos": [1.4704, -0.34, 0.64], "color": "lens_grey", "collider": false, "radius": 0.085, "length": 0.04, "axis": "x"},
    {"name": "eye_cam_right", "shape": "cylinder", "pos": [1.3775, -0.45, 0.71], "color": "camera_glass", "collider": false, "radius": 0.018, "length": 0.03, "axis": "x"},
    {"name": "lidar_base_ring", "shape": "cylinder", "pos": [1.02, -0.06, 0.93], "color": "accent_yellow", "collider": false, "radius": 0.105, "length": 0.02, "axis": "z"},
    {"name": "lidar_window", "shape": "cylinder", "pos": [1.02, -0.06, 0.97], "color": "lidar_band", "collider": false, "radius": 0.1, "length": 0.06, "axis": "z"},
    {"name": "lidar_cap", "shape": "cylinder", "pos": [1.02, -0.06, 1.0275], "color": "shell_cream", "collider": false, "radius": 0.1, "length": 0.055, "axis": "z"},
    {"name": "estop_ring", "shape": "cylinder", "pos": [0.72, 0.22, 0.9275], "color": "accent_yellow", "collider": false, "radius": 0.05, "length": 0.015, "axis": "z"},
    {"name": "estop_button", "shape": "cylinder", "pos": [0.72, 0.22, 0.955], "color": "estop_red", "collider": false, "radius": 0.035, "length": 0.04, "axis": "z"},
    {"name": "beacon_post", "shape": "cylinder", "pos": [0.3, 0.2, 0.98], "color": "tyre_black", "collider": false, "radius": 0.03, "length": 0.12, "axis": "z"},
    {"name": "beacon_lens", "shape": "cylinder", "pos": [0.3, 0.2, 1.09], "color": "beacon_amber", "collider": false, "radius": 0.045, "length": 0.1, "axis": "z", "emissive": true},
    {"name": "handle_fl", "shape": "capsule", "pos": [1.15, 0.42, 0.944], "color": "accent_yellow", "collider": false, "radius": 0.013, "length": 0.12, "axis": "x"},
    {"name": "handle_fr", "shape": "capsule", "pos": [1.15, -0.42, 0.944], "color": "accent_yellow", "collider": false, "radius": 0.013, "length": 0.12, "axis": "x"},
    {"name": "handle_rl", "shape": "capsule", "pos": [0.05, 0.42, 0.9387], "color": "accent_yellow", "collider": false, "radius": 0.013, "length": 0.12, "axis": "x"},
    {"name": "handle_rr", "shape": "capsule", "pos": [0.05, -0.42, 0.9387], "color": "accent_yellow", "collider": false, "radius": 0.013, "length": 0.12, "axis": "x"},
    {"name": "arm_mount_plate", "shape": "box", "pos": [0.4, -0.16, 0.9299], "color": "chassis_aubergine", "collider": false, "size": [0.3, 0.3, 0.02]}
   ]
  },
  "xl": {
   "label": "Kazam XL car-sized (78-inch deck)",
   "mass_budget": {"total_kg": 1210, "com_m": [0.743, 0.0, 0.504], "approx_inertia_about_com_kgm2": {"ixx": 195.0, "iyy": 789.4, "izz": 723.5}},
   "frames": {"eye-left": {"parent": "base_link", "translation_m": [2.216, 0.585, 1.065], "pitch_down_deg": 25.0, "quat_wxyz_xforward": [0.9763, 0.0, 0.21644, 0.0]}, "eye-right": {"parent": "base_link", "translation_m": [2.216, -0.585, 1.065], "pitch_down_deg": 25.0, "quat_wxyz_xforward": [0.9763, 0.0, 0.21644, 0.0]}, "lidar": {"parent": "base_link", "translation_m": [1.63, -0.08, 1.43], "note": "scan plane at window band centre"}},
   "parts": [
    {"name": "rear_tyre_left", "shape": "cylinder", "pos": [0, 0.8, 0.52], "color": "tyre_black", "collider": true, "radius": 0.52, "length": 0.36, "axis": "y"},
    {"name": "rear_hub_left", "shape": "cylinder", "pos": [0, 0.96, 0.52], "color": "hub_yellow", "collider": false, "radius": 0.24, "length": 0.05, "axis": "y"},
    {"name": "caster_tyre_left", "shape": "cylinder", "pos": [2.24, 0.635, 0.22], "color": "tyre_black", "collider": true, "radius": 0.22, "length": 0.21, "axis": "y"},
    {"name": "caster_hub_left", "shape": "cylinder", "pos": [2.24, 0.635, 0.22], "color": "hub_yellow", "collider": false, "radius": 0.121, "length": 0.22, "axis": "y"},
    {"name": "caster_fork_left", "shape": "box", "pos": [2.295, 0.635, 0.4953], "color": "chassis_aubergine", "collider": false, "size": [0.28600000000000003, 0.16133333333333333, 0.1306666666666667]},
    {"name": "caster_arm_left", "shape": "box", "pos": [2.215, 0.635, 0.5307], "color": "chassis_aubergine", "collider": false, "size": [0.37, 0.1466666666666667, 0.11733333333333335]},
    {"name": "roller_front_left", "shape": "cylinder", "pos": [1.6, 1.055, 0.07], "color": "tyre_black", "collider": false, "radius": 0.05, "length": 0.05, "axis": "y"},
    {"name": "roller_rear_left", "shape": "cylinder", "pos": [0.68, 1.055, 0.07], "color": "tyre_black", "collider": false, "radius": 0.05, "length": 0.05, "axis": "y"},
    {"name": "rear_tyre_right", "shape": "cylinder", "pos": [0, -0.8, 0.52], "color": "tyre_black", "collider": true, "radius": 0.52, "length": 0.36, "axis": "y"},
    {"name": "rear_hub_right", "shape": "cylinder", "pos": [0, -0.96, 0.52], "color": "hub_yellow", "collider": false, "radius": 0.24, "length": 0.05, "axis": "y"},
    {"name": "caster_tyre_right", "shape": "cylinder", "pos": [2.24, -0.635, 0.22], "color": "tyre_black", "collider": true, "radius": 0.22, "length": 0.21, "axis": "y"},
    {"name": "caster_hub_right", "shape": "cylinder", "pos": [2.24, -0.635, 0.22], "color": "hub_yellow", "collider": false, "radius": 0.121, "length": 0.22, "axis": "y"},
    {"name": "caster_fork_right", "shape": "box", "pos": [2.295, -0.635, 0.4953], "color": "chassis_aubergine", "collider": false, "size": [0.28600000000000003, 0.16133333333333333, 0.1306666666666667]},
    {"name": "caster_arm_right", "shape": "box", "pos": [2.215, -0.635, 0.5307], "color": "chassis_aubergine", "collider": false, "size": [0.37, 0.1466666666666667, 0.11733333333333335]},
    {"name": "roller_front_right", "shape": "cylinder", "pos": [1.6, -1.055, 0.07], "color": "tyre_black", "collider": false, "radius": 0.05, "length": 0.05, "axis": "y"},
    {"name": "roller_rear_right", "shape": "cylinder", "pos": [0.68, -1.055, 0.07], "color": "tyre_black", "collider": false, "radius": 0.05, "length": 0.05, "axis": "y"},
    {"name": "deck", "shape": "box", "pos": [1.125, 0, 0.155], "color": "chassis_aubergine", "collider": true, "size": [1.05, 2.06, 0.16]},
    {"name": "deck_pinstripe", "shape": "box", "pos": [1.125, 0, 0.1], "color": "accent_yellow", "collider": false, "size": [1.062, 2.072, 0.022]},
    {"name": "spindle_0", "shape": "cylinder", "pos": [1.125, -0.6867, 0.265], "color": "lens_grey", "collider": false, "radius": 0.0901, "length": 0.06, "axis": "z"},
    {"name": "spindle_1", "shape": "cylinder", "pos": [1.205, 0.0, 0.265], "color": "lens_grey", "collider": false, "radius": 0.0901, "length": 0.06, "axis": "z"},
    {"name": "spindle_2", "shape": "cylinder", "pos": [1.125, 0.6867, 0.265], "color": "lens_grey", "collider": false, "radius": 0.0901, "length": 0.06, "axis": "z"},
    {"name": "chassis", "shape": "box", "pos": [0.88, 0, 0.555], "color": "chassis_aubergine", "collider": true, "size": [2.4, 1.1800000000000002, 0.45]},
    {"name": "chassis_pinstripe", "shape": "box", "pos": [0.93, 0, 0.73], "color": "accent_yellow", "collider": false, "size": [2.44, 1.442, 0.02]},
    {"name": "bumper", "shape": "capsule", "pos": [2.36, 0, 0.63], "color": "bumper_black", "collider": true, "radius": 0.12, "length": 1.19, "axis": "y"},
    {"name": "shell", "shape": "superellipsoid_upper_half", "pos": [0.99, 0, 0.72], "color": "shell_cream", "collider": true, "semi_axes": [1.41, 0.715, 0.6599999999999999], "e1_vertical": 0.35, "e2_horizontal": 0.5, "wheel_arch_clamp": {"if_x_below": 0.58, "if_z_below": 1.09, "clamp_abs_y_to": 0.59}, "collider_note": "use a box collider (x0..x1, +-shell_hw, z0..top) or convex hull; not the mesh"},
    {"name": "headlight_bezel_left", "shape": "cylinder", "pos": [2.3356, 0.44, 0.96], "color": "chassis_aubergine", "collider": false, "radius": 0.1725, "length": 0.05, "axis": "x"},
    {"name": "headlight_lens_left", "shape": "cylinder", "pos": [2.3506, 0.44, 0.96], "color": "lens_grey", "collider": false, "radius": 0.1275, "length": 0.04, "axis": "x"},
    {"name": "eye_cam_left", "shape": "cylinder", "pos": [2.2007, 0.585, 1.065], "color": "camera_glass", "collider": false, "radius": 0.027, "length": 0.03, "axis": "x"},
    {"name": "headlight_bezel_right", "shape": "cylinder", "pos": [2.3356, -0.44, 0.96], "color": "chassis_aubergine", "collider": false, "radius": 0.1725, "length": 0.05, "axis": "x"},
    {"name": "headlight_lens_right", "shape": "cylinder", "pos": [2.3506, -0.44, 0.96], "color": "lens_grey", "collider": false, "radius": 0.1275, "length": 0.04, "axis": "x"},
    {"name": "eye_cam_right", "shape": "cylinder", "pos": [2.2007, -0.585, 1.065], "color": "camera_glass", "collider": false, "radius": 0.027, "length": 0.03, "axis": "x"},
    {"name": "lidar_base_ring", "shape": "cylinder", "pos": [1.63, -0.08, 1.39], "color": "accent_yellow", "collider": false, "radius": 0.105, "length": 0.02, "axis": "z"},
    {"name": "lidar_window", "shape": "cylinder", "pos": [1.63, -0.08, 1.43], "color": "lidar_band", "collider": false, "radius": 0.1, "length": 0.06, "axis": "z"},
    {"name": "lidar_cap", "shape": "cylinder", "pos": [1.63, -0.08, 1.4875], "color": "shell_cream", "collider": false, "radius": 0.1, "length": 0.055, "axis": "z"},
    {"name": "estop_ring", "shape": "cylinder", "pos": [1.15, 0.29, 1.3875], "color": "accent_yellow", "collider": false, "radius": 0.05, "length": 0.015, "axis": "z"},
    {"name": "estop_button", "shape": "cylinder", "pos": [1.15, 0.29, 1.415], "color": "estop_red", "collider": false, "radius": 0.035, "length": 0.04, "axis": "z"},
    {"name": "beacon_post", "shape": "cylinder", "pos": [0.48, 0.26, 1.455], "color": "tyre_black", "collider": false, "radius": 0.03, "length": 0.15, "axis": "z"},
    {"name": "beacon_lens", "shape": "cylinder", "pos": [0.48, 0.26, 1.58], "color": "beacon_amber", "collider": false, "radius": 0.045, "length": 0.1, "axis": "z", "emissive": true},
    {"name": "handle_fl", "shape": "capsule", "pos": [1.84, 0.55, 1.3866], "color": "accent_yellow", "collider": false, "radius": 0.013, "length": 0.12, "axis": "x"},
    {"name": "handle_fr", "shape": "capsule", "pos": [1.84, -0.55, 1.3866], "color": "accent_yellow", "collider": false, "radius": 0.013, "length": 0.12, "axis": "x"},
    {"name": "handle_rl", "shape": "capsule", "pos": [0.08, 0.55, 1.3791], "color": "accent_yellow", "collider": false, "radius": 0.013, "length": 0.12, "axis": "x"},
    {"name": "handle_rr", "shape": "capsule", "pos": [0.08, -0.55, 1.3791], "color": "accent_yellow", "collider": false, "radius": 0.013, "length": 0.12, "axis": "x"},
    {"name": "arm_mount_plate", "shape": "box", "pos": [0.64, -0.4, 1.3855], "color": "chassis_aubergine", "collider": false, "size": [0.3, 0.3, 0.02]}
   ]
  }
 }
}
"""


if __name__ == "__main__":
    main()
