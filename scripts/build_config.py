#!/usr/bin/env python3
"""Write machine-configs/isaac.json for the Kazam estate scene.

    python3 scripts/build_config.py                          # write the config
    python3 scripts/build_config.py --no-arm                 # the same without the roof arm
    python3 scripts/build_config.py --assets-version 0.0.2   # pin another kazam-estate-assets upload
    python3 scripts/build_config.py --check                  # also validate names and asset files

Nothing heavy is in this repo. scripts/gen_mower.py generates the robot's URDF and meshes (the Viam
File "kazam-mower-urdf"); scripts/build_assets.py generates the estate's USD files (the Viam File
"kazam-estate-assets"). Every prop of the world is a "usd" prop that references a file of that package:

  estate      the static scenery in one prop (mansion, terrain, turf, paths, fountain, fence, trees, sky, lights)
  g_* / ge_*  the tall grass tiles over the work lawn; the test sinks a tile when it is cut and raises it again
  kid_*/dog_1 kinematic actors the test teleports
  ball_1, stick_1, stone_1  dynamic loose objects the arm picks up (mass is authored in the USD files)

Scene numbers come from src/kazam/estate.py (the estate) and src/kazam/scene.py (the mower and its plan).
"""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from kazam import scene  # noqa: E402

try:
    from kazam import estate  # noqa: E402
except ImportError as _err:  # pragma: no cover - only while the estate module is being written
    estate = None
    _ESTATE_ERROR = _err
else:
    _ESTATE_ERROR = None

HACKATHONS_ORG = "6d6c7293-bc67-43e4-9c8b-31c76aac27d3"
ROBOT_FILE = {"name": "kazam-mower-urdf", "version": "0.0.1", "urdf": "kazam_mower.urdf"}
ISAAC_VERSION = "0.0.7-rc6"
# The organisation's fragment that keeps a cloud simulation from idling out.
KEEP_SIM_RUNNING = "7cd2adb4-38a7-431b-a511-70176b5d9ede"
ASSETS_DIR = ROOT / "build" / "estate-assets"

# UR20 joint angles in degrees: folded flat over the roof, and holding the trimmer head beside the body.
STOW_DEG = [-60.0, 0.0, 170.0, 60.0, 0.0, 0.0]
TOOL = "trim-tool"
# The second half of the two-in-one tool: a string-trimmer head on the same wrist as the picker nozzle.
# It is a suction gripper the test never closes, used only to draw a disc beside the nozzle (the module authors
# a dark cylinder with collision under the wrist link). "weld" keeps it from resetting the world when it is
# created (the native backend does), and it is left out of simjam-test. The disc spans 0.17..0.21 m along the
# tool axis, so its face stays 4 cm behind the nozzle tip: clear of the ball top when picking and 0.16 m above
# the ground in the trim pose (tip 0.12 m up).
TRIMMER = "trimmer-head"
TRIMMER_RADIUS_M = 0.11
TRIMMER_HEIGHT_M = 0.04
# Offset along the wrist link's +x: with the armposes FK (DH flange = UR wrist_3_link axes) that side keeps the
# disc >= 4 cm off the body on every armposes path and in stow; +y or -x would graze the roof on the stow path,
# and -y would put it into the body side in the trim pose.
TRIMMER_LOCAL = [0.13, 0.0, 0.17]     # metres in the wrist link: 0.13 m to the side, 0.17 m along the tool axis
# Default files when estate.ACTORS_USD names none (scripts/assets/gen_kids.py and gen_dog.py).
ACTOR_FILES = {"kid_1": "kid_a.usda", "kid_2": "kid_b.usda", "dog_1": "dog.usda"}

# Cameras that are not in estate.CAMERAS. Fixed cameras: frame translation (m) plus an aim point.
SCENE_CAM = {"position": [-4.0, -17.0, 11.0], "target": [7.0, -2.2, 0.3]}
# The hero camera stands on the sidewalk by the start corner, eye-high, looking diagonally across the lawn: the
# edge strip runs off to its right, the mansion fills the back left, the woods close the right side.
HERO_CAM = {"position": [-1.8, -8.3, 1.25], "target": [8.5, 2.0, 1.4], "fov_deg": 75.0}
# The chase camera rides on base_link: behind and above the body, aimed at a point just past the deck.
CHASE_CAM = {"position": [-5.5, 0.0, 3.2], "target": [1.8, 0.0, 0.4]}

LIGHTING_CHOICES = ("estate", "default")
# The default (300 s) covers today's 15 cubes in 35 s; the estate adds the scenery, ~280 references and their
# shader compiles. A slow boot only delays the world, so err long.
BOOT_TIMEOUT_SEC = 900


# ---------------------------------------------------------------------------------------------- estate

def _need_estate():
    if estate is None:
        raise SystemExit(f"src/kazam/estate.py is not importable ({_ESTATE_ERROR}); the estate config needs it")
    return estate


def _r(v: float, nd: int = 4) -> float:
    out = round(float(v), nd)
    return 0.0 if out == 0 else out


def _vec(v) -> list:
    return [_r(c) for c in v]


def _mm(metres: float):
    """Millimetres for a frame translation: an int when whole, as hand-written configs have them."""
    v = round(float(metres) * 1000, 1)
    return int(v) if v == int(v) else v


def _mm3(xyz) -> dict:
    return {"x": _mm(xyz[0]), "y": _mm(xyz[1]), "z": _mm(xyz[2])}


def yaw_quat(yaw_rad: float) -> list:
    """orientation_wxyz for a turn of yaw_rad about world z."""
    return [_r(math.cos(yaw_rad / 2), 6), 0.0, 0.0, _r(math.sin(yaw_rad / 2), 6)]


def _asset_path(file: str) -> str:
    est = _need_estate()
    fn = getattr(est, "asset_path", None)
    if callable(fn):
        return str(fn(file))
    return "${packages.archive.%s}/%s" % (est.ASSET_PACKAGE, file)


def _file_of(entry: dict, default: str) -> str:
    for key in ("file", "usd", "usd_file", "usda"):
        if entry.get(key):
            return str(entry[key])
    return default


def _tile_quat(t: dict) -> list | None:
    if t.get("orientation_wxyz") is not None:
        return [_r(c, 6) for c in t["orientation_wxyz"]]
    if t.get("yaw_deg") is not None:
        yaw = math.radians(float(t["yaw_deg"]))
    else:
        yaw = float(t.get("yaw", 0.0))   # radians, as kazam.grass reads it
    return None if abs(yaw) < 1e-9 else yaw_quat(yaw)


def _usd_prop(name: str, file: str, position, *, world_state: bool, quat=None, collider=None,
              fixed: bool = False) -> dict:
    """fixed only keeps the suction search from walking the prop (scenery, tiles, kinematic actors); it does
    not make anything static and suppresses no authored physics. mass is never set: the USD files carry it."""
    prop = {"name": name, "type": "usd", "usd_path": _asset_path(file), "position": _vec(position)}
    if quat is not None:
        prop["orientation_wxyz"] = quat
    if fixed:
        prop["fixed"] = True
    prop["world_state"] = world_state
    if collider is not None:
        prop["collider"] = collider
    return prop


def _estate_file() -> str:
    est = _need_estate()
    for key in ("ESTATE_FILE", "ESTATE_USD", "SCENERY_FILE"):
        if getattr(est, key, None):
            return str(getattr(est, key))
    return "estate.usda"


def _actor_collider(name: str, size, spec: dict) -> dict:
    """A box the size of scene.ACTORS[name], standing on the prop's origin (feet / paws at the origin)."""
    if spec.get("collider") is not None:
        return dict(spec["collider"])
    sx, sy, sz = (float(v) for v in size)
    return {"type": "box", "size": _vec([sx, sy, sz]), "center": [0.0, 0.0, _r(sz / 2)]}


def _object_collider(spec: dict) -> dict | None:
    if spec.get("collider") is not None:
        return dict(spec["collider"])
    size = spec.get("size")
    if size:
        return {"type": "box", "size": _vec(size)}
    return None


def props() -> list:
    est = _need_estate()
    out = [_usd_prop("estate", _estate_file(), [0.0, 0.0, 0.0], world_state=False, fixed=True)]
    for t in est.grass_tiles():
        z = float(t.get("z", 0.0))
        out.append(_usd_prop(str(t["name"]), _file_of(t, "grass_tile.usda"), [t["x"], t["y"], z],
                             world_state=False, quat=_tile_quat(t), fixed=True))
    actors_usd = getattr(est, "ACTORS_USD", {})
    for a in scene.ACTORS:
        spec = dict(actors_usd.get(a["name"], {}))
        default_file = ACTOR_FILES.get(a["name"], f"{a['name']}.usda")
        rest_z = float(spec.get("rest_z", 0.0))
        park = spec.get("park", a["park"])
        out.append(_usd_prop(a["name"], _file_of(spec, default_file), [park[0], park[1], rest_z],
                             world_state=True, quat=_tile_quat(spec) if ("yaw" in spec or "yaw_deg" in spec) else None,
                             collider=_actor_collider(a["name"], spec.get("size", a["size"]), spec), fixed=True))
    for name, spec in est.OBJECT.items():
        park = spec["park"]
        rest_z = float(spec.get("rest_z", 0.0))
        out.append(_usd_prop(name, _file_of(spec, f"{name.split('_')[0]}.usda"),
                             [park[0], park[1], rest_z + 0.01], world_state=True,
                             collider=_object_collider(spec)))
    return out


# ---------------------------------------------------------------------------------------------- cameras

def _cam_spec(key: str, fallback: dict) -> dict:
    cams = getattr(estate, "CAMERAS", None) or {}
    spec = cams.get(key)
    if not isinstance(spec, dict):
        return dict(fallback)
    out = dict(fallback)
    for k in ("position", "target", "fov_deg"):
        if spec.get(k) is not None:
            out[k] = spec[k]
    if spec.get("pos") is not None:
        out["position"] = spec["pos"]
    if spec.get("look_at") is not None:
        out["target"] = spec["look_at"]
    return out


def fixed_cam(name: str, spec: dict, width: int, height: int) -> dict:
    """A world-fixed camera: the frame places it, `target` aims it (an identity frame orientation is unset)."""
    x, y, z = (float(v) for v in spec["position"])
    attrs = {"world": scene.WORLD, "target": _vec(spec["target"]), "width": width, "height": height}
    if spec.get("fov_deg"):
        attrs["fov_deg"] = float(spec["fov_deg"])
    return {"name": name, "api": "rdk:component:camera", "model": "viam-labs:isaac-sim:camera",
            "frame": {"parent": "world", "translation": _mm3([x, y, z])},
            "attributes": attrs}


def body_cam(name: str, position_m, pitch_down_deg: float, width: int, height: int, fov_deg: float | None = None) -> dict:
    """A camera on the mower's base_link looking forward (+x of the body), pitched down. Viam camera axes:
    Z out of the lens, so the orientation vector is the viewing direction; th -90 keeps it level (no roll)."""
    pitch = math.radians(pitch_down_deg)
    x, y, z = (float(v) for v in position_m)
    attrs = {"world": scene.WORLD, "parent_prim": "/World/mower/base_link", "width": width, "height": height}
    if fov_deg:
        attrs["fov_deg"] = float(fov_deg)
    return {
        "name": name, "api": "rdk:component:camera", "model": "viam-labs:isaac-sim:camera",
        "depends_on": ["mower-joints"],
        "frame": {"parent": "mower-joints", "translation": _mm3([x, y, z]),
                  "orientation": {"type": "ov_degrees",
                                  "value": {"x": round(math.cos(pitch), 4), "y": 0, "z": round(-math.sin(pitch), 4),
                                            "th": -90}}},
        "attributes": attrs,
    }


def eye(name: str, y_mm: float) -> dict:
    """A camera in one of the robot's 'eyes': looks forward, pitched 25 degrees down."""
    return body_cam(name, [2.56, y_mm / 1000, 1.0], 25.0, 640, 360)


def chase_cam() -> dict:
    spec = _cam_spec("chase", CHASE_CAM)
    p, t = [float(v) for v in spec["position"]], [float(v) for v in spec["target"]]
    pitch = math.degrees(math.atan2(p[2] - t[2], t[0] - p[0]))
    return body_cam("chase-cam", p, round(pitch, 2), 960, 540, spec.get("fov_deg"))


def cameras() -> list:
    return [eye(scene.EYES[0], 585), eye(scene.EYES[1], -585),
            fixed_cam("scene-cam", _cam_spec("overview", SCENE_CAM), 1280, 720),
            chase_cam(),
            fixed_cam("hero-cam", _cam_spec("hero", HERO_CAM), 1280, 720)]


# ---------------------------------------------------------------------------------------------- config

def world_attributes(lighting: str) -> dict:
    attrs = {"headless": True, "livestream": False, "real_time": True, "camera_idle_sec": 2,
             "world_state_store": "world-state", "boot_timeout_sec": BOOT_TIMEOUT_SEC}
    if lighting == "estate":
        # estate.usda brings its own sun and sky dome (sky.usda). An empty `lights` list hides Isaac's default
        # environment lights (the ground plane's rig) and dome_light stays off, so the scene is lit once.
        attrs["dome_light"] = False
        attrs["lighting"] = {"lights": []}
    else:
        attrs["dome_light"] = True
    attrs["props"] = props()
    return attrs


def assets_package(version: str | None = None) -> dict:
    est = _need_estate()
    return {"name": est.ASSET_PACKAGE, "package": "%s/%s" % (HACKATHONS_ORG, est.ASSET_PACKAGE),
            "type": "archive", "version": version or est.ASSET_VERSION}


def build(arm: bool = True, assets_version: str | None = None, lighting: str = "estate",
          tool_usd: str | None = None) -> dict:
    components = [
        {"name": scene.WORLD, "api": "rdk:component:generic", "model": "viam-labs:isaac-sim:world",
         "attributes": world_attributes(lighting)},
        {"name": "mower-joints", "api": "rdk:component:arm", "model": "viam-labs:isaac-sim:arm",
         "frame": {"parent": "world", "translation": {"x": 0, "y": 0, "z": 0}},
         "attributes": {"world": scene.WORLD,
                        "usd_path": "${packages.archive.%s}/%s" % (ROBOT_FILE["name"], ROBOT_FILE["urdf"]),
                        "prim_path": "/World/mower", "urdf_fix_base": True,
                        "joint_names": ["base_x_joint", "base_y_joint", "base_yaw_joint"],
                        "end_effector_prim": "/World/mower/base_link", "visual_models": True}},
        {"name": scene.BASE, "api": "rdk:component:base", "model": "viam-labs:isaac-sim:base",
         "depends_on": ["mower-joints"],
         "attributes": {"world": scene.WORLD, "prim_path": "/World/mower",
                        "planar_joints": ["base_x_joint", "base_y_joint", "base_yaw_joint"],
                        "max_linear_mps": 1.5, "max_angular_rps": 1.0}},
        {"name": scene.ODOMETRY, "api": "rdk:component:movement_sensor", "model": "viam-labs:isaac-sim:movement_sensor",
         "depends_on": ["mower-joints"],
         "attributes": {"world": scene.WORLD, "prim_path": "/World/mower/base_link", "velocity_frame": "base"}},
    ] + cameras()
    if arm:
        mx, my, mz = scene.ARM_MOUNT
        components.append(
            {"name": scene.ARM, "api": "rdk:component:arm", "model": "viam-labs:isaac-sim:arm",
             "depends_on": ["mower-joints"],
             "frame": {"parent": "mower-joints", "translation": {"x": mx * 1000, "y": my * 1000, "z": mz * 1000}},
             "attributes": {"world": scene.WORLD, "asset": "ur20", "mount_prim": "/World/mower/arm_mount",
                            "mount_position": [0, 0, 0], "max_joint_deg_s": 60, "max_joint_deg_s2": 120,
                            "initial_joint_positions_deg": STOW_DEG}})
        # A vacuum nozzle on the flange: 0.25 m long, so its tip is the trimmer / pickup point.
        # The "weld" backend attaches the nearest loose prop under the tip, up to reach_m below it.
        components.append(
            {"name": TOOL, "api": "rdk:component:gripper", "model": "viam-labs:isaac-sim:gripper",
             "depends_on": [scene.ARM],
             "frame": {"parent": scene.ARM, "translation": {"x": 0, "y": 0, "z": 250}},
             "attributes": {"world": scene.WORLD, "arm": scene.ARM, "asset": "suction",
                            "suction_backend": "weld", "local_position": [0, 0, 0],
                            "cup_height_m": 0.25, "cup_radius_m": 0.03, "reach_m": 0.13, "max_payload_kg": 5.0}})
    if arm and not tool_usd:
        # The trimmer head: a 0.22 m disc on the same wrist link as the nozzle (the module's default parent_prim,
        # /World/mower/trim_arm/wrist_3_link). Its frame is the disc's face (local_position + cup_height along z),
        # for the 3D view only: the test moves the arm by joints and never plans with it.
        tx, ty, tz = TRIMMER_LOCAL
        components.append(
            {"name": TRIMMER, "api": "rdk:component:gripper", "model": "viam-labs:isaac-sim:gripper",
             "depends_on": [scene.ARM, TOOL],
             "frame": {"parent": scene.ARM, "translation": _mm3([tx, ty, tz + TRIMMER_HEIGHT_M])},
             "attributes": {"world": scene.WORLD, "arm": scene.ARM, "asset": "suction",
                            "suction_backend": "weld", "local_position": list(TRIMMER_LOCAL),
                            "cup_height_m": TRIMMER_HEIGHT_M, "cup_radius_m": TRIMMER_RADIUS_M,
                            "local_orientation_rpy_deg": [0, 0, 0], "reach_m": 0.0}})
    clamps = []
    if arm:
        # Vacuum pads set into the roof, one per tray slot: each holds the piece the arm lays on it, so nothing
        # creeps off the roof while the mower drives and spins. The pad's top is 5 mm under the roof surface and
        # it faces up; "weld" attaches whatever lies on the slot when the test closes it.
        for cname, (sx, sy) in zip(getattr(estate, "TRAY_CLAMPS", []), getattr(estate, "TRAY_SLOTS", [])):
            clamps.append(cname)
            components.append(
                {"name": cname, "api": "rdk:component:gripper", "model": "viam-labs:isaac-sim:gripper",
                 "depends_on": ["mower-joints"],
                 "attributes": {"world": scene.WORLD, "arm": "mower-joints", "asset": "suction",
                                "suction_backend": "weld", "parent_prim": "/World/mower/base_link",
                                "local_position": [sx, sy, round(scene.TRAY[2] - 0.025, 4)],
                                "cup_height_m": 0.02, "cup_radius_m": 0.03, "reach_m": 0.12,
                                "max_payload_kg": 5.0}})
    test_attrs = {"world": scene.WORLD, "base": scene.BASE, "odometry": scene.ODOMETRY}
    if arm:
        test_attrs["arm"] = scene.ARM
        test_attrs["tool"] = TOOL
        if clamps:
            test_attrs["tray_clamps"] = clamps
        if tool_usd:
            # The mission add_usd's this physics-free two-in-one tool under the wrist link after each reset
            # (ISAAC_USD_NOTES section 6a); rdk substitutes the package path. It replaces the trimmer-head disc.
            test_attrs["tool_usd"] = _asset_path(tool_usd)
    packages = [{"name": ROBOT_FILE["name"], "package": "%s/%s" % (HACKATHONS_ORG, ROBOT_FILE["name"]),
                 "type": "archive", "version": ROBOT_FILE["version"]},
                assets_package(assets_version)]
    return {
        "modules": [
            {"type": "registry", "name": "viam-labs_isaac-sim", "module_id": "viam-labs:isaac-sim",
             "version": ISAAC_VERSION, "first_run_timeout": "2h0m0s"},
            {"type": "registry", "name": "hackathons_kazam", "module_id": "hackathons:kazam", "version": "latest"},
        ],
        "packages": packages,
        "components": components,
        "services": [
            {"name": "world-state", "api": "rdk:service:world_state_store", "model": "rdk:builtin:builtin"},
            {"name": "simjam-test", "api": "rdk:service:generic", "model": "hackathons:kazam:simjam-test",
             "attributes": test_attrs},
        ],
        "fragments": [{"id": KEEP_SIM_RUNNING}],
    }


# ---------------------------------------------------------------------------------------------- output

def dumps(config: dict) -> str:
    """Indented JSON, except that each world prop sits on one line (there are a few hundred of them)."""
    world = next(c for c in config["components"] if c["model"] == "viam-labs:isaac-sim:world")
    props_list = world["attributes"]["props"]
    world["attributes"]["props"] = "@@PROPS@@"
    try:
        text = json.dumps(config, indent=2)
    finally:
        world["attributes"]["props"] = props_list
    line = next(ln for ln in text.splitlines() if '"@@PROPS@@"' in ln)
    pad = " " * (len(line) - len(line.lstrip()) + 2)
    body = ",\n".join(pad + json.dumps(p, separators=(", ", ": ")) for p in props_list)
    closing = " " * (len(line) - len(line.lstrip()))
    return text.replace('"@@PROPS@@"', "[\n" + body + "\n" + closing + "]") + "\n"


def prop_kind(name: str) -> str:
    if name == "estate":
        return "scenery"
    if name.startswith("ge_"):
        return "grass (edge strip)"
    if name.startswith("g_") or name.startswith("grass"):
        return "grass"
    if name.startswith(("kid_", "dog_")):
        return "actor (kinematic)"
    return "loose object (dynamic)"


def check(config: dict) -> list:
    """Problems with the config: duplicate names, missing asset files. Prints counts as it goes."""
    problems = []
    names = Counter(c["name"] for c in config["components"])
    names.update(s["name"] for s in config["services"])
    problems += [f"duplicate resource name {n!r}" for n, k in names.items() if k > 1]
    world = next(c for c in config["components"] if c["model"] == "viam-labs:isaac-sim:world")
    props_list = world["attributes"]["props"]
    pnames = Counter(p["name"] for p in props_list)
    problems += [f"duplicate prop name {n!r}" for n, k in pnames.items() if k > 1]
    clash = set(pnames) & set(names)
    if clash:
        print(f"note: props share names with resources (allowed, but confusing): {sorted(clash)}")
    kinds = Counter(prop_kind(p["name"]) for p in props_list)
    print(f"props: {len(props_list)} ({', '.join(f'{k} {v}' for k, v in sorted(kinds.items()))})")
    files = Counter(p["usd_path"].rsplit("/", 1)[-1] for p in props_list if p.get("type") == "usd")
    print(f"asset files referenced: {len(files)}: {', '.join(f'{f} x{n}' if n > 1 else f for f, n in sorted(files.items()))}")
    for p in props_list:
        if p.get("type") != "usd":
            problems.append(f"prop {p['name']} is a {p.get('type')!r} prop; the estate scene uses usd props only")
        if "mass" in p:
            problems.append(f"prop {p['name']} sets mass; mass is authored in the USD files")
        if p.get("fixed") and prop_kind(p["name"]).startswith("loose"):
            problems.append(f"prop {p['name']} is fixed, so the picker could never grab it")
        if not p["name"][:1].isalpha():
            problems.append(f"prop name {p['name']!r} must start with a letter (USD prim name)")
    pkg_names = {pk["name"] for pk in config["packages"]}
    for p in props_list:
        path = p.get("usd_path", "")
        if path.startswith("${packages.archive."):
            pkg = path[len("${packages.archive."):].split("}", 1)[0]
            if pkg not in pkg_names:
                problems.append(f"prop {p['name']} uses package {pkg!r}, which is not in packages")
    if ASSETS_DIR.is_dir():
        missing = sorted(f for f in files if not (ASSETS_DIR / f).is_file())
        problems += [f"asset {f} is not in {ASSETS_DIR}" for f in missing]
        sky = ASSETS_DIR / "sky.usda"
        lit = world["attributes"].get("lighting", {}).get("lights") == []
        if lit:
            light_files = [f for f in ASSETS_DIR.glob("*.usda")
                           if any(k in f.read_text(errors="ignore") for k in ("DistantLight", "DomeLight"))]
            if not light_files:
                problems.append("lighting hides Isaac's default lights, but no estate .usda defines a "
                                "DistantLight or DomeLight: rebuild with --lighting default")
            else:
                print(f"estate lights found in: {', '.join(sorted(f.name for f in light_files))}")
        elif sky.is_file():
            print("note: --lighting default keeps Isaac's lights on top of the estate's own sky lights")
    else:
        print(f"note: {ASSETS_DIR} does not exist, so asset files were not checked")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-arm", action="store_true", help="leave the roof arm out")
    parser.add_argument("--assets-version", default=None,
                        help="version of the kazam-estate-assets package (default: estate.ASSET_VERSION)")
    parser.add_argument("--lighting", choices=LIGHTING_CHOICES, default="estate",
                        help="estate: only the estate's own sun and sky (default); default: Isaac's lights too")
    parser.add_argument("--tool-usd", nargs="?", const="@estate", default=None, metavar="FILE",
                        help="give simjam-test a tool_usd attribute (FILE, default estate.TOOL_FILE) for the mission "
                             "to add_usd under the wrist, and leave the trimmer-head disc out (default: the disc)")
    parser.add_argument("--check", action="store_true", help="validate names and asset files, print prop counts")
    parser.add_argument("--out", default=str(ROOT / "machine-configs" / "isaac.json"))
    args = parser.parse_args()
    if args.tool_usd == "@estate":
        args.tool_usd = getattr(_need_estate(), "TOOL_FILE", None) or "tool_2in1.usda"
    config = build(arm=not args.no_arm, assets_version=args.assets_version, lighting=args.lighting,
                   tool_usd=args.tool_usd)
    text = dumps(config)
    Path(args.out).write_text(text)
    world = config["components"][0]["attributes"]
    print(f"wrote {args.out}: {len(config['components'])} components, {len(world['props'])} props, "
          f"{len(text) / 1024:.1f} KiB")
    if args.check:
        problems = check(config)
        for p in problems:
            print(f"PROBLEM: {p}")
        if problems:
            return 1
        print("check: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
