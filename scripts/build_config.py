#!/usr/bin/env python3
"""Write machine-configs/isaac.json for the Kazam estate scene.

    python3 scripts/build_config.py                          # write the config (two-in-one tool on the wrist)
    python3 scripts/build_config.py --check                  # also validate names, asset files and lights
    python3 scripts/build_config.py --no-arm                 # the same without the roof arm
    python3 scripts/build_config.py --assets-version 0.0.3   # pin another kazam-estate-assets upload
    python3 scripts/build_config.py --org-id <org id>        # packages uploaded to another organisation
    python3 scripts/build_config.py --tool-usd other.usda    # another tool file from the asset package
    python3 scripts/build_config.py --disc                   # the old trimmer-head disc instead of the tool USD
    python3 scripts/build_config.py --lighting default       # keep Isaac's grid ground and default lights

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
import re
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
ROBOT_FILE = {"name": "kazam-mower-urdf", "version": "0.0.2", "urdf": "kazam_mower.urdf"}
ISAAC_VERSION = "0.0.7-rc6"
# The release of hackathons:kazam that this scene and these packages were verified with. It is pinned, not "latest":
# a newer release may expect another scene.
KAZAM_VERSION = "0.1.4"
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
# The chase camera rides on base_link, in base axes: behind and above the body and shifted to its right (-y), so
# the arm, the tool and the cut edge along the sidewalk are in view. It looks straight ahead (parallel to the
# mower's +x), pitched down toward the target; the target's y only documents that (see chase_cam).
CHASE_CAM = {"position": [-4.6, -1.7, 3.0], "target": [1.8, -1.7, 0.6]}

LIGHTING_CHOICES = ("estate", "default")
# --tool-usd with no FILE (and the default): estate.TOOL_FILE.
ESTATE_TOOL = "@estate"
# Asset references (@path@) that may stay unresolved in the package: Omniverse's own MDL library on the machine.
ALLOWED_UNRESOLVED = {"OmniPBR.mdl"}
_REF_RE = re.compile(r"@([^@\s\"']+)@")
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
    """The orientation depends only on the viewing direction, not on where the camera sits on the body, so an
    off-centre camera keeps body_cam's maths: it looks along base +x, pitched down by the angle from its eye to
    the target measured in the x-z plane. A target at another y would need a yaw that body_cam does not do, so
    the camera ignores it (and says so) and still looks straight ahead."""
    spec = _cam_spec("chase", CHASE_CAM)
    p, t = [float(v) for v in spec["position"]], [float(v) for v in spec["target"]]
    if t[0] <= p[0]:
        raise SystemExit(f"chase camera target {t} must be ahead (+x) of its position {p}")
    if abs(t[1] - p[1]) > 1e-6:
        print(f"note: chase camera target y {t[1]} differs from its position y {p[1]}; it looks straight ahead")
    pitch = math.degrees(math.atan2(p[2] - t[2], t[0] - p[0]))
    return body_cam("chase-cam", p, round(pitch, 2), 960, 540, spec.get("fov_deg"))


def cameras() -> list:
    return [eye(scene.EYES[0], 585), eye(scene.EYES[1], -585),
            fixed_cam("scene-cam", _cam_spec("overview", SCENE_CAM), 1280, 720),
            chase_cam(),
            fixed_cam("hero-cam", _cam_spec("hero", HERO_CAM), 960, 540)]


# ---------------------------------------------------------------------------------------------- config

def world_attributes(lighting: str) -> dict:
    attrs = {"headless": True, "livestream": False, "real_time": True, "camera_idle_sec": 2,
             "world_state_store": "world-state", "boot_timeout_sec": BOOT_TIMEOUT_SEC}
    if lighting == "estate":
        # estate.usda brings its own sun and sky dome (sky.usda) and an invisible ground collider slab with its top
        # at z = 0. Isaac's grid environment would show as a pale sheet beyond the terrain, so it is turned off; in
        # that mode Isaac adds fallback lights, which the empty `lights` list hides (ISAAC_USD_NOTES section 5).
        # dome_light stays off, so the scene is lit once. Changing this needs a module restart.
        attrs["isaac_default_environment"] = False
        attrs["dome_light"] = False
        attrs["lighting"] = {"lights": []}
    else:
        attrs["dome_light"] = True
    attrs["props"] = props()
    return attrs


def assets_package(version: str | None = None, org_id: str = HACKATHONS_ORG) -> dict:
    est = _need_estate()
    return {"name": est.ASSET_PACKAGE, "package": "%s/%s" % (org_id, est.ASSET_PACKAGE),
            "type": "archive", "version": version or est.ASSET_VERSION}


def tool_file(tool_usd: str | None = ESTATE_TOOL) -> str | None:
    """The tool USD file name: estate.TOOL_FILE for ESTATE_TOOL, None for none (the disc)."""
    if tool_usd == ESTATE_TOOL:
        return getattr(_need_estate(), "TOOL_FILE", None) or "tool_2in1.usda"
    return tool_usd or None


def build(arm: bool = True, assets_version: str | None = None, lighting: str = "estate",
          tool_usd: str | None = ESTATE_TOOL, disc: bool = False, org_id: str = HACKATHONS_ORG) -> dict:
    """The machine config. The two-in-one tool USD (estate.TOOL_FILE) is the default; tool_usd picks another
    file; disc=True draws the old trimmer-head disc instead (and no tool USD)."""
    tool_usd = None if disc else tool_file(tool_usd)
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
    if arm and disc:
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
            # (ISAAC_USD_NOTES section 6a); rdk substitutes the package path. --disc draws the old disc instead.
            test_attrs["tool_usd"] = _asset_path(tool_usd)
    packages = [{"name": ROBOT_FILE["name"], "package": "%s/%s" % (org_id, ROBOT_FILE["name"]),
                 "type": "archive", "version": ROBOT_FILE["version"]},
                assets_package(assets_version, org_id)]
    return {
        "modules": [
            {"type": "registry", "name": "viam-labs_isaac-sim", "module_id": "viam-labs:isaac-sim",
             "version": ISAAC_VERSION, "first_run_timeout": "2h0m0s"},
            {"type": "registry", "name": "hackathons_kazam", "module_id": "hackathons:kazam", "version": KAZAM_VERSION},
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


# ---------------------------------------------------------------------------------------------- asset checks

def usd_refs(path: Path) -> list:
    """Every asset path (@...@) in a .usda file: references, payloads, sublayers and textures."""
    return _REF_RE.findall(path.read_text(encoding="utf-8", errors="replace"))


def _flat_name(ref: str) -> str:
    return ref[2:] if ref.startswith("./") else ref


def referenced_files(config: dict) -> list:
    """The asset-package files the config names directly: every usd prop's file and simjam-test's tool_usd."""
    est = _need_estate()
    prefix = "${packages.archive.%s}/" % est.ASSET_PACKAGE
    world = next(c for c in config["components"] if c["model"] == "viam-labs:isaac-sim:world")
    paths = [p.get("usd_path", "") for p in world["attributes"]["props"] if p.get("type") == "usd"]
    for svc in config["services"]:
        if svc["name"] == "simjam-test" and svc.get("attributes", {}).get("tool_usd"):
            paths.append(svc["attributes"]["tool_usd"])
    return sorted({p[len(prefix):] for p in paths if p.startswith(prefix)})


def dangling_refs(assets_dir: Path, files) -> list:
    """(file, reference) for every @ref@ in the given .usda files that is not a file in assets_dir (flat).
    OmniPBR.mdl is allowed: Omniverse resolves it from its own library."""
    out = []
    for name in sorted(set(files)):
        path = assets_dir / name
        if not name.endswith(".usda") or not path.is_file():
            continue
        for ref in sorted(set(usd_refs(path))):
            flat = _flat_name(ref)
            if flat in ALLOWED_UNRESOLVED:
                continue
            if "/" in flat or not (assets_dir / flat).is_file():
                out.append((name, ref))
    return out


def reference_closure(assets_dir: Path, roots, depth: int | None = None) -> dict:
    """{file: (parent, level)} for every .usda reachable from roots through @./x.usda@ references (roots at level
    0), at most `depth` levels down. Files that do not exist are included, so callers can report them."""
    seen = {r: (None, 0) for r in roots}
    frontier = list(roots)
    level = 0
    while frontier and (depth is None or level < depth):
        level += 1
        nxt = []
        for name in frontier:
            path = assets_dir / name
            if not path.is_file():
                continue
            for ref in usd_refs(path):
                flat = _flat_name(ref)
                if flat.endswith(".usda") and "/" not in flat and flat not in seen:
                    seen[flat] = (name, level)
                    nxt.append(flat)
        frontier = nxt
    return seen


def _chain(closure: dict, name: str) -> str:
    parts = [name]
    while closure[parts[-1]][0] is not None:
        parts.append(closure[parts[-1]][0])
    return " -> ".join(reversed(parts))


def _has_lights(path: Path) -> tuple:
    text = path.read_text(encoding="utf-8", errors="replace")
    return bool(re.search(r'\bdef\s+DistantLight\b', text)), bool(re.search(r'\bdef\s+DomeLight\b', text))


def check_assets(config: dict, assets_dir: Path) -> list:
    """Problems with the asset files the config needs."""
    if not assets_dir.is_dir():
        return [f"{assets_dir} does not exist: generate the assets first "
                f"(uv run --with numpy python scripts/build_assets.py)"]
    problems = []
    needed = referenced_files(config)
    problems += [f"asset {f} is referenced by the config but is not in {assets_dir}"
                 for f in needed if not (assets_dir / f).is_file()]
    closure = reference_closure(assets_dir, needed)
    problems += [f"asset {f} is referenced ({_chain(closure, f)}) but is not in {assets_dir}"
                 for f in sorted(closure) if closure[f][1] > 0 and not (assets_dir / f).is_file()]
    for name, ref in dangling_refs(assets_dir, closure):
        if not _flat_name(ref).endswith(".usda"):     # missing .usda references were reported above
            problems.append(f"{name} references @{ref}@, which is not a file in {assets_dir}")
    print(f"asset files reachable from the config: {len(closure)} .usda "
          f"({len(needed)} named directly, the rest referenced by them)")

    world = next(c for c in config["components"] if c["model"] == "viam-labs:isaac-sim:world")
    attrs = world["attributes"]
    estate_file = _estate_file()
    if attrs.get("lighting", {}).get("lights") == []:
        # Isaac's lights are hidden, so the estate must bring a sun and a sky: estate.usda itself or a file it
        # references (estate.usda -> sky_rtx.usda -> sky.usda today, so references are followed 3 levels down).
        lit = reference_closure(assets_dir, [estate_file], depth=3)
        sun = [f for f in lit if (assets_dir / f).is_file() and _has_lights(assets_dir / f)[0]]
        sky = [f for f in lit if (assets_dir / f).is_file() and _has_lights(assets_dir / f)[1]]
        both = [f for f in sun if f in sky]
        if both:
            print(f"estate lights: sun and sky light in {', '.join(_chain(lit, f) for f in both)}")
        elif sun and sky:
            print(f"estate lights: sun in {_chain(lit, sun[0])}, sky light in {_chain(lit, sky[0])}")
        else:
            missing = " and ".join(k for k, v in (("a DistantLight (sun)", sun), ("a DomeLight (sky)", sky)) if not v)
            problems.append(f"lighting hides Isaac's lights, but neither {estate_file} nor the files it references "
                            f"define {missing}: regenerate the sky, or build with --lighting default")
    elif (assets_dir / "sky.usda").is_file():
        print("note: --lighting default keeps Isaac's lights on top of the estate's own sky lights")
    if attrs.get("isaac_default_environment") is False:
        path = assets_dir / estate_file
        text = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
        if not re.search(r'def\s+\w+\s+"ground_collider"[^{]*PhysicsCollisionAPI', text):
            problems.append(f"isaac_default_environment is false, but {estate_file} has no ground_collider with "
                            f"PhysicsCollisionAPI: the ball, stick and stone would fall forever "
                            f"(regenerate the estate, or build with --lighting default)")
        else:
            print(f"ground: Isaac's default environment is off; {estate_file} carries the ground collider")
    return problems


def check(config: dict, assets_dir: Path = ASSETS_DIR) -> list:
    """Problems with the config: duplicate names, missing asset files, lights. Prints counts as it goes."""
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
    used = [p.get("usd_path", "") for p in props_list]
    used += [s.get("attributes", {}).get("tool_usd", "") for s in config["services"]]
    for path in used:
        if path.startswith("${packages.archive."):
            pkg = path[len("${packages.archive."):].split("}", 1)[0]
            if pkg not in pkg_names:
                problems.append(f"{path} uses package {pkg!r}, which is not in packages")
    problems += check_assets(config, assets_dir)
    for pk in config["packages"]:
        print(f"package pinned: {pk['package']} version {pk['version']}")
    print("reminder: each package upload needs a NEW version (a version can be uploaded once); after uploading, "
          "rebuild with --assets-version <new version> and save the config on the machine")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-arm", action="store_true", help="leave the roof arm out")
    parser.add_argument("--assets-version", default=None,
                        help="version of the kazam-estate-assets package (default: estate.ASSET_VERSION)")
    parser.add_argument("--org-id", default=HACKATHONS_ORG,
                        help="organisation that owns the kazam-mower-urdf and kazam-estate-assets packages "
                             "(default: the Sim Jam hackathons organisation)")
    parser.add_argument("--lighting", choices=LIGHTING_CHOICES, default="estate",
                        help="estate (default): only the estate's own sun, sky and ground collider (Isaac's grid "
                             "environment off); default: Isaac's grid ground and lights too")
    tool = parser.add_mutually_exclusive_group()
    tool.add_argument("--tool-usd", nargs="?", const=ESTATE_TOOL, default=ESTATE_TOOL, metavar="FILE",
                      help="the two-in-one tool file the mission adds under the wrist (default estate.TOOL_FILE)")
    tool.add_argument("--disc", action="store_true",
                      help="draw the old trimmer-head disc (a second suction gripper) instead of the tool USD")
    parser.add_argument("--check", action="store_true",
                        help="validate names, asset files, references and estate lights; print prop counts")
    parser.add_argument("--assets-dir", type=Path, default=ASSETS_DIR,
                        help="where the generated assets are, for --check (default build/estate-assets)")
    parser.add_argument("--out", default=str(ROOT / "machine-configs" / "isaac.json"))
    args = parser.parse_args()
    config = build(arm=not args.no_arm, assets_version=args.assets_version, lighting=args.lighting,
                   tool_usd=args.tool_usd, disc=args.disc, org_id=args.org_id)
    text = dumps(config)
    Path(args.out).write_text(text)
    world = config["components"][0]["attributes"]
    print(f"wrote {args.out}: {len(config['components'])} components, {len(world['props'])} props, "
          f"{len(text) / 1024:.1f} KiB")
    if args.check:
        problems = check(config, args.assets_dir.resolve())
        for p in problems:
            print(f"PROBLEM: {p}")
        if problems:
            print(f"check: FAILED ({len(problems)} problem(s))")
            return 1
        print("check: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
