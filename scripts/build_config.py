#!/usr/bin/env python3
"""Write machine-configs/isaac.json from the scene in src/kazam/scene.py.

    python3 scripts/build_config.py            # write the config
    python3 scripts/build_config.py --no-arm   # the same without the roof arm

The robot's URDF and meshes are not in this repo: scripts/gen_mower.py generates
them and they are uploaded as the Viam File (archive package) named below.
"""

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from kazam import scene  # noqa: E402

HACKATHONS_ORG = "6d6c7293-bc67-43e4-9c8b-31c76aac27d3"
ROBOT_FILE = {"name": "kazam-mower-urdf", "version": "0.0.1", "urdf": "kazam_mower.urdf"}
ISAAC_VERSION = "0.0.7-rc6"
# The organisation's fragment that keeps a cloud simulation from idling out.
KEEP_SIM_RUNNING = "7cd2adb4-38a7-431b-a511-70176b5d9ede"

# UR20 joint angles in degrees: folded flat over the roof, and holding the trimmer head beside the body.
STOW_DEG = [-60.0, 0.0, 170.0, 60.0, 0.0, 0.0]
TOOL = "trim-tool"


def fixed_box(d: dict) -> dict:
    return {"name": d["name"], "type": "cube", "fixed": True, "size": 1, "scale": d["scale"],
            "position": d["position"], "color": d["color"], "world_state": False}


def moving_box(name: str, size: list, color: list, xy: list, mass: float) -> dict:
    return {"name": name, "type": "cube", "size": 1, "scale": size, "mass": mass, "color": color,
            "position": [xy[0], xy[1], size[2] / 2 + 0.01], "static_friction": 1.0, "dynamic_friction": 1.0}


def props() -> list:
    out = [fixed_box(scene.LAWN), fixed_box(scene.SIDEWALK)] + [fixed_box(s) for s in scene.SCENERY]
    for m in scene.MARKS:  # stripe markers start hidden under the ground
        out.append(fixed_box({**m, "position": [m["position"][0], m["position"][1], scene.MARK_HIDE_Z]}))
    for a in scene.ACTORS:
        out.append(moving_box(a["name"], a["size"], a["color"], a["park"], 25.0))
    for d, park in zip(scene.DEBRIS, scene.DEBRIS_PARK):
        out.append(moving_box(d["name"], d["size"], d["color"], park, d["mass"]))
    return out


def eye(name: str, y_mm: float) -> dict:
    """A camera in one of the robot's 'eyes': looks forward, pitched 25 degrees down. Z is out of the lens."""
    pitch = math.radians(25)
    return {
        "name": name, "api": "rdk:component:camera", "model": "viam-labs:isaac-sim:camera",
        "depends_on": ["mower-joints"],
        "frame": {"parent": "mower-joints", "translation": {"x": 2560, "y": y_mm, "z": 1000},
                  "orientation": {"type": "ov_degrees",
                                  "value": {"x": round(math.cos(pitch), 4), "y": 0, "z": round(-math.sin(pitch), 4), "th": -90}}},
        "attributes": {"world": scene.WORLD, "parent_prim": "/World/mower/base_link", "width": 640, "height": 360},
    }


def build(arm: bool = True) -> dict:
    components = [
        {"name": scene.WORLD, "api": "rdk:component:generic", "model": "viam-labs:isaac-sim:world",
         "attributes": {"headless": True, "livestream": False, "real_time": True, "camera_idle_sec": 2,
                        "world_state_store": "world-state", "dome_light": True, "props": props()}},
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
        eye(scene.EYES[0], 585), eye(scene.EYES[1], -585),
        {"name": "scene-cam", "api": "rdk:component:camera", "model": "viam-labs:isaac-sim:camera",
         "frame": {"parent": "world", "translation": {"x": -4000, "y": -17000, "z": 11000}},
         "attributes": {"world": scene.WORLD, "target": [7.0, -2.2, 0.3], "width": 1280, "height": 720}},
    ]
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
    test_attrs = {"world": scene.WORLD, "base": scene.BASE, "odometry": scene.ODOMETRY}
    if arm:
        test_attrs["arm"] = scene.ARM
        test_attrs["tool"] = TOOL
    return {
        "modules": [
            {"type": "registry", "name": "viam-labs_isaac-sim", "module_id": "viam-labs:isaac-sim",
             "version": ISAAC_VERSION, "first_run_timeout": "2h0m0s"},
            {"type": "registry", "name": "hackathons_kazam", "module_id": "hackathons:kazam", "version": "latest"},
        ],
        "packages": [{"name": ROBOT_FILE["name"], "package": "%s/%s" % (HACKATHONS_ORG, ROBOT_FILE["name"]),
                      "type": "archive", "version": ROBOT_FILE["version"]}],
        "components": components,
        "services": [
            {"name": "world-state", "api": "rdk:service:world_state_store", "model": "rdk:builtin:builtin"},
            {"name": "simjam-test", "api": "rdk:service:generic", "model": "hackathons:kazam:simjam-test",
             "attributes": test_attrs},
        ],
        "fragments": [{"id": KEEP_SIM_RUNNING}],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-arm", action="store_true", help="leave the roof arm out")
    parser.add_argument("--out", default=str(ROOT / "machine-configs" / "isaac.json"))
    args = parser.parse_args()
    config = build(arm=not args.no_arm)
    Path(args.out).write_text(json.dumps(config, indent=2) + "\n")
    print(f"wrote {args.out}: {len(config['components'])} components, "
          f"{len(config['components'][0]['attributes']['props'])} props")
    return 0


if __name__ == "__main__":
    sys.exit(main())
