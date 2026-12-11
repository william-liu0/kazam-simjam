"""The simjam-test service: a randomized pick-and-place test for a Lite6 in Isaac Sim.

Each `reset` puts the red block at a random reachable spot on the floor, turned
to a random angle. `run` finds the block, grasps it at that angle with the
builtin motion service, carries it over the bin wall and drops it. The run
passes only if the block ends up inside the bin, below the rim.

    {"command": "reset"}               -> {"reset": true, "seed": ..., "block_mm": [...], "yaw_deg": ...}
    {"command": "reset", "seed": 7}    -> the same placement every time for seed 7, to replay a failure
    {"command": "run"}                 -> {"passed": bool, "summary": "<one line>", "metrics": {...}}
    {"command": "status"}              -> the last run's result

`run` resets first if the scene hasn't been reset since the last run, so a
bare `run` always starts from a fresh, random placement.
"""

import asyncio
import math
import random
import time
from typing import ClassVar, Mapping, Optional, Sequence, Tuple

from typing_extensions import Self
from viam.components.generic import Generic as GenericComponent
from viam.components.gripper import Gripper
from viam.logging import getLogger
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import Pose, PoseInFrame, ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.services.generic import Generic
from viam.services.motion import Motion
from viam.utils import ValueTypes, struct_to_dict

LOGGER = getLogger(__name__)

# Defaults match machine-configs/isaac.json. Distances are in mm, angles in degrees.
DEFAULTS = {
    "world": "sim-world",
    "gripper": "pick-gripper",
    "motion": "builtin",
    "block": "pick_block",
    "block_size_mm": 31.3,
    "bin_center_mm": [320.0, -220.0],
    "bin_size_mm": [150.0, 150.0],
    "bin_rim_mm": 80.0,
    # Where reset may put the block: a box on the floor in front of the arm, away from the bin.
    "spawn_x_mm": [180.0, 320.0],
    "spawn_y_mm": [40.0, 200.0],
    "spawn_yaw_deg": [-40.0, 40.0],
    # How the gripper's theta relates to the block's yaw when the tool points down.
    "theta_sign": -1.0,
    "approach_mm": 100.0,
    "carry_z_mm": 200.0,
    "drop_z_mm": 100.0,  # block bottom ~84 mm, just over the 80 mm rim: lower drops land nearer the centre
    # The block must rise at least this far off the floor after the grab, or the grasp missed.
    "lift_check_mm": 60.0,
}


def down(x: float, y: float, z: float, theta: float = 0.0) -> PoseInFrame:
    """A tool-down pose in the world frame: the gripper's z axis points at the floor."""
    return PoseInFrame(reference_frame="world", pose=Pose(x=x, y=y, z=z, o_x=0, o_y=0, o_z=-1, theta=theta))


def yaw_from_wxyz(q: Sequence[float]) -> float:
    """The turn about world z, in degrees, of a flat-lying prop's orientation quaternion."""
    w, x, y, z = q
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def cube_yaw(yaw: float) -> float:
    """A cube looks the same every 90 degrees: fold its yaw into [-45, 45)."""
    return (yaw + 45.0) % 90.0 - 45.0


class SimJamTest(Generic, EasyResource):
    # The middle part is your module's name. scripts/rename.py sets it here, in meta.json and in the machine configs.
    MODEL: ClassVar[Model] = Model(ModelFamily("hackathons", "kazam"), "simjam-test")

    world: GenericComponent
    gripper: Gripper
    motion: Motion
    cfg: dict
    last_result: Optional[dict] = None
    last_reset: Optional[dict] = None
    needs_reset: bool = True
    lock: asyncio.Lock

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        resource = super().new(config, dependencies)
        resource.lock = asyncio.Lock()
        resource.reconfigure(config, dependencies)
        return resource

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> Tuple[Sequence[str], Sequence[str]]:
        """Return the resources this service needs; viam-server starts them first."""
        attrs = {**DEFAULTS, **struct_to_dict(config.attributes)}
        return [str(attrs["world"]), str(attrs["gripper"]), str(attrs["motion"])], []

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        self.cfg = {**DEFAULTS, **struct_to_dict(config.attributes)}
        self.world = dependencies[GenericComponent.get_resource_name(str(self.cfg["world"]))]
        self.gripper = dependencies[Gripper.get_resource_name(str(self.cfg["gripper"]))]
        self.motion = dependencies[Motion.get_resource_name(str(self.cfg["motion"]))]
        self.needs_reset = True

    # ---- the world ----

    async def block_pose(self) -> Tuple[Tuple[float, float, float], float]:
        """The block's centre in mm and its yaw in degrees, from the sim."""
        reply = await self.world.do_command({"command": "get_prop_pose", "prop": self.cfg["block"]})
        pose = reply["pose"]
        x, y, z = (float(v) * 1000 for v in pose["position"])
        return (x, y, z), yaw_from_wxyz([float(v) for v in pose["orientation_wxyz"]])

    def in_bin(self, pos: Tuple[float, float, float]) -> bool:
        """Inside the bin's footprint and below its rim (a block on the rim is not in the bin)."""
        (cx, cy), (sx, sy) = self.cfg["bin_center_mm"], self.cfg["bin_size_mm"]
        x, y, z = pos
        return abs(x - cx) < sx / 2 and abs(y - cy) < sy / 2 and z < float(self.cfg["bin_rim_mm"])

    async def move(self, x: float, y: float, z: float, theta: float = 0.0) -> None:
        await self.motion.move(component_name=str(self.cfg["gripper"]), destination=down(x, y, z, theta))

    # ---- the three commands ----

    async def reset(self, seed: Optional[int] = None) -> dict:
        """Send the arm home, then put the block at a random spot and angle."""
        if seed is None:
            seed = random.randrange(1_000_000)
        rng = random.Random(seed)
        x = rng.uniform(*self.cfg["spawn_x_mm"])
        y = rng.uniform(*self.cfg["spawn_y_mm"])
        yaw = rng.uniform(*self.cfg["spawn_yaw_deg"])

        await self.world.do_command({"command": "reset"})
        half = math.radians(yaw) / 2
        z = float(self.cfg["block_size_mm"]) / 2 + 1.0
        await self.world.do_command({
            "command": "set_prop_pose",
            "prop": self.cfg["block"],
            "position": [x / 1000, y / 1000, z / 1000],
            "orientation_wxyz": [math.cos(half), 0, 0, math.sin(half)],
        })
        await asyncio.sleep(1.0)  # let it settle on the floor
        await self.gripper.open()

        self.last_reset = {"seed": seed, "block_mm": [round(x, 1), round(y, 1)], "yaw_deg": round(yaw, 1)}
        self.needs_reset = False
        LOGGER.info("reset: %s", self.last_reset)
        return {"reset": True, **self.last_reset}

    async def run_task(self, theta_sign: Optional[float] = None) -> dict:
        """Pick the block at its angle, drop it in the bin, and check where it landed."""
        sign = float(self.cfg["theta_sign"] if theta_sign is None else theta_sign)
        metrics: dict = {**(self.last_reset or {}), "grasped": False}

        (bx, by, bz), yaw = await self.block_pose()
        theta = sign * cube_yaw(yaw)
        metrics["start_block_mm"] = [round(bx), round(by), round(bz)]
        metrics["grasp_theta_deg"] = round(theta, 1)
        grasp_z = max(bz, 5.0)

        approach = float(self.cfg["approach_mm"])
        carry = float(self.cfg["carry_z_mm"])
        await self.gripper.open()
        await self.move(bx, by, grasp_z + approach, theta)
        await self.move(bx, by, grasp_z, theta)
        await self.gripper.grab()
        await asyncio.sleep(0.5)
        await self.move(bx, by, carry, theta)

        (_, _, lifted_z), _ = await self.block_pose()
        metrics["lifted_z_mm"] = round(lifted_z)
        if lifted_z < float(self.cfg["lift_check_mm"]):
            await self.gripper.open()
            return {"passed": False, "summary": f"Missed the grasp: the block stayed on the floor (z {lifted_z:.0f} mm).",
                    "metrics": metrics}
        metrics["grasped"] = True

        cx, cy = self.cfg["bin_center_mm"]
        await self.move(cx, cy, carry)
        await self.move(cx, cy, float(self.cfg["drop_z_mm"]))
        await self.gripper.open()
        await asyncio.sleep(1.0)
        await self.move(cx, cy, carry)

        pos, _ = await self.block_pose()
        metrics["final_block_mm"] = [round(v) for v in pos]
        metrics["miss_from_bin_center_mm"] = round(math.hypot(pos[0] - cx, pos[1] - cy), 1)
        if self.in_bin(pos):
            return {"passed": True, "summary": f"Block picked at {yaw:.0f} deg and dropped in the bin "
                    f"({metrics['miss_from_bin_center_mm']:.0f} mm from centre).", "metrics": metrics}
        return {"passed": False, "summary": f"Block ended outside the bin at {metrics['final_block_mm']} mm.",
                "metrics": metrics}

    async def run(self, theta_sign: Optional[float] = None) -> dict:
        """Run the task once, time it, and keep the result for `status`."""
        async with self.lock:
            if self.needs_reset:
                await self.reset()
            start = time.monotonic()
            try:
                result = await self.run_task(theta_sign)
            except Exception as e:
                LOGGER.exception("run_task failed")
                result = {"passed": False, "summary": f"run_task raised {type(e).__name__}: {e}",
                          "metrics": dict(self.last_reset or {})}
            result.setdefault("metrics", {})["run_time_s"] = round(time.monotonic() - start, 2)
            self.last_result = result
            self.needs_reset = True
            LOGGER.info("run: %s", result)
            return result

    async def status(self) -> dict:
        """The result of the last run."""
        return self.last_result or {"passed": None, "summary": "no run yet", "metrics": {}}

    async def do_command(
        self,
        command: Mapping[str, ValueTypes],
        *,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> Mapping[str, ValueTypes]:
        cmd = command.get("command")
        if cmd == "reset":
            seed = command.get("seed")
            async with self.lock:
                return await self.reset(None if seed is None else int(seed))
        if cmd == "run":
            sign = command.get("theta_sign")
            return await self.run(None if sign is None else float(sign))
        if cmd == "status":
            return await self.status()
        raise ValueError(f"Unknown command {cmd!r}. Use reset, run or status.")
