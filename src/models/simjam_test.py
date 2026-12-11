"""The simjam-test service: an autonomous lawn mower test in Isaac Sim.

`run` mows four stripes, stops (blades off) for children and a dog crossing the
lawn, picks debris up with the roof arm (or raises the deck over it), then trims
the lawn edge. It passes only if coverage, safety, debris, edge trim, geofence
and time all hold.

    {"command": "reset"}                         -> {"reset": true, "seed": ..., "debris": [...]}
    {"command": "reset", "seed": 7}              -> the same scene every time for seed 7
    {"command": "run"}                           -> {"passed": bool, "summary": "<one line>", "metrics": {...}}
    {"command": "run", "seed": 3, "perception": false}   -> failure injection (see list_scenarios)
    {"command": "run", "wait": false}            -> starts the run and returns at once; poll status for the result
    {"command": "status"}                        -> the last result, or {"running": true, ...} during a run
    {"command": "stop"}                          -> ends a run in progress (it is graded as failed)
    {"command": "list_scenarios"}                -> run options and what each proves
    {"command": "vla_status"} / {"command": "vla_observe", "images": false}
"""

import asyncio
import math
import time
from typing import ClassVar, Mapping, Optional, Sequence, Tuple

from typing_extensions import Self
from viam.components.arm import Arm
from viam.components.base import Base
from viam.components.camera import Camera
from viam.components.generic import Generic as GenericComponent
from viam.components.gripper import Gripper
from viam.components.movement_sensor import MovementSensor
from viam.logging import getLogger
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName, Vector3
from viam.proto.component.arm import JointPositions
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.services.generic import Generic
from viam.services.motion import Motion
from viam.utils import ValueTypes, struct_to_dict

from kazam import scene
from kazam.mission import DEFAULTS as MISSION_DEFAULTS
from kazam.mission import SCENARIOS, Mission, reset_scene
from kazam.vla import DEFAULT_VLA, VlaRunner

LOGGER = getLogger(__name__)

DEFAULTS = {
    "world": scene.WORLD,
    "base": scene.BASE,
    "odometry": scene.ODOMETRY,
    "arm": scene.ARM,
    "tool": scene.TOOL,
    "motion": "builtin",
    "default_seed": 1,
    "vla": DEFAULT_VLA,
    **MISSION_DEFAULTS,
}


def as_bool(v, default: bool = True) -> bool:
    """A JSON boolean, or what a person might type instead: "false", "no", "off", "0", 0."""
    if isinstance(v, bool):
        return v
    if v is None:
        return default
    if isinstance(v, (int, float)):
        return v != 0
    if isinstance(v, str):
        return v.strip().lower() not in ("false", "no", "off", "0", "")
    return bool(v)


def coerce(value, default):
    """`value` in the type of `default`; raises ValueError when it cannot be read as that type."""
    if isinstance(default, bool):
        return as_bool(value, default)
    if isinstance(default, (int, float)):
        out = float(value)
        if not math.isfinite(out):
            raise ValueError("not a finite number")
        return out
    if isinstance(default, (list, tuple)):
        if not isinstance(value, (list, tuple)) or len(value) != len(default):
            raise ValueError(f"expected a list of {len(default)} numbers")
        return [float(v) for v in value]
    return value


def _xyz(v):
    """[x, y, z] from a list/tuple or a {"x","y","z"} dict."""
    if isinstance(v, Mapping):
        return float(v.get("x", 0.0)), float(v.get("y", 0.0)), float(v.get("z", 0.0))
    if isinstance(v, (list, tuple)) and len(v) >= 2:
        return float(v[0]), float(v[1]), float(v[2]) if len(v) > 2 else 0.0
    raise ValueError(f"not a position: {v!r}")


def parse_odometry(readings: Mapping) -> Tuple[float, float, float]:
    """(x_m, y_m, yaw_rad) in the world frame from odometry get_readings()."""
    pos = None
    for key in ("sim_position_m", "position_m", "position"):
        if key in readings:
            pos = _xyz(readings[key])
            break
    if pos is None:
        raise ValueError(f"odometry readings have no position; keys: {sorted(readings)}")
    if "yaw_deg" in readings:
        yaw = math.radians(float(readings["yaw_deg"]))
    elif "yaw_rad" in readings:
        yaw = float(readings["yaw_rad"])
    elif "orientation_wxyz" in readings:
        w, x, y, z = (float(v) for v in readings["orientation_wxyz"])
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    else:
        raise ValueError(f"odometry readings have no yaw; keys: {sorted(readings)}")
    return pos[0], pos[1], yaw


def parse_sim_time(readings: Mapping) -> Optional[float]:
    try:
        return float(readings["sim_time_s"])
    except (KeyError, TypeError, ValueError):
        return None


class ViamSim:
    """The mission's Sim interface on the real resources."""

    def __init__(self, base: Base, odo: MovementSensor, world: GenericComponent, arm: Optional[Arm],
                 tool: Optional[Gripper] = None, motion: Optional[Motion] = None, tool_frame: str = ""):
        self.base, self.odo, self.world, self.arm, self.tool = base, odo, world, arm, tool
        self.motion, self.tool_frame = motion, tool_frame
        self.has_arm = arm is not None
        self.has_tool = arm is not None and tool is not None

    def now(self) -> float:
        return time.monotonic()

    async def sleep(self, s: float) -> None:
        await asyncio.sleep(s)

    async def read_pose(self):
        r = await self.odo.get_readings()
        x, y, yaw = parse_odometry(r)
        return x, y, yaw, parse_sim_time(r)

    async def drive(self, forward_mps: float, yaw_radps: float) -> None:
        await self.base.set_velocity(linear=Vector3(x=0, y=forward_mps * 1000.0, z=0),
                                     angular=Vector3(x=0, y=0, z=math.degrees(yaw_radps)))

    async def stop(self) -> None:
        await self.base.stop()

    async def set_prop(self, name, position, orientation_wxyz) -> None:
        await self.world.do_command({"command": "set_prop_pose", "prop": name,
                                     "position": [float(v) for v in position],
                                     "orientation_wxyz": [float(v) for v in orientation_wxyz]})

    async def world_reset(self) -> None:
        await self.world.do_command({"command": "reset"})

    async def move_arm(self, joints_deg) -> None:
        await self.arm.move_to_joint_positions(JointPositions(values=list(joints_deg)))

    async def grab(self) -> bool:
        return bool(await self.tool.grab())

    async def release(self) -> None:
        await self.tool.open()

    async def tool_xy(self):
        """Where the frame system says the tool tip is, in world metres; None when it cannot say."""
        if self.motion is None or not self.tool_frame:
            return None
        pif = await self.motion.get_pose(component_name=self.tool_frame, destination_frame="world")
        return pif.pose.x / 1000.0, pif.pose.y / 1000.0

    async def get_prop(self, name):
        reply = await self.world.do_command({"command": "get_prop_pose", "prop": name})
        return _xyz(reply["pose"]["position"])


class SimJamTest(Generic, EasyResource):
    # The middle part is your module's name. scripts/rename.py sets it here, in meta.json and in the machine configs.
    MODEL: ClassVar[Model] = Model(ModelFamily("hackathons", "kazam"), "simjam-test")

    cfg: dict
    sim: ViamSim
    vla: VlaRunner
    mission: Optional[Mission] = None
    last_result: Optional[dict] = None
    last_reset: Optional[dict] = None
    needs_reset: bool = True
    lock: asyncio.Lock
    background: Optional[asyncio.Future] = None
    starting: bool = False

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        resource = super().new(config, dependencies)
        resource.lock = asyncio.Lock()
        resource.reconfigure(config, dependencies)
        return resource

    @classmethod
    def _attrs(cls, config: ComponentConfig) -> dict:
        attrs = {**DEFAULTS, **struct_to_dict(config.attributes)}
        attrs["vla"] = {**DEFAULT_VLA, **(attrs.get("vla") or {})}
        return attrs

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> Tuple[Sequence[str], Sequence[str]]:
        """Required: world, base, odometry. Optional: the roof arm, its tool and the VLA cameras."""
        a = cls._attrs(config)
        required = [str(a["world"]), str(a["base"]), str(a["odometry"])]
        optional = [str(a[k]) for k in ("arm", "tool", "motion") if a.get(k)]
        optional += [str(c) for c in a["vla"].get("cameras") or []]
        return required, optional

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        self.cfg = self._attrs(config)
        world = dependencies[GenericComponent.get_resource_name(str(self.cfg["world"]))]
        base = dependencies[Base.get_resource_name(str(self.cfg["base"]))]
        odo = dependencies[MovementSensor.get_resource_name(str(self.cfg["odometry"]))]
        arm = dependencies.get(Arm.get_resource_name(str(self.cfg["arm"]))) if self.cfg.get("arm") else None
        tool = dependencies.get(Gripper.get_resource_name(str(self.cfg["tool"]))) if self.cfg.get("tool") else None
        cams = {}
        for name in self.cfg["vla"].get("cameras") or []:
            cam = dependencies.get(Camera.get_resource_name(str(name)))
            if cam is not None:
                cams[str(name)] = cam
        motion = dependencies.get(Motion.get_resource_name(str(self.cfg["motion"]))) if self.cfg.get("motion") else None
        tool_frame = str(self.cfg["tool"]) if tool is not None else (str(self.cfg["arm"]) if arm is not None else "")
        self.sim = ViamSim(base, odo, world, arm, tool, motion, tool_frame)
        self.vla = VlaRunner(self.cfg["vla"], cams)
        self.needs_reset = True

    def _mission_cfg(self, command: Mapping) -> dict:
        """The mission's settings: defaults, then the service's attributes, then this command's options.
        Unknown options are ignored; an option that cannot be read as its type raises ValueError."""
        cfg = {}
        for k, default in MISSION_DEFAULTS.items():
            cfg[k] = default
            for source, where in ((self.cfg, "attribute"), (command, "option")):
                if k in source and source[k] is not None:
                    try:
                        cfg[k] = coerce(source[k], default)
                    except (TypeError, ValueError) as e:
                        raise ValueError(f"{where} {k!r}: {source[k]!r} is not usable ({e})")
        return cfg

    @staticmethod
    def _seed(command: Mapping) -> Optional[int]:
        seed = command.get("seed")
        if seed is None:
            return None
        try:
            return int(float(seed))
        except (TypeError, ValueError):
            raise ValueError(f"option 'seed': {seed!r} is not a number")

    # ---- the commands ----

    async def reset(self, seed: Optional[int] = None, command: Optional[Mapping] = None) -> dict:
        if seed is None:
            seed = int(float(self.cfg.get("default_seed", 1)))
        info = await reset_scene(self.sim, seed, self._mission_cfg(command or {}))
        self.last_reset = info
        self.needs_reset = False
        LOGGER.info("reset: seed %s", seed)
        return {"reset": True, "seed": seed,
                "debris": [{k: d[k] for k in ("name", "x", "y")} for d in info["debris"]]}

    async def run_task(self, command: Mapping) -> dict:
        cfg = self._mission_cfg(command)
        self.mission = Mission(self.sim, cfg, self.last_reset, observer=self._observe)
        return await self.mission.run()

    def _observe(self, state: dict) -> None:
        try:
            self.vla.tick(state)
        except Exception:
            pass

    async def run(self, command: Mapping) -> dict:
        """Run the task once, time it, and keep the result for `status`. Never raises: a failure is a result."""
        async with self.lock:
            start = time.monotonic()
            try:
                seed = self._seed(command)
                self._mission_cfg(command)                    # read the options before moving anything
                if self.needs_reset or seed is not None or "debris" in command or "actors" in command:
                    await self.reset(seed, command)
                start = time.monotonic()
                result = await self.run_task(command)
            except asyncio.CancelledError:
                # the module is shutting down or being reconfigured: stand still, then let the cancel through
                try:
                    await self.sim.stop()
                except Exception:
                    pass
                self.last_result = {"passed": False, "summary": "FAIL: the run was cancelled before it finished",
                                    "metrics": {"seed": (self.last_reset or {}).get("seed")}}
                self.needs_reset, self.mission = True, None
                raise
            except Exception as e:
                LOGGER.exception("run failed")
                try:
                    await self.sim.stop()
                except Exception:
                    pass
                result = {"passed": False, "summary": f"FAIL: the run raised {type(e).__name__}: {e}",
                          "metrics": {"seed": (self.last_reset or {}).get("seed")}}
            result.setdefault("metrics", {})["run_time_s"] = round(time.monotonic() - start, 2)
            self.last_result = result
            self.needs_reset = True
            self.mission = None
            LOGGER.info("run: %s", result.get("summary"))
            return result

    def _running(self) -> bool:
        return self.starting or self.lock.locked()

    async def status(self) -> dict:
        if self._running():
            if self.mission is not None:
                return {"running": True, "phase": self.mission.phase, "progress": self.mission.progress()}
            return {"running": True, "phase": "resetting the scene", "progress": {}}
        return self.last_result or {"passed": None, "summary": "no run yet", "metrics": {}}

    async def _run_and_clear(self, command: Mapping) -> dict:
        try:
            return await self.run(command)
        finally:
            self.starting = False

    def _busy(self) -> dict:
        return {"passed": None, "running": True,
                "summary": 'A run is in progress. Send {"command": "status"} to follow it or {"command": "stop"} to end it.'}

    async def do_command(
        self,
        command: Mapping[str, ValueTypes],
        *,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> Mapping[str, ValueTypes]:
        cmd = command.get("command")
        if cmd == "reset":
            if self._running():
                return self._busy()
            seed = self._seed(command)
            self._mission_cfg(command)
            async with self.lock:
                return await self.reset(seed, command)
        if cmd == "run":
            if self._running():
                return self._busy()
            # The mission runs in its own task, so a client that gives up waiting does not cut it off half way
            # with the mower still driving: it carries on, and `status` has the result.
            self.starting = True
            self.background = task = asyncio.ensure_future(self._run_and_clear(command))
            if not as_bool(command.get("wait"), True):
                return {"started": True, "summary": 'Run started. Send {"command": "status"} for progress and the result.'}
            return await asyncio.shield(task)
        if cmd == "status":
            return await self.status()
        if cmd == "stop":
            if self.mission is not None and self._running():
                self.mission.abort("stopped by the operator")
                return {"stopping": True}
            return {"stopping": False, "summary": "no run in progress"}
        if cmd == "list_scenarios":
            return {"options": SCENARIOS,
                    "examples": [{"command": "run"}, {"command": "run", "perception": False},
                                 {"command": "run", "sensor_range_m": 1.0}, {"command": "run", "seed": 3},
                                 {"command": "run", "pickup": False},
                                 {"command": "run", "actors": False, "debris": False}]}
        if cmd == "vla_status":
            return self.vla.status()
        if cmd == "vla_observe":
            state = self.mission.state() if self.mission is not None else {"phase": "idle"}
            if self.mission is None:
                try:
                    x, y, yaw, _ = await self.sim.read_pose()
                    state.update({"x": x, "y": y, "yaw": yaw})
                except Exception:
                    pass
            return await self.vla.observe(state, images=as_bool(command.get("images"), False))
        raise ValueError(f"Unknown command {cmd!r}. Use reset, run, status, stop, list_scenarios, vla_status or vla_observe.")
