"""A pure-Python stand-in for the simulator: a simulated clock, a lagged base, stored prop poses, and an arm
whose tool tip is wherever its joint angles put it (kazam.armposes), so picks, tray slots and drops are checked
against the same kinematics the live machine has."""

import asyncio
import math
from typing import Dict, List, Optional, Tuple

from .scene import DEBRIS, TRAY, TRIM_TOOL

try:
    from . import armposes as AP
except Exception:  # pragma: no cover - the fake then falls back to two nominal tool spots
    AP = None
try:
    from . import estate as _E
except Exception:  # pragma: no cover
    _E = None

GRAB_RADIUS_M = 0.15      # the cup takes a prop whose centre is this close to the tool axis ...
GRAB_REACH_M = 0.16       # ... and whose top is at most this far below the tip
STOW_DEG = [-60.0, 0.0, 170.0, 60.0, 0.0, 0.0]


def _loose_names() -> set:
    names = {d["name"] for d in DEBRIS} | {"ball_1"}
    obj = getattr(_E, "OBJECT", None)
    if isinstance(obj, dict):
        names |= {str(k) for k in obj}
    elif isinstance(obj, (list, tuple)):
        names |= {str(o["name"]) for o in obj if isinstance(o, dict) and "name" in o}
    return names


class FakeSim:
    has_arm = False
    has_tool = False

    def __init__(self, lag_s: float = 0.15, step_s: float = 0.005, has_arm: bool = False, report_sim_time: bool = True,
                 has_tool: bool = False, grab_works: bool = True, arm_move_s: float = 2.0, no_grab=(),
                 clamps: int = 0, roof_slips: bool = False):
        self.lag_s, self.step_s = lag_s, step_s
        self.has_arm = has_arm
        self.has_tool = has_tool and has_arm
        self.grab_works = grab_works
        self.no_grab = set(no_grab)              # names the tool cannot hold on to
        self.arm_move_s = arm_move_s
        self.held: Optional[str] = None
        self.report_sim_time = report_sim_time
        self.t = 0.0
        self.x = self.y = self.yaw = 0.0
        self.v = self.w = 0.0
        self.cmd = (0.0, 0.0)
        self.props: Dict[str, dict] = {}
        self.calls: Dict[str, int] = {}
        self.arm_moves: List[list] = []
        self.joints: List[float] = list(STOW_DEG)
        self.loose = _loose_names()              # what the suction tool can pick up
        self.rest: Dict[str, float] = {}         # a prop's origin height when it lies on the ground
        self.riding: Dict[str, tuple] = {}       # props lying on the mower: name -> (base x, base y, z, world pos)
        self.clamps = int(clamps) if has_arm else 0          # vacuum pads in the roof, one per tray slot
        self.clamped: Dict[int, str] = {}        # pad index -> the prop it holds
        self.roof_slips = roof_slips             # a piece no pad holds slides off the roof when the mower turns
        self.slid_off: List[str] = []
        self.prop_log: List[Tuple[float, str, float]] = []   # (time, name, z) of every prop move

    def _count(self, name: str) -> None:
        self.calls[name] = self.calls.get(name, 0) + 1

    def now(self) -> float:
        return self.t

    async def sleep(self, s: float) -> None:
        end = self.t + max(0.0, s)
        while self.t < end - 1e-12:
            h = min(self.step_s, end - self.t)
            a = h / self.lag_s
            self.v += (self.cmd[0] - self.v) * a
            self.w += (self.cmd[1] - self.w) * a
            self.yaw += self.w * h
            self.x += self.v * math.cos(self.yaw) * h
            self.y += self.v * math.sin(self.yaw) * h
            self.t += h
        self._carry_riders()

    def _carry_riders(self) -> None:
        """Whatever lies on the roof travels with the mower (unless something else moved it since). With
        roof_slips, a piece that no pad holds slides off as soon as the mower turns."""
        for name, (bx, by, z, last) in list(self.riding.items()):
            pr = self.props.get(name)
            if pr is None or pr["position"] != last or self.held == name:
                del self.riding[name]
                continue
            if self.roof_slips and abs(self.w) > 0.3 and name not in self.clamped.values():
                del self.riding[name]
                wx, wy = self._to_world(bx, -1.3 if by <= 0 else 1.3)
                pr["position"] = [wx, wy, self.rest.get(name, 0.02)]
                self.slid_off.append(name)
                continue
            wx, wy = self._to_world(bx, by)
            pr["position"] = pos = [wx, wy, z]
            self.riding[name] = (bx, by, z, pos)

    async def read_pose(self):
        self._count("read_pose")
        return self.x, self.y, self.yaw, (self.t if self.report_sim_time else None)

    async def drive(self, forward_mps: float, yaw_radps: float) -> None:
        self._count("drive")
        self.cmd = (float(forward_mps), float(yaw_radps))

    async def stop(self) -> None:
        self._count("stop")
        self.cmd = (0.0, 0.0)

    async def set_prop(self, name: str, position, orientation_wxyz) -> None:
        self._count("set_prop")
        if self.held == name:                    # like the real simulator: a teleport lets go of a held prop
            self.held = None
        self.riding.pop(name, None)
        for i in [i for i, n in self.clamped.items() if n == name]:
            del self.clamped[i]
        pos = [float(v) for v in position]
        self.props[name] = {"position": pos, "orientation_wxyz": list(orientation_wxyz)}
        if name in self.loose and pos[2] < 0.5:
            self.rest[name] = pos[2]
        self.prop_log.append((self.t, name, pos[2]))

    async def world_reset(self) -> None:
        self._count("world_reset")
        self.x = self.y = self.yaw = self.v = self.w = 0.0
        self.cmd = (0.0, 0.0)
        self.held = None
        self.riding.clear()
        self.clamped.clear()
        self.joints = list(STOW_DEG)

    async def move_arm(self, joints_deg) -> None:
        """Takes arm_move_s of simulated time. The mission keeps ticking meanwhile, so just wait for the clock."""
        self._count("move_arm")
        if self.held and self.held in self.clamped.values():
            raise RuntimeError(f"arm move timed out: {self.held} is still clamped to the roof")
        self.arm_moves.append(list(joints_deg))
        end = self.t + self.arm_move_s
        while self.t < end - 1e-9:
            await asyncio.sleep(0)
        self.joints = [float(j) for j in joints_deg]

    # ---- the tool ----

    def _to_world(self, lx: float, ly: float):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return self.x + c * lx - s * ly, self.y + s * lx + c * ly

    def _tip_base(self):
        """The tool tip in base axes (x, y, z) for the joints the arm is at."""
        if AP is not None:
            return AP.tip_from_joints(self.joints)
        if abs(self.joints[1] - 28.9) < 2.0:     # without the kinematics: the trim / pick pose, else over the tray
            return TRIM_TOOL[0], TRIM_TOOL[1], 0.12
        return TRAY[0], TRAY[1], TRAY[2] + 0.165

    def _tool_xy(self):
        bx, by, _ = self._tip_base()
        return self._to_world(bx, by)

    async def tool_xy(self):
        """The tool tip in the world; None before the arm has moved (or without a tool)."""
        if not self.has_tool or not self.arm_moves:
            return None
        return self._tool_xy()

    def _under_tool(self, bx: float, by: float) -> float:
        """Height of whatever is under a base-axes point: the mower's body, or the ground."""
        if AP is not None:
            return AP.body_top(bx, by) if AP.in_footprint(bx, by) else 0.0
        return TRAY[2] if abs(by) < 1.08 else 0.0

    async def grab(self) -> bool:
        """Attach the loose prop under the tool: centre within GRAB_RADIUS_M of the tool axis, top no more than
        GRAB_REACH_M below the tip."""
        self._count("grab")
        if not self.grab_works:
            return False
        self._carry_riders()
        tx, ty = self._tool_xy()
        tz = self._tip_base()[2]
        best = None
        for name in self.loose:
            pr = self.props.get(name)
            if pr is None or name in self.no_grab:
                continue
            x, y, z = pr["position"]
            top = z + self.rest.get(name, 0.02)
            d = math.hypot(x - tx, y - ty)
            if d < GRAB_RADIUS_M and -0.05 <= tz - top <= GRAB_REACH_M and (best is None or d < best[0]):
                best = (d, name)
        self.held = best[1] if best else None
        if self.held:
            self.riding.pop(self.held, None)
        return self.held is not None

    async def release(self) -> None:
        """Let go: the prop lands under the tool, on the roof or on the ground."""
        self._count("release")
        if self.held:
            name, self.held = self.held, None
            bx, by, _ = self._tip_base()
            wx, wy = self._to_world(bx, by)
            under = self._under_tool(bx, by)
            self.props[name]["position"] = pos = [wx, wy, under + self.rest.get(name, 0.02)]
            if under > 0.3:                      # it landed on the mower: it rides along from now on
                self.riding[name] = (bx, by, pos[2], pos)

    # ---- the roof-tray pads and batch parking ----

    def _slot_xy(self, i: int):
        try:
            from .relocate import tray_slots_default
            return tray_slots_default()[i]
        except Exception:
            return (TRAY[0], TRAY[1] + 0.24 * ((i + 1) // 2) * (1 if i % 2 else -1))

    async def clamp(self, i: int) -> bool:
        """Pad i takes hold of the loose piece lying on its slot (within 0.12 m of the pad)."""
        self._count("clamp")
        if not 0 <= i < self.clamps or i in self.clamped:
            return False
        self._carry_riders()
        sx, sy = self._slot_xy(i)
        best = None
        for name, (bx, by, _z, _last) in self.riding.items():
            d = math.hypot(bx - sx, by - sy)
            if d < 0.12 and name not in self.clamped.values() and (best is None or d < best[0]):
                best = (d, name)
        if best is None:
            return False
        self.clamped[i] = best[1]
        return True

    async def unclamp(self, i: int) -> None:
        self._count("unclamp")
        self.clamped.pop(i, None)

    async def park_props(self, moves) -> None:
        """Every listed prop back at its configured pose, in one call (the poses given are those poses)."""
        self._count("park_props")
        for name, pos, yaw in moves:
            self.props[name] = {"position": [float(v) for v in pos],
                                "orientation_wxyz": [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]}
            self.prop_log.append((self.t, name, float(pos[2])))

    async def get_prop(self, name: str):
        self._count("get_prop")
        self._carry_riders()
        if self.held == name:
            bx, by, bz = self._tip_base()
            wx, wy = self._to_world(bx, by)
            return wx, wy, bz - 0.03 - self.rest.get(name, 0.02)
        return tuple(self.props[name]["position"])

    def prop(self, name: str) -> Optional[dict]:
        return self.props.get(name)
