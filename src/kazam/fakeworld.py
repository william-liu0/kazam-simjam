"""A pure-Python stand-in for the simulator: a simulated clock, a lagged base, stored prop poses."""

import asyncio
import math
from typing import Dict, List, Optional

from .scene import TRAY, TRIM_TOOL


class FakeSim:
    has_arm = False
    has_tool = False

    def __init__(self, lag_s: float = 0.15, step_s: float = 0.005, has_arm: bool = False, report_sim_time: bool = True,
                 has_tool: bool = False, grab_works: bool = True, arm_move_s: float = 2.0):
        self.lag_s, self.step_s = lag_s, step_s
        self.has_arm = has_arm
        self.has_tool = has_tool and has_arm
        self.grab_works = grab_works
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
        self.props[name] = {"position": list(position), "orientation_wxyz": list(orientation_wxyz)}

    async def world_reset(self) -> None:
        self._count("world_reset")
        self.x = self.y = self.yaw = self.v = self.w = 0.0
        self.cmd = (0.0, 0.0)

    async def move_arm(self, joints_deg) -> None:
        """Takes arm_move_s of simulated time. The mission keeps ticking meanwhile, so just wait for the clock."""
        self._count("move_arm")
        self.arm_moves.append(list(joints_deg))
        end = self.t + self.arm_move_s
        while self.t < end - 1e-9:
            await asyncio.sleep(0)

    def _tool_xy(self):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return self.x + c * TRIM_TOOL[0] - s * TRIM_TOOL[1], self.y + s * TRIM_TOOL[0] + c * TRIM_TOOL[1]

    async def tool_xy(self):
        """The tool tip in the world: beside the body in the trim / pick pose, else over the roof."""
        if not self.has_tool or not self.arm_moves:
            return None
        if abs(self.arm_moves[-1][1] - 28.9) < 2.0:
            return self._tool_xy()
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return self.x + c * TRAY[0] - s * TRAY[1], self.y + s * TRAY[0] + c * TRAY[1]

    async def grab(self) -> bool:
        """Attach the loose prop under the tool, if one is within 0.15 m of it."""
        self._count("grab")
        if not self.grab_works:
            return False
        tx, ty = self._tool_xy()
        best = None
        for name, pr in self.props.items():
            x, y, z = pr["position"]
            d = math.hypot(x - tx, y - ty)
            if z < 0.2 and d < 0.15 and (best is None or d < best[0]):
                best = (d, name)
        self.held = best[1] if best else None
        return self.held is not None

    async def release(self) -> None:
        self._count("release")
        if self.held:
            c, s = math.cos(self.yaw), math.sin(self.yaw)
            self.props[self.held]["position"] = [self.x + c * TRAY[0] - s * TRAY[1], self.y + s * TRAY[0] + c * TRAY[1],
                                                 TRAY[2] + 0.02]
            self.held = None

    async def get_prop(self, name: str):
        self._count("get_prop")
        return tuple(self.props[name]["position"])

    def prop(self, name: str) -> Optional[dict]:
        return self.props.get(name)
