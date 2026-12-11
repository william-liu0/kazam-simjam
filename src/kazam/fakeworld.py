"""A pure-Python stand-in for the simulator: a simulated clock, a lagged base, stored prop poses."""

import math
from typing import Dict, List, Optional


class FakeSim:
    has_arm = False

    def __init__(self, lag_s: float = 0.15, step_s: float = 0.005, has_arm: bool = False, report_sim_time: bool = True):
        self.lag_s, self.step_s = lag_s, step_s
        self.has_arm = has_arm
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
        self._count("move_arm")
        self.arm_moves.append(list(joints_deg))
        await self.sleep(2.0)

    def prop(self, name: str) -> Optional[dict]:
        return self.props.get(name)
