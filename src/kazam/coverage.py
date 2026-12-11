"""Coverage grid over the graded lawn and the edge-trim samples."""

import math
from typing import Sequence

from . import geometry as G
from .scene import CELL, EDGE_Y, MOW_X, MOW_Y


class Coverage:
    """CELL x CELL cells over MOW_X x MOW_Y; a cell is mowed when a cutter passes over its centre."""

    def __init__(self, x_range=MOW_X, y_range=MOW_Y, cell=CELL):
        self.x0, self.y0, self.cell = x_range[0], y_range[0], cell
        self.nx = int(math.ceil((x_range[1] - x_range[0]) / cell - 1e-9))
        self.ny = int(math.ceil((y_range[1] - y_range[0]) / cell - 1e-9))
        self.mowed = bytearray(self.nx * self.ny)

    def _range(self, lo: float, hi: float, origin: float, n: int):
        i0 = max(0, int(math.ceil((lo - origin) / self.cell - 0.5)))
        i1 = min(n - 1, int(math.floor((hi - origin) / self.cell - 0.5)))
        return range(i0, i1 + 1)

    def mark_rect(self, pose, xr: Sequence[float], half_w: float) -> None:
        corners = G.rect_corners(pose, xr, half_w)
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        eps = 1e-6
        for j in self._range(min(ys), max(ys), self.y0, self.ny):
            cy = self.y0 + (j + 0.5) * self.cell
            row = j * self.nx
            for i in self._range(min(xs), max(xs), self.x0, self.nx):
                if self.mowed[row + i]:
                    continue
                cx = self.x0 + (i + 0.5) * self.cell
                dx, dy = cx - x, cy - y
                lx, ly = c * dx + s * dy, -s * dx + c * dy
                if xr[0] - eps <= lx <= xr[1] + eps and -half_w - eps <= ly <= half_w + eps:
                    self.mowed[row + i] = 1

    def mark_disc(self, px: float, py: float, r: float) -> None:
        r2 = (r + 1e-6) ** 2
        for j in self._range(py - r, py + r, self.y0, self.ny):
            cy = self.y0 + (j + 0.5) * self.cell
            row = j * self.nx
            for i in self._range(px - r, px + r, self.x0, self.nx):
                cx = self.x0 + (i + 0.5) * self.cell
                if (cx - px) ** 2 + (cy - py) ** 2 <= r2:
                    self.mowed[row + i] = 1

    def fraction(self) -> float:
        return sum(self.mowed) / float(len(self.mowed))


class EdgeTrim:
    """Samples every 0.25 m along MOW_X at y = EDGE_Y + 0.10; trimmed when the head passes within tol."""

    def __init__(self, step=0.25, tol=0.15):
        n = int(math.floor((MOW_X[1] - MOW_X[0]) / step + 1e-9)) + 1
        self.xs = [MOW_X[0] + step * i for i in range(n)]
        self.y = EDGE_Y + 0.10
        self.tol = tol
        self.hit = [False] * n

    def mark(self, hx: float, hy: float) -> None:
        if abs(hy - self.y) > self.tol:
            return
        for i, x in enumerate(self.xs):
            if not self.hit[i] and math.hypot(hx - x, hy - self.y) <= self.tol:
                self.hit[i] = True

    def fraction(self) -> float:
        return sum(self.hit) / float(len(self.hit))
