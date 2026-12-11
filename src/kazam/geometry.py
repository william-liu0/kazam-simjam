"""Planar geometry in metres. A pose is (x, y, yaw_rad) in the world frame."""

import math
from typing import Iterator, Sequence, Tuple

Pose = Tuple[float, float, float]


def wrap(a: float) -> float:
    """An angle folded into [-pi, pi)."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def to_local(pose: Pose, px: float, py: float) -> Tuple[float, float]:
    """A world point in the pose's axes (x forward, y left)."""
    x, y, yaw = pose
    dx, dy = px - x, py - y
    c, s = math.cos(yaw), math.sin(yaw)
    return c * dx + s * dy, -s * dx + c * dy


def to_world(pose: Pose, lx: float, ly: float) -> Tuple[float, float]:
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return x + c * lx - s * ly, y + s * lx + c * ly


def rect_dist(pose: Pose, xr: Sequence[float], half_w: float, px: float, py: float) -> float:
    """Distance from a world point to a rectangle fixed to the pose (0 inside)."""
    lx, ly = to_local(pose, px, py)
    dx = max(xr[0] - lx, 0.0, lx - xr[1])
    dy = max(-half_w - ly, 0.0, ly - half_w)
    return math.hypot(dx, dy)


def rect_corners(pose: Pose, xr: Sequence[float], half_w: float):
    return [to_world(pose, lx, ly) for lx in xr for ly in (-half_w, half_w)]


def push_out(pose: Pose, xr: Sequence[float], half_w: float, px: float, py: float) -> Tuple[float, float]:
    """If the point is inside the rectangle, move it to the nearest point on its boundary."""
    lx, ly = to_local(pose, px, py)
    if not (xr[0] < lx < xr[1] and -half_w < ly < half_w):
        return px, py
    options = [
        (lx - xr[0], (xr[0], ly)),
        (xr[1] - lx, (xr[1], ly)),
        (ly + half_w, (lx, -half_w)),
        (half_w - ly, (lx, half_w)),
    ]
    _, (nx, ny) = min(options, key=lambda o: o[0])
    return to_world(pose, nx, ny)


def interp_pose(a: Pose, b: Pose, f: float) -> Pose:
    return (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + wrap(b[2] - a[2]) * f)


def sweep(a: Pose, b: Pose, step: float = 0.05, reach: float = 2.7) -> Iterator[Pose]:
    """Poses from a to b (both included) so no point within `reach` of base_link moves more than `step`."""
    move = max(math.hypot(b[0] - a[0], b[1] - a[1]) + abs(wrap(b[2] - a[2])) * reach, 1e-9)
    n = max(1, int(math.ceil(move / step)))
    for i in range(n + 1):
        yield interp_pose(a, b, i / n)


def yaw_quat(yaw: float):
    """[w, x, y, z] for a turn about world z."""
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def rect_dist_segment(pose: Pose, xr: Sequence[float], half_w: float, px: float, py: float, yaw: float,
                      half_len: float, samples: int = 5) -> float:
    """Distance from a short segment (centre, direction, half length) to a rectangle fixed to the pose."""
    if half_len <= 1e-6:
        return rect_dist(pose, xr, half_w, px, py)
    c, s = math.cos(yaw), math.sin(yaw)
    best = math.inf
    for i in range(samples):
        k = -1.0 + 2.0 * i / (samples - 1)
        best = min(best, rect_dist(pose, xr, half_w, px + c * half_len * k, py + s * half_len * k))
    return best
