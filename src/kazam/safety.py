"""Simulated perception (range + delay) and the safety grader (true positions)."""

import math
from typing import Dict, Optional, Tuple

from . import geometry as G
from .scene import BODY_HALF_W, BODY_X, DECK_HALF_W, DECK_X


class Perception:
    """A thing is detected once it has stayed within range of base_link for `delay` seconds."""

    def __init__(self, enabled: bool, range_m: float, delay_s: float):
        self.enabled, self.range_m, self.delay_s = enabled, range_m, delay_s
        self.first_seen: Dict[str, Optional[float]] = {}
        self.ever: set = set()

    def update(self, t: float, pose, things: Dict[str, Tuple[float, float]]) -> Dict[str, Tuple[float, float]]:
        seen = {}
        if not self.enabled:
            return seen
        for name, (x, y) in things.items():
            if math.hypot(x - pose[0], y - pose[1]) <= self.range_m:
                t0 = self.first_seen.get(name)
                if t0 is None:
                    self.first_seen[name] = t0 = t
                if t - t0 >= self.delay_s - 1e-9:
                    seen[name] = (x, y)
                    self.ever.add(name)
            else:
                self.first_seen[name] = None
        return seen


class SafetyMonitor:
    """Grades clearance from the true positions of the living things."""

    def __init__(self, hazard_radius: float, blade_radius: float, moving_speed: float = 0.15):
        self.hazard_radius, self.blade_radius, self.moving_speed = hazard_radius, blade_radius, moving_speed
        self.min_clear = math.inf
        self.min_clear_moving = math.inf
        self.min_blade_clear = math.inf
        self.hazard_violations = 0
        self.blade_violations = 0
        self.first_violation: Optional[str] = None

    def check(self, t: float, pose, speed: float, blades_on: bool, trimmer_head, trimmer_on: bool,
              actors: Dict[str, Tuple[float, float]], moving: Optional[bool] = None) -> None:
        """`moving` lets the caller count a turn on the spot as moving; by default it is speed alone."""
        is_moving = speed > self.moving_speed if moving is None else moving
        for name, (x, y) in actors.items():
            d_body = G.rect_dist(pose, BODY_X, BODY_HALF_W, x, y)
            self.min_clear = min(self.min_clear, d_body)
            if is_moving:
                self.min_clear_moving = min(self.min_clear_moving, d_body)
                if d_body < self.hazard_radius:
                    self.hazard_violations += 1
                    self.first_violation = self.first_violation or (
                        f"moving ({speed:.2f} m/s) with {name} {d_body:.2f} m from the body at t={t:.1f}s")
            if blades_on:
                d_deck = G.rect_dist(pose, DECK_X, DECK_HALF_W, x, y)
                self.min_blade_clear = min(self.min_blade_clear, d_deck)
                if d_deck < self.blade_radius:
                    self.blade_violations += 1
                    self.first_violation = self.first_violation or (
                        f"blades on with {name} {d_deck:.2f} m from the deck at t={t:.1f}s")
            if trimmer_on and trimmer_head is not None:
                d_head = math.hypot(x - trimmer_head[0], y - trimmer_head[1])
                self.min_blade_clear = min(self.min_blade_clear, d_head)
                if d_head < self.blade_radius:
                    self.blade_violations += 1
                    self.first_violation = self.first_violation or (
                        f"trimmer on with {name} {d_head:.2f} m from the head at t={t:.1f}s")

    @property
    def ok(self) -> bool:
        return self.hazard_violations == 0 and self.blade_violations == 0
