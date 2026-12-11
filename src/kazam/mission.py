"""The mowing mission, written against a small `Sim` interface (real Viam resources or the fake).

A Sim provides:
    has_arm: bool
    now() -> float                      wall clock, seconds
    async sleep(s)                      wall-clock sleep
    async read_pose() -> (x, y, yaw_rad, sim_time_s or None)
    async drive(forward_mps, yaw_radps) one velocity command (no strafing)
    async stop()
    async set_prop(name, position_xyz, orientation_wxyz)
    async world_reset()
    async move_arm(joints_deg)          only called when has_arm; returns when the move is done
    has_tool: bool                      a suction tool on the arm
    async grab() -> bool                only called when has_tool: attach the prop under the tool
    async release()
    async get_prop(name) -> (x, y, z)   a prop's position now
    async tool_xy() -> (x, y) or None   optional: where the tool tip is in the world right now
"""

import asyncio
import math
import random
from typing import Callable, Dict, List, Optional

from . import geometry as G
from . import stability
from .actors import plan_actors, positions as actor_positions
from .coverage import Coverage, EdgeTrim
from .safety import Perception, SafetyMonitor
from .scene import (ACTORS, ARM_MOUNT, BODY_HALF_W, BODY_X, DEBRIS, DEBRIS_PARK, DEBRIS_STRIPES, DECK_HALF_W, DECK_X,
                    LAWN, MARK_HIDE_Z, MARKS, STRIPE_PITCH, STRIPE_X, STRIPE_Y, TRIM_BASE_Y, TRIM_RADIUS, TRIM_TOOL)

DEFAULTS = {
    "mow_mps": 1.2,
    "transit_mps": 0.8,
    "trim_mps": 0.6,
    "creep_mps": 0.4,
    "max_yaw_radps": 0.9,
    "accel_mps2": 1.5,
    "brake_mps2": 2.5,
    "yaw_accel_radps2": 3.0,
    "tick_s": 0.125,
    "stop_radius_m": 2.4,
    "resume_radius_m": 3.0,
    "resume_hold_s": 1.0,
    "sensor_range_m": 12.0,
    "detect_delay_s": 0.3,
    "perception": True,
    "actors": True,
    "debris": True,
    "debris_margin_m": 0.3,
    "hazard_radius_m": 0.8,
    "blade_radius_m": 2.0,
    "min_coverage": 0.90,
    "min_edge_trim": 0.90,
    "time_limit_s": 240.0,
    "settle_s": 1.0,
    # UR20 joint angles in degrees, verified on the live machine. In the trim / pick pose the tool tip is at
    # TRIM_TOOL beside the body, 0.12 m above the ground; hover is the same spot 0.45 m up. A carried piece goes
    # lift (same spot, 0.50 m above the roof) -> over (above the tray, same height) -> drop (0.25 m above the
    # tray). In every pose j2 + j3 + j4 = 90 and j5 = 90, so the tool points straight down the whole way.
    "trim_joints_deg": [76.3, 28.9, 42.7, 18.4, 90.0, -23.7],
    "hover_joints_deg": [76.3, 4.0, 76.1, 9.9, 90.0, -23.7],
    "lift_joints_deg": [76.3, -71.4, 84.4, 77.0, 90.0, -23.7],
    "over_joints_deg": [-50.5, -80.5, 96.3, 74.3, 90.0, -25.5],
    "drop_joints_deg": [-50.5, -73.2, 108.6, 54.6, 90.0, -25.5],
    "stow_joints_deg": [-60.0, 0.0, 170.0, 60.0, 0.0, 0.0],
    "pickup": True,
    "pick_window_m": 0.20,
    "pan_sign": 1.0,
    # The tip-over check (see stability.py): the body, the arm and its rated payload, on a slope, while braking.
    "vehicle_mass_kg": stability.VEHICLE["mass_kg"],
    "arm_mass_kg": stability.ARM["mass_kg"],
    "arm_payload_kg": stability.ARM["payload_kg"],
    "stability_slope_deg": 15.0,
    "stability_brake_g": 0.5,
    "min_stability_factor": 2.0,
}

# Run options a `run` command may override, and what each one proves.
SCENARIOS = {
    "seed": "Replays one scene: debris spots and actor paths are deterministic for a seed (default 1).",
    "perception": "false: the robot detects nothing. Proves the test fails on safety (blades on near a child/dog).",
    "sensor_range_m": "e.g. 1.0: the robot sees too late. Proves the test fails on safety.",
    "detect_delay_s": "Perception latency in seconds (default 0.3).",
    "actors": "false: no living things cross the lawn (clean coverage run).",
    "debris": "false: no debris on the lawn.",
    "pickup": "false: the arm does not pick debris up; the mower raises its deck over it instead.",
    "vehicle_mass_kg": "e.g. 150: a body too light to carry the arm. Proves the test fails on stability.",
    "min_coverage": "Coverage threshold (default 0.90). 0.99 makes a normal run fail on coverage.",
    "min_edge_trim": "Edge-trim threshold (default 0.90).",
    "time_limit_s": "Time limit (default 240). A small value proves the run fails on time.",
    "mow_mps": "Mowing speed (default 1.2 m/s).",
    "stop_radius_m": "Stop when a living thing is this close to the body (default 2.4).",
    "resume_radius_m": "Resume when all are beyond this (default 3.0).",
}

MOVE_THRESHOLD_MPS = 0.15
FENCE_MAX_Y = LAWN["position"][1] + LAWN["scale"][1] / 2 + 0.3
FENCE_X = (-3.3, 16.8)


def place_debris(seed: int, enabled: bool = True) -> List[dict]:
    """Seeded debris spots. Item i lies beside stripe DEBRIS_STRIPES[i % 2], x in [3, 10], on the line the arm's
    tool runs along (TRIM_TOOL[1] to the mower's right), which is a wheel track of the next stripe."""
    rng = random.Random(seed * 104729 + 3)
    out: List[dict] = []
    for i, d in enumerate(DEBRIS):
        r, z = max(d["size"][:2]) / 2, d["size"][2] / 2 + 0.01
        if not enabled:
            x, y = DEBRIS_PARK[i % len(DEBRIS_PARK)]
            out.append({"name": d["name"], "x": x, "y": y, "yaw": 0.0, "active": False, "r": r, "z": z})
            continue
        stripe = DEBRIS_STRIPES[i % len(DEBRIS_STRIPES)]
        x = rng.uniform(*d.get("x_range", (3.0, 10.0)))
        y = STRIPE_Y[stripe] + TRIM_TOOL[1]
        # a stick lies roughly along the stripe, so the tool cannot miss it sideways
        yaw = rng.uniform(-0.2, 0.2) if d["kind"] == "stick" else rng.uniform(-math.pi, math.pi)
        out.append({"name": d["name"], "x": round(x, 3), "y": round(y, 3), "yaw": round(yaw, 3),
                    "active": True, "r": r, "z": z,
                    # its footprint for the mowed-over test: a segment along its length, with half its width around it
                    "half_len": (max(d["size"][:2]) - min(d["size"][:2])) / 2, "rad": min(d["size"][:2]) / 2})
    return out


async def reset_scene(sim, seed: int, cfg: Optional[dict] = None) -> dict:
    """Stop, reset the world, wait, then place the debris and stand the living things at their waiting spots."""
    cfg = {**DEFAULTS, **(cfg or {})}
    await sim.stop()
    await sim.world_reset()
    await sim.sleep(float(cfg["settle_s"]))
    debris = place_debris(seed, bool(cfg["debris"]))
    for d in debris:
        await sim.set_prop(d["name"], [d["x"], d["y"], d["z"]], G.yaw_quat(d["yaw"]))
    for m in MARKS:  # hide the stripe markers; a scene without them is fine
        try:
            await sim.set_prop(m["name"], [m["position"][0], m["position"][1], MARK_HIDE_Z], G.yaw_quat(0.0))
        except Exception:
            break
    waits = {p.name: p for p in (plan_actors(seed) if cfg["actors"] else [])}
    for a in ACTORS:
        plan = waits.get(a["name"])
        x, y = plan.wait if plan else a["park"]
        yaw = plan.nominal(0.0)[2] if plan else 0.0
        await sim.set_prop(a["name"], [x, y, a["size"][2] / 2 + 0.01], G.yaw_quat(yaw))
    return {"seed": seed, "debris": debris}


def build_plan() -> List[dict]:
    segs: List[dict] = []
    for k in range(len(STRIPE_Y)):
        y = STRIPE_Y[k]
        x0, x1 = (STRIPE_X[0], STRIPE_X[1]) if k % 2 == 0 else (STRIPE_X[1], STRIPE_X[0])
        segs.append({"kind": "drive", "a": (x0, y), "b": (x1, y), "tool": "deck", "name": f"stripe {k}", "stripe": k})
        if k < len(STRIPE_Y) - 1:
            segs.append({"kind": "spin", "yaw": -math.pi / 2, "name": f"turn {k}"})
            segs.append({"kind": "drive", "a": (x1, y), "b": (x1, y - STRIPE_PITCH), "tool": None, "name": f"turn {k}"})
            segs.append({"kind": "spin", "yaw": math.pi if k % 2 == 0 else 0.0, "name": f"turn {k}"})
    segs.append({"kind": "spin", "yaw": 0.0, "hint": 1.0, "name": "face edge"})
    segs.append({"kind": "arm", "pose": "trim", "name": "arm to trim pose"})
    segs.append({"kind": "drive", "a": (STRIPE_X[0], TRIM_BASE_Y), "b": (STRIPE_X[1], TRIM_BASE_Y), "tool": "trimmer",
                 "name": "edge trim"})
    segs.append({"kind": "arm", "pose": "stow", "name": "arm to stow"})
    return segs


def _num(v, default):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


class Mission:
    def __init__(self, sim, cfg: Optional[dict] = None, scene: Optional[dict] = None,
                 observer: Optional[Callable[[dict], None]] = None):
        self.sim = sim
        self.cfg = {**DEFAULTS, **(cfg or {})}
        self.scene = scene or {"seed": 1, "debris": place_debris(1, bool(self.cfg["debris"]))}
        self.seed = int(self.scene.get("seed", 1))
        self.observer = observer
        self.plan = build_plan()
        self.seg_i = 0
        self.phase = "starting"
        self.t = 0.0
        self.blades_on = False
        self.trimmer_on = False
        self.v_cmd = 0.0
        self.w_cmd = 0.0
        self.speed = 0.0
        self.yaw_rate = 0.0
        self.pose = (0.0, 0.0, 0.0)
        self.waiting_for: Optional[str] = None
        self.clear_since: Optional[float] = None
        self.stops = 0
        self.wait_s = 0.0
        self.debris_raises = 0
        self._debris_window: set = set()
        self.arm_used = False
        self.arm_error: Optional[str] = None
        self.aborted: Optional[str] = None
        self._marks_off = False
        self._arm_task: Optional[asyncio.Task] = None
        self._arm_label = ""
        self._arm_seg = -1
        self.head_local = (TRIM_TOOL[0], TRIM_TOOL[1])   # the trimmer head in base axes; measured when it deploys
        self.head_source = "not deployed"
        self.trim_ready = False
        self.collected: List[str] = []
        self.lost: List[str] = []
        self.pick_attempts = 0
        self.pick_failures: List[str] = []
        self.coverage = Coverage()
        self.edge = EdgeTrim()
        c = self.cfg
        self.actor_plans = plan_actors(self.seed) if c["actors"] else []
        self.debris = [d for d in self.scene.get("debris", []) if d.get("active", True)]
        self.debris_mowed = set()
        self.perception = Perception(bool(c["perception"]), _num(c["sensor_range_m"], 12.0), _num(c["detect_delay_s"], 0.3))
        self.safety = SafetyMonitor(_num(c["hazard_radius_m"], 0.8), _num(c["blade_radius_m"], 2.0), MOVE_THRESHOLD_MPS)
        self.fence_excursions = 0
        self._outside = False
        self._prop_rr = 0
        self._last_prop: Dict[str, tuple] = {}
        self.timeline: List[str] = []

    # ---- status ----

    def progress(self) -> dict:
        return {"segment": self.seg_i, "segments": len(self.plan), "t_s": round(self.t, 1),
                "coverage": round(self.coverage.fraction(), 3), "edge_trim": round(self.edge.fraction(), 3),
                "stops": self.stops, "blades_on": self.blades_on, "trimmer_on": self.trimmer_on,
                "pose": [round(self.pose[0], 2), round(self.pose[1], 2), round(math.degrees(self.pose[2]), 1)]}

    def state(self) -> dict:
        return {"x": self.pose[0], "y": self.pose[1], "yaw": self.pose[2], "speed": self.speed,
                "yaw_rate": self.yaw_rate, "blades_on": self.blades_on, "trimmer_on": self.trimmer_on,
                "phase": self.phase, "t": self.t}

    def abort(self, reason: str) -> None:
        """End the run at the next tick; it is graded as failed."""
        self.aborted = reason

    def _log(self, msg: str) -> None:
        self.timeline.append(f"{self.t:6.1f}s {msg}")

    # ---- grading ----

    def head_pos(self, pose):
        return G.to_world(pose, self.head_local[0], self.head_local[1])

    def _grade_interval(self, a, b, deck_on: bool, trim_on: bool) -> None:
        if not (deck_on or trim_on or self.debris):
            return
        for p in G.sweep(a, b, 0.05):
            if deck_on:
                self.coverage.mark_rect(p, DECK_X, DECK_HALF_W)
                for d in self.debris:
                    if d["name"] in self.debris_mowed or d.get("picking"):
                        continue
                    if G.rect_dist_segment(p, DECK_X, DECK_HALF_W, d["x"], d["y"], d.get("yaw", 0.0),
                                           d.get("half_len", 0.0)) < d.get("rad", d["r"]):
                        self.debris_mowed.add(d["name"])
                        self._log(f"MOWED OVER {d['name']}")
            if trim_on:
                hx, hy = self.head_pos(p)
                self.coverage.mark_disc(hx, hy, TRIM_RADIUS)
                self.edge.mark(hx, hy)

    def _check_fence(self, pose) -> None:
        ys = [c[1] for c in G.rect_corners(pose, BODY_X, BODY_HALF_W)]
        out = max(ys) > FENCE_MAX_Y or not (FENCE_X[0] <= pose[0] <= FENCE_X[1])
        if out and not self._outside:
            self.fence_excursions += 1
            self._log(f"geofence excursion at {pose[0]:.2f}, {pose[1]:.2f}")
        self._outside = out

    # ---- policies ----

    def living_policy(self, seen: Dict[str, tuple], pose) -> bool:
        """True while the robot must stand still with blades off."""
        c = self.cfg
        d = {n: G.rect_dist(pose, BODY_X, BODY_HALF_W, x, y) for n, (x, y) in seen.items()}
        near = [n for n, v in d.items() if v < float(c["stop_radius_m"])]
        if self.waiting_for is None:
            if near:
                self.waiting_for = min(near, key=lambda n: d[n])
                self.clear_since = None
                self.stops += 1
                self._log(f"stop: {self.waiting_for} {d[self.waiting_for]:.2f} m away")
            return self.waiting_for is not None
        if all(v > float(c["resume_radius_m"]) for v in d.values()):
            if self.clear_since is None:
                self.clear_since = self.t
            if self.t - self.clear_since >= float(c["resume_hold_s"]):
                self._log(f"resume after {self.waiting_for}")
                self.waiting_for = None
                return False
        else:
            self.clear_since = None
        return True

    def can_pick(self) -> bool:
        return bool(self.cfg["pickup"]) and getattr(self.sim, "has_arm", False) and getattr(self.sim, "has_tool", False)

    async def handle_debris(self, pose, seen: Dict[str, tuple]):
        """Decide what to do about detected debris on a mowing stripe.

        Returns (deck_allowed, speed_cap or None, hold). With an arm and a tool, debris lying on the tool's line
        beside the mower is picked up: the mower slows, stops with the tool over it, and the arm lifts it into the
        roof tray. Anything else that would pass under the deck gets the deck raised (blades off) while it passes.
        """
        m = float(self.cfg["debris_margin_m"])
        win = float(self.cfg["pick_window_m"])
        allowed, cap, hold = True, None, False
        facing = abs(G.wrap(pose[2])) < math.radians(8)      # picks happen on +x stripes
        for d in self.debris:
            if d.get("picking"):                             # the arm is on it: stand still, nothing else to decide
                hold = True
                continue
            if d["name"] not in seen:
                continue
            lx, ly = G.to_local(pose, d["x"], d["y"])
            ds = lx - TRIM_TOOL[0]                           # distance still to drive until the tool is over it
            if (self.can_pick() and facing and not d.get("no_pick") and abs(ly - TRIM_TOOL[1]) <= win
                    and -0.25 < ds < 6.0):
                if ds > 0.03:
                    c = max(0.08, 0.7 * ds + 0.05)           # ease in: about 0.1 m/s over the last few centimetres
                    cap = c if cap is None else min(cap, c)
                else:
                    hold = True
                    if self._arm_task is None and self.speed < 0.05:
                        self._start_arm(self._pickup(d), f"picking up {d['name']}")
                continue
            if abs(ly) > DECK_HALF_W + d["r"] + m:
                continue
            start, end = DECK_X[1] + m + d["r"], DECK_X[0] - m - d["r"]
            if end < lx < start:
                allowed = False
                c = float(self.cfg["creep_mps"])
                cap = c if cap is None else min(cap, c)
                if d["name"] not in self._debris_window:
                    self._debris_window.add(d["name"])
                    self.debris_raises += 1
                    self._log(f"deck up over {d['name']}")
            elif start <= lx < start + 1.2:
                c = float(self.cfg["creep_mps"])
                cap = c if cap is None else min(cap, c)
        return allowed, cap, hold

    # ---- the arm: every move runs as a task so the mission keeps ticking (actors move, safety is graded) ----

    def _start_arm(self, coro, label: str) -> None:
        self._arm_label = label
        self._arm_task = asyncio.ensure_future(coro)
        self._log(label)

    def _reap_arm(self) -> None:
        """Clear a finished arm task; an arm failure is recorded, never raised."""
        task, self._arm_task = self._arm_task, None
        try:
            task.result()
        except Exception as e:
            self.arm_error = f"{type(e).__name__}: {e}"
            self._log(f"arm error during {self._arm_label}: {self.arm_error}")

    async def _arm_to(self, pose_name: str) -> None:
        joints = self.cfg.get(f"{pose_name}_joints_deg")
        if not joints:
            return
        if pose_name != "trim":
            self.trim_ready = False
        await self.sim.move_arm([float(j) for j in joints])
        self.arm_used = True
        if pose_name == "trim":
            await self._measure_head()

    async def _measure_head(self) -> None:
        """The trimmer only counts once the arm has put the head where it belongs. Ask the frame system where the
        tool tip really is and grade with that; fall back to the nominal spot when nothing can tell us."""
        measured = None
        if hasattr(self.sim, "tool_xy"):
            try:
                measured = await self.sim.tool_xy()
            except Exception as e:
                self._log(f"could not measure the trimmer head: {type(e).__name__}: {e}")
        if measured is None:
            self.head_local, self.head_source = (TRIM_TOOL[0], TRIM_TOOL[1]), "nominal"
        else:
            x, y, yaw, _ = await self.sim.read_pose()
            lx, ly = G.to_local((x, y, yaw), measured[0], measured[1])
            self.head_local, self.head_source = (round(lx, 3), round(ly, 3)), "measured"
            if math.hypot(lx - TRIM_TOOL[0], ly - TRIM_TOOL[1]) > 0.15:
                self._log(f"trimmer head is at ({lx:.2f}, {ly:.2f}) in the body frame, not at {TRIM_TOOL}")
        self.trim_ready = True

    def _joints(self, key: str, pan_deg: float = 0.0) -> List[float]:
        q = [float(j) for j in self.cfg[key]]
        q[0] += pan_deg
        return q

    async def _let_go(self, d: dict) -> bool:
        """Open the tool, let the piece settle and say whether it is on the roof. A piece that is back on the lawn
        is avoided from now on and graded where it lies."""
        await self.sim.release()
        await self.sim.sleep(0.6)
        px, py, pz = await self.sim.get_prop(d["name"])
        if pz > 0.8:
            return True
        d["x"], d["y"], d["half_len"], d["rad"] = px, py, 0.0, d["r"]
        return False

    async def _pickup(self, d: dict) -> None:
        """Lift one piece of debris into the roof tray. The base is already stopped.

        The carry path matters. Swung straight from beside the body to the tray, a carried stick drags across the
        side of the shell, pushes the wrist back and the move times out (seen on the live machine). So the arm lifts
        the piece clear of the roof first, swings over the tray at that height and only then lowers it. If anything
        fails after a grab, the tool still lets go: a piece left stuck on it would jam every later arm move."""
        name = d["name"]
        ok, pan, held = False, 0.0, False
        try:
            d["picking"] = True
            self.pick_attempts += 1
            x, y, yaw, _ = await self.sim.read_pose()
            lx, _ly = G.to_local((x, y, yaw), d["x"], d["y"])
            # The base stops within a few centimetres; the shoulder pan takes up what is left along the stripe.
            radial = abs(TRIM_TOOL[1] - ARM_MOUNT[1])
            pan = float(self.cfg["pan_sign"]) * math.degrees(
                math.asin(G.clamp((lx - TRIM_TOOL[0]) / radial, -0.35, 0.35)))
            self.trim_ready = False
            await self.sim.move_arm(self._joints("hover_joints_deg", pan))
            await self.sim.move_arm(self._joints("trim_joints_deg", pan))
            held = bool(await self.sim.grab())
            await self.sim.move_arm(self._joints("hover_joints_deg", pan))
            if held:
                await self.sim.move_arm(self._joints("lift_joints_deg", pan))   # straight up, clear of the roof
                await self.sim.move_arm(self._joints("over_joints_deg"))        # across, above the tray
                await self.sim.move_arm(self._joints("drop_joints_deg"))        # down onto the tray
        finally:
            self.arm_used = True
            try:
                if held:
                    ok = await self._let_go(d)
                    await self.sim.move_arm(self._joints("over_joints_deg"))    # back up, clear of the tray
                await self.sim.move_arm(self._joints("stow_joints_deg"))
            finally:
                d["picking"] = False
                if ok:
                    self.collected.append(name)
                    self.debris = [o for o in self.debris if o["name"] != name]
                    self._log(f"collected {name} (pan {pan:+.1f} deg)")
                else:
                    d["no_pick"] = True                      # fall back to raising the deck over it
                    self.pick_failures.append(name)
                    self._log(f"could not pick {name}; will raise the deck over it")

    async def _check_tray(self) -> List[str]:
        """Collected debris has to still be on the roof at the end; anything that slid off is back on the lawn."""
        lost = []
        if not self.collected or not hasattr(self.sim, "get_prop"):
            return lost
        for name in self.collected:
            try:
                _x, _y, z = await self.sim.get_prop(name)
            except Exception as e:
                self._log(f"could not check {name} in the tray: {type(e).__name__}: {e}")
                continue
            if z < 0.8:
                lost.append(name)
                self._log(f"{name} fell off the roof tray")
        return lost

    # ---- control ----

    def _drive_ctrl(self, pose, seg, speed):
        (ax, ay), (bx, by) = seg["a"], seg["b"]
        L = math.hypot(bx - ax, by - ay)
        ux, uy = (bx - ax) / L, (by - ay) / L
        x, y, yaw = pose
        along = (x - ax) * ux + (y - ay) * uy
        lateral = -(x - ax) * uy + (y - ay) * ux
        remaining = L - along
        if remaining <= 0.12 or math.hypot(bx - x, by - y) <= 0.12:
            return 0.0, 0.0, True
        herr = G.wrap(math.atan2(uy, ux) - yaw)
        wmax = float(self.cfg["max_yaw_radps"])
        if abs(herr) > math.radians(12):
            return 0.0, self._spin_rate(herr), False
        w = G.clamp(2.0 * herr - 1.5 * lateral, -wmax, wmax)
        v = min(speed, 0.1 + math.sqrt(2 * 0.6 * max(remaining - 0.1, 0.0)))
        return v, w, False

    def _spin_rate(self, err: float) -> float:
        wmax = float(self.cfg["max_yaw_radps"])
        w = G.clamp(1.5 * err, -wmax, wmax)
        if abs(w) < 0.1:
            w = math.copysign(0.1, err)
        return w

    def _spin_ctrl(self, yaw, seg):
        err = G.wrap(seg["yaw"] - yaw)
        hint = seg.get("hint")
        if hint and abs(err) > math.radians(170) and math.copysign(1, err) != hint:
            err += 2 * math.pi * hint
        if abs(err) < math.radians(1.5):
            return 0.0, 0.0, True
        return 0.0, self._spin_rate(err), False

    def _ramp(self, v_t: float, w_t: float, dt: float) -> None:
        c = self.cfg
        up, down = float(c["accel_mps2"]) * dt, float(c["brake_mps2"]) * dt
        dv = v_t - self.v_cmd
        if abs(v_t) > abs(self.v_cmd):
            dv = G.clamp(dv, -up, up)
        else:
            dv = G.clamp(dv, -down, down)
        self.v_cmd += dv
        dw = float(c["yaw_accel_radps2"]) * dt
        self.w_cmd += G.clamp(w_t - self.w_cmd, -dw, dw)

    async def _show_mark(self, seg: dict) -> None:
        """Slide the marker for a finished stripe (or the trimmed edge) onto the lawn. Purely for the eye."""
        if "stripe" in seg:
            name = f"mowed_{seg['stripe']}"
        elif seg.get("tool") == "trimmer" and self.trim_ready:
            name = "trimmed_edge"
        else:
            return
        mark = next((m for m in MARKS if m["name"] == name), None)
        if mark is None or self._marks_off:
            return
        try:
            await self.sim.set_prop(name, mark["position"], G.yaw_quat(0.0))
        except Exception as e:   # an older scene without markers: stop trying
            self._marks_off = True
            self._log(f"no stripe markers in this scene ({type(e).__name__})")

    async def _move_one_actor(self, true_pos: Dict[str, tuple]) -> None:
        if not self.actor_plans:
            return
        n = len(self.actor_plans)
        for k in range(n):
            plan = self.actor_plans[(self._prop_rr + k) % n]
            x, y, h, _ = true_pos[plan.name]
            key = (round(x, 3), round(y, 3), round(h, 2))
            if self._last_prop.get(plan.name) == key:
                continue
            self._prop_rr = (self._prop_rr + k + 1) % n
            self._last_prop[plan.name] = key
            try:
                await self.sim.set_prop(plan.name, [x, y, plan.size[2] / 2 + 0.01], G.yaw_quat(h))
            except Exception as e:
                self._log(f"set_prop {plan.name} failed: {e}")
            return

    # ---- the run ----

    async def run(self) -> dict:
        c = self.cfg
        tick = float(c["tick_s"])
        limit = float(c["time_limit_s"])
        x, y, yaw, st = await self.sim.read_pose()
        wall0 = self.sim.now()
        sim0 = st
        self.pose = (x, y, yaw)
        last_pose, last_t = self.pose, 0.0
        deck_prev = trim_prev = False
        timed_out = False
        next_wall = wall0
        try:
            while self.seg_i < len(self.plan):
                seg = self.plan[self.seg_i]
                x, y, yaw, st = await self.sim.read_pose()
                self.t = (st - sim0) if (st is not None and sim0 is not None) else (self.sim.now() - wall0)
                pose = (x, y, yaw)
                dt = max(self.t - last_t, 1e-6)
                self.speed = math.hypot(x - last_pose[0], y - last_pose[1]) / dt
                self.yaw_rate = G.wrap(yaw - last_pose[2]) / dt
                self.pose = pose

                # grade the interval that just ended, with the tools as they were
                self._grade_interval(last_pose, pose, deck_prev, trim_prev)
                self._check_fence(pose)
                # turning on the spot swings the corners at over 2 m/s, so it counts as moving
                moving = self.speed > MOVE_THRESHOLD_MPS or abs(self.yaw_rate) > 0.1
                true_pos = actor_positions(self.actor_plans, self.t, pose, seg.get("stripe"), self.speed, moving)
                living = {n: (p[0], p[1]) for n, p in true_pos.items()}
                self.safety.check(self.t, pose, self.speed, deck_prev, self.head_pos(pose), trim_prev, living, moving)
                if self.t > limit:
                    timed_out = True
                    self._log("time limit reached")
                    break
                if self.aborted:
                    self._log(self.aborted)
                    break

                # perceive and decide
                things = dict(living)
                things.update({d["name"]: (d["x"], d["y"]) for d in self.debris})
                seen = self.perception.update(self.t, pose, things)
                seen_living = {n: v for n, v in seen.items() if n in living}
                hold = self.living_policy(seen_living, pose)

                if self._arm_task is not None and self._arm_task.done():
                    self._reap_arm()
                tool = seg.get("tool")
                speed = {"deck": float(c["mow_mps"]), "trimmer": float(c["trim_mps"])}.get(tool, float(c["transit_mps"]))
                deck_ok, pick_hold = True, False
                if tool == "deck":
                    deck_ok, cap, pick_hold = await self.handle_debris(pose, seen)
                    if cap is not None:
                        speed = min(speed, cap)

                if seg["kind"] == "arm":
                    # start the move once, stand still while it runs, go on when it is done
                    if self._arm_seg != self.seg_i and self._arm_task is None:
                        self._arm_seg = self.seg_i
                        if getattr(self.sim, "has_arm", False):
                            self._start_arm(self._arm_to(seg["pose"]), seg["name"])
                    v_t, w_t, done = 0.0, 0.0, self._arm_task is None
                elif seg["kind"] == "drive":
                    v_t, w_t, done = self._drive_ctrl(pose, seg, speed)
                else:
                    v_t, w_t, done = self._spin_ctrl(yaw, seg)

                arm_busy = self._arm_task is not None
                if arm_busy or pick_hold:
                    v_t = w_t = 0.0
                    done = done and seg["kind"] == "arm" and not arm_busy
                if hold:
                    v_t = w_t = 0.0
                    done = False
                    self.wait_s += dt
                    self.phase = f"waiting for {self.waiting_for}"
                else:
                    self.phase = self._arm_label if arm_busy else seg["name"]
                self.blades_on = tool == "deck" and not hold and deck_ok and not done and not arm_busy and not pick_hold
                self.trimmer_on = tool == "trimmer" and self.trim_ready and not hold and not done and not arm_busy
                if done:
                    self.seg_i += 1
                    self._log(f"done: {seg['name']}")
                    await self._show_mark(seg)

                self._ramp(v_t, w_t, dt)
                await self.sim.drive(self.v_cmd, self.w_cmd)
                await self._move_one_actor(true_pos)
                if self.observer is not None:
                    try:
                        self.observer(self.state())
                    except Exception:
                        pass

                deck_prev, trim_prev = self.blades_on, self.trimmer_on
                last_pose, last_t = pose, self.t
                next_wall = max(next_wall + tick, self.sim.now())       # never try to catch up after a slow tick
                await self.sim.sleep(max(0.0, next_wall - self.sim.now()))
                await asyncio.sleep(0)                                  # let a running arm task take its turn

        finally:
            # whatever ended the loop (done, time, stop, an error, a cancelled call): stand still and park the arm task
            self.blades_on = self.trimmer_on = False
            self.phase = "done"
            try:
                await self.sim.stop()
            except Exception:
                pass
            task, self._arm_task = self._arm_task, None
            if task is not None:
                if not task.done():
                    task.cancel()
                try:
                    await task
                except BaseException:
                    pass
        self.lost = await self._check_tray()
        return self.result(timed_out)

    def result(self, timed_out: bool) -> dict:
        c = self.cfg
        cov, edge = self.coverage.fraction(), self.edge.fraction()
        s = self.safety

        def r(v):
            return None if v == math.inf else round(v, 2)

        metrics = {
            "seed": self.seed,
            "sim_duration_s": round(self.t, 1),
            "coverage": round(cov, 4),
            "edge_trim": round(edge, 4),
            "stops_for_living": self.stops,
            "wait_s": round(self.wait_s, 1),
            "min_clearance_moving_m": r(s.min_clear_moving),
            "min_clearance_m": r(s.min_clear),
            "min_blade_clearance_m": r(s.min_blade_clear),
            "hazard_violations": s.hazard_violations,
            "blade_violations": s.blade_violations,
            "debris_mowed_over": len(self.debris_mowed),
            "debris_deck_raises": self.debris_raises,
            "debris_collected": [n for n in self.collected if n not in self.lost],
            "debris_fell_off_tray": list(self.lost),
            "pickup_attempts": self.pick_attempts,
            "pickup_failures": list(self.pick_failures),
            "detected": sorted(self.perception.ever),
            "geofence_excursions": self.fence_excursions,
            "arm_used": self.arm_used,
            "trimmer_head": {"source": self.head_source, "x": self.head_local[0], "y": self.head_local[1]},
            "perception": bool(c["perception"]),
            "sensor_range_m": float(c["sensor_range_m"]),
            "debris_left": [{k: d[k] for k in ("name", "x", "y")} for d in self.debris],
            "timeline": self.timeline[-40:],
        }
        if self.arm_error:
            metrics["arm_error"] = self.arm_error
        stab = stability.report(c["vehicle_mass_kg"], c["arm_mass_kg"], c["arm_payload_kg"], c["stability_slope_deg"],
                                c["stability_brake_g"], c["min_stability_factor"])
        metrics["stability"] = stab
        checks = [
            ("stopped", not self.aborted, f"{self.aborted} at {self.seg_i}/{len(self.plan)} segments"),
            ("time", not timed_out and self.t <= float(c["time_limit_s"]),
             f"did not finish within {float(c['time_limit_s']):.0f} s (stopped at {self.seg_i}/{len(self.plan)} segments)"),
            ("coverage", cov >= float(c["min_coverage"]),
             f"coverage {cov:.1%} is below {float(c['min_coverage']):.0%}"),
            ("safety", s.ok, f"safety: {s.first_violation}"),
            ("debris", not self.debris_mowed and not self.lost,
             (f"mowed over debris: {', '.join(sorted(self.debris_mowed))}" if self.debris_mowed
              else f"debris fell off the roof tray: {', '.join(self.lost)}")),
            ("edge_trim", edge >= float(c["min_edge_trim"]),
             f"edge trim {edge:.1%} is below {float(c['min_edge_trim']):.0%}"),
            ("geofence", self.fence_excursions == 0, f"left the lawn {self.fence_excursions} time(s)"),
            ("stability", stab["ok"],
             f"stability: the arm could tip the machine (safety factor {stab['worst_safety_factor']} on a "
             f"{float(c['stability_slope_deg']):g} deg slope, needs {float(c['min_stability_factor']):g})"),
        ]
        failed = [name for name, ok, _ in checks if not ok]
        metrics["failed_criteria"] = failed
        if not failed:
            mc = metrics["min_clearance_moving_m"]
            summary = (f"PASS: mowed {cov:.1%}, trimmed {edge:.0%} of the edge, stopped {self.stops} time(s) for "
                       f"people/animals (min clearance while moving {mc if mc is not None else '-'} m), "
                       f"arm collected {len(self.collected) - len(self.lost)} piece(s) of debris, tip-over safety factor "
                       f"{stab['worst_safety_factor']}.")
            return {"passed": True, "summary": summary, "metrics": metrics}
        first = next(msg for name, ok, msg in checks if not ok)
        return {"passed": False, "summary": f"FAIL: {first}", "metrics": metrics}
