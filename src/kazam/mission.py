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
    async park_props(moves)             optional: put props back at their configured poses in ONE call; moves is
                                        [(name, [x, y, z], yaw_rad)], the poses being those configured ones
    clamps: int                         optional: how many roof-tray pads there are (0 without)
    async clamp(i) -> bool              optional: pad i takes hold of the piece lying on tray slot i
    async unclamp(i)                    optional: pad i lets go
"""

import asyncio
import math
import random
import sys
from typing import Callable, Dict, List, Optional

from . import geometry as G
from . import stability
from .actors import plan_actors, positions as actor_positions
from .coverage import Coverage, EdgeTrim
from .safety import Perception, SafetyMonitor
from .scene import (ACTORS, ARM_MOUNT, BODY_HALF_W, BODY_X, DEBRIS, DEBRIS_PARK, DEBRIS_STRIPES, DECK_HALF_W, DECK_X,
                    EDGE_Y, LAWN, MARK_HIDE_Z, MARKS, STRIPE_PITCH, STRIPE_X, STRIPE_Y, TRAY, TRIM_BASE_Y, TRIM_RADIUS,
                    TRIM_TOOL)

try:  # the estate scene: USD props, grass tiles, the ball. Optional, so the older scene keeps working.
    from . import estate as E
except Exception:  # pragma: no cover - depends on what else is in the tree
    E = None
try:
    from .grass import GrassField
except Exception:  # pragma: no cover
    GrassField = None
try:  # joint waypoints that keep a held object clear of the body
    from . import armposes as AP
except Exception:  # pragma: no cover
    AP = None
try:  # the soccer ball, the forward corridor and the sidestep that brings the tool to an object
    from . import hazard as H
except Exception:  # pragma: no cover
    H = None
try:  # roof-tray slots, the drive to the woods and the unload there
    from . import relocate as R
except Exception:  # pragma: no cover
    R = None


def _estate(name: str, default=None):
    """A name from kazam.estate, or the default when the module or the name is missing."""
    return getattr(E, name, default) if E is not None else default


def _estate_entry(table: str, name: str) -> Optional[dict]:
    """estate.<table>[name] whether the table is a dict keyed by name or a list of dicts with a "name"."""
    t = _estate(table)
    if isinstance(t, dict):
        e = t.get(name)
        return e if isinstance(e, dict) else None
    if isinstance(t, (list, tuple)):
        return next((e for e in t if isinstance(e, dict) and e.get("name") == name), None)
    return None


def prop_rest_z(name: str, size=None) -> float:
    """z to give a prop's origin so that it rests on the ground. USD props say so themselves (a loose object
    gets 1 cm of air, a living thing has its origin at its feet); the older boxes have theirs at the centre."""
    for table, air in (("OBJECT", 0.01), ("ACTORS_USD", 0.0)):
        e = _estate_entry(table, name)
        if e is not None and e.get("rest_z") is not None:
            try:
                return float(e["rest_z"]) + air
            except (TypeError, ValueError):
                pass
    return (float(size[2]) / 2 + 0.01) if size else 0.01


def make_grass(cfg: Optional[dict] = None):
    """A GrassField for the settings, or None when kazam.grass is not there or cannot build its tiles."""
    if GrassField is None:
        return None
    try:
        field = GrassField()
    except Exception:
        return None
    _set_regrow(field, cfg or DEFAULTS)
    return field


def _set_regrow(field, cfg: dict) -> None:
    try:
        field.regrow_s = float(cfg.get("regrow_s", DEFAULTS["regrow_s"]))
    except (TypeError, ValueError):
        pass


async def send_grass(sim, moves, together: bool = True) -> Optional[str]:
    """Send tile moves. Returns None, or the first failure as text; never raises one.

    together: all at once (asyncio.gather), for a reset, when nothing else is talking to the simulator. During a
    run they go one after the other instead: the simulator applies one prop move per rendered frame and holds
    every other call up meanwhile, so a burst of moves would stall the driving for the whole burst."""
    if not moves:
        return None
    if together:
        res = await asyncio.gather(*(sim.set_prop(n, pos, G.yaw_quat(yaw)) for n, pos, yaw in moves),
                                   return_exceptions=True)
    else:
        res = []
        for n, pos, yaw in moves:
            try:
                res.append(await sim.set_prop(n, pos, G.yaw_quat(yaw)))
            except Exception as e:
                res.append(e)
                break
    for (n, _pos, _yaw), r in zip(moves, res):
        if isinstance(r, asyncio.CancelledError):
            raise r
        if isinstance(r, BaseException):
            return f"{n}: {type(r).__name__}: {r}"
    return None


async def flush_grass(sim, field, chunk: int = 16, limit: int = 100000, park: bool = False) -> dict:
    """Send every pending tile move, `chunk` at a time. Stops at the first failure (a scene without tiles).

    park: every pending move raises a tile to full height, which is the pose it has in the machine config (a
    reset). A simulator with park_props then takes them all in one call instead of one frame per tile."""
    sent = 0
    batch = hasattr(sim, "park_props") and park
    while sent < limit:
        moves = field.pending(min(1000 if batch else chunk, limit - sent))
        if not moves:
            break
        err = None
        if batch:
            try:
                await sim.park_props(moves)
            except Exception:
                batch = False                    # one by one instead
                err = await send_grass(sim, moves)
        else:
            err = await send_grass(sim, moves)
        if err:
            resync_grass(field)                  # part of the batch never went out: put every tile back next reset
            return {"sent": sent, "error": err}
        sent += len(moves)
    return {"sent": sent}


def resync_grass(field) -> None:
    """The field marks a tile move as sent before it is sent. After a batch that failed or was cancelled it may
    believe a tile stands where it does not, so have it queue every tile again (the next reset moves them all)."""
    resend = getattr(field, "resend_all", None)
    if callable(resend):
        try:
            resend()
        except Exception:
            pass


RETRY_WINDOW_S = 60.0          # after an Isaac restart the first calls time out while shaders compile
RETRY_PAUSE_S = 3.0


def timeout_like(e: BaseException) -> bool:
    """A call that ran out of time (the simulator is busy), as opposed to one that was refused."""
    if isinstance(e, (TimeoutError, asyncio.TimeoutError)):
        return True
    text = f"{type(e).__name__} {e}".lower()
    return any(s in text for s in ("deadline", "timed out", "timeout"))


async def patient(sim, deadline: float, fn, *args):
    """await fn(*args), trying again every RETRY_PAUSE_S on a timeout-like error until the wall-clock deadline
    (sim.now()); any other error, or one after the deadline, raises at once."""
    while True:
        try:
            return await fn(*args)
        except Exception as e:
            if not timeout_like(e) or sim.now() + RETRY_PAUSE_S > deadline:
                raise
        await sim.sleep(RETRY_PAUSE_S)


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
    # A full run (mowing, the ball, the trip to the woods) takes 240 s in the fake world at its own tick, and up
    # to 268 s at the 0.3 to 0.4 s tick the live simulator allows (one call per rendered frame). 25 % over that.
    "time_limit_s": 340.0,
    "settle_s": 1.0,
    # UR20 joint angles in degrees, verified on the live machine. In the trim / pick pose the tool tip is at
    # TRIM_TOOL beside the body, 0.12 m above the ground; hover is the same spot 0.45 m up; drop is over the roof.
    "trim_joints_deg": [76.3, 28.9, 42.7, 18.4, 90.0, -23.7],
    "hover_joints_deg": [76.3, 4.0, 76.1, 9.9, 90.0, -23.7],
    "drop_joints_deg": [-50.5, -69.4, 111.6, 47.8, 90.0, -25.5],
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
    # Tall grass: tile props that sink when cut and rise again over regrow_s seconds (see grass.py).
    "grass": True,
    "regrow_s": float(_estate("REGROW_S") or 300.0),
    "grass_moves_per_tick": 6,
    # The soccer ball that rolls in front of the mower on stripe 1, and the emergency stop it sets off.
    "ball": True,
    "estop_range_m": 4.0,          # an object this close ahead of the bumper, in the mower's path, stops it
    "estop_decel_mps2": 8.0,       # how hard it brakes then (brake_mps2 is the everyday stop)
    "estop_settle_s": 1.0,         # it stands this long before the arm starts on the object
    "ball_tool_lateral_m": 1.36,   # the mower pulls up with the object this far to the right of its centre line
    "aside_lateral_m": 1.45,       # and sets it down this far to the right, on the side it has already mowed
    # Sticks and stones go to separate slots on the roof and are unloaded at the woods after mowing.
    "relocate": True,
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
    "time_limit_s": "Time limit (default 340). A small value proves the run fails on time.",
    "mow_mps": "Mowing speed (default 1.2 m/s).",
    "stop_radius_m": "Stop when a living thing is this close to the body (default 2.4).",
    "resume_radius_m": "Resume when all are beyond this (default 3.0).",
    "grass": "false: leave the tall-grass tiles alone (they are only for the eye; coverage is graded the same).",
    "regrow_s": "Seconds for cut grass to grow back to full height (default %g). 30 shows it growing back "
                "during the run." % DEFAULTS["regrow_s"],
    "ball": "false: no soccer ball rolls in front of the mower on stripe 1 (no emergency stop).",
    "estop_range_m": "An object this far ahead of the bumper triggers the emergency stop (default 4.0). 0.1 is "
                     "too late to stop: proves the test fails on hazard.",
    "relocate": "false: collected sticks and stones stay on the roof tray instead of being unloaded at the woods.",
}

MOVE_THRESHOLD_MPS = 0.15
OBJECT_TOUCH_M = 0.05          # the body closer than this to a loose object while moving counts as hitting it
# The suction tool takes hold of a prop whose top is between 2 mm above and 0.13 m below its tip (the simulator's
# weld test). Stopping the tip this far above the top sits in the middle of that window, so a few centimetres
# of error in either direction still grab, and the cup never presses on the thing (which would shove a ball away).
GRIP_GAP_M = 0.06
MAX_CLEAR_ATTEMPTS = 3         # how often the arm will move the same object out of the way
STALL_S = 60.0                 # wall-clock seconds without the simulated clock moving on that end a run
FENCE_MAX_Y = LAWN["position"][1] + LAWN["scale"][1] / 2 + 0.3
FENCE_X = (-3.3, 16.8)


def place_debris(seed: int, enabled: bool = True) -> List[dict]:
    """Seeded debris spots. Item i lies beside stripe DEBRIS_STRIPES[i % 2], x in [3, 10], on the line the arm's
    tool runs along (TRIM_TOOL[1] to the mower's right), which is a wheel track of the next stripe."""
    rng = random.Random(seed * 104729 + 3)
    out: List[dict] = []
    for i, d in enumerate(DEBRIS):
        usd = _estate_entry("OBJECT", d["name"]) or {}
        size = usd.get("size") or d["size"]                  # the USD prop's own size when the estate has one
        r, z = max(size[:2]) / 2, prop_rest_z(d["name"], size)
        if not enabled:
            x, y = usd.get("park") or DEBRIS_PARK[i % len(DEBRIS_PARK)]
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
                    "half_len": (max(size[:2]) - min(size[:2])) / 2, "rad": min(size[:2]) / 2})
    return out


async def reset_scene(sim, seed: int, cfg: Optional[dict] = None, grass=None) -> dict:
    """Stop, reset the world, wait, then place the debris, stand the living things at their waiting spots and
    raise the grass. `grass` is the GrassField that knows which tiles are down (the service keeps one across
    runs); without one a new field is made, which takes every tile to be at full height already."""
    cfg = {**DEFAULTS, **(cfg or {})}
    deadline = sim.now() + RETRY_WINDOW_S
    await sim.stop()
    await patient(sim, deadline, sim.world_reset)
    await sim.sleep(float(cfg["settle_s"]))
    debris = place_debris(seed, bool(cfg["debris"]))
    for d in debris:
        await patient(sim, deadline, sim.set_prop, d["name"], [d["x"], d["y"], d["z"]], G.yaw_quat(d["yaw"]))
    field = grass
    if field is None and cfg["grass"]:
        field = make_grass(cfg)
    info = {"seed": seed, "debris": debris, "grass": field}
    if field is not None:
        _set_regrow(field, cfg)
        field.reset()
        sent = await flush_grass(sim, field, park=True)
        info["grass_reset"] = sent
    if field is None or not cfg["grass"]:
        for m in MARKS:  # hide the stripe markers of the older scene; a scene without them is fine
            try:
                await sim.set_prop(m["name"], [m["position"][0], m["position"][1], MARK_HIDE_Z], G.yaw_quat(0.0))
            except Exception:
                break
    waits = {p.name: p for p in (plan_actors(seed) if cfg["actors"] else [])}
    for a in ACTORS:
        plan = waits.get(a["name"])
        x, y = plan.wait if plan else a["park"]
        yaw = plan.nominal(0.0)[2] if plan else 0.0
        await patient(sim, deadline, sim.set_prop, a["name"], [x, y, prop_rest_z(a["name"], a["size"])],
                      G.yaw_quat(yaw))
    ball = make_ball(seed, cfg)
    if ball is not None:           # the ball waits off the lawn; a scene without one simply has no ball hazard
        try:
            await patient(sim, deadline, sim.set_prop, ball.name, [ball.park[0], ball.park[1], ball.radius],
                          G.yaw_quat(0.0))
            info["ball"] = True
        except Exception:
            info["ball"] = False
    return info


def make_ball(seed: int, cfg: Optional[dict] = None):
    """The seeded ball event (hazard.BallHazard), or None without kazam.hazard."""
    if H is None:
        return None
    try:
        return H.BallHazard(int(seed), enabled=bool((cfg or DEFAULTS).get("ball", True)))
    except Exception:
        return None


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
        self._arm_seg = None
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
        # Tall grass (visual only; coverage is graded on the grid above). The field comes with the scene, so the
        # one the service keeps knows which tiles are down; a mission without one makes its own.
        self.grass = None
        if c["grass"]:
            self.grass = self.scene.get("grass") or make_grass(c)
            if self.grass is not None:
                _set_regrow(self.grass, c)
        self.grass_error: Optional[str] = None
        self._grass_task: Optional[asyncio.Task] = None
        self._grass_cut_at = None      # the pose of the last deck cut sent to the field
        self._grass_tail = None        # a later deck pose not yet sent (flushed when the deck stops cutting)
        self._grass_disc_at = None
        self._slow_tick = False
        # The ball hazard and the emergency stop. hz is the loose object as the grader knows it (true position);
        # estop is the emergency in progress: braking -> standing -> clearing (the arm moves it) or failed.
        self.ball = make_ball(self.seed, c) if (c["ball"] and self.scene.get("ball") is not False) else None
        self.hz: Optional[dict] = None
        if self.ball is not None:
            rad = float(self.ball.radius)
            self.hz = {"name": self.ball.name, "r": rad, "top": 2 * rad, "xy": None, "state": "parked",
                       "cleared": False, "attempts": 0}
        self.estop: Optional[dict] = None
        self.emergency_stops = 0
        self.estop_gap_m: Optional[float] = None
        self.estop_distance_m: Optional[float] = None
        self.objects_cleared: List[str] = []
        self.struck: List[str] = []
        self.strike: Optional[str] = None
        self.min_object_gap = math.inf
        self.hazard_fail: Optional[str] = None
        self._end: Optional[str] = None
        self._sightings: Dict[str, tuple] = {}
        # Relocation: where each collected piece lies on the roof, and what became of it.
        self.tray = None
        if R is not None:
            try:
                self.tray = R.TraySlots()
            except Exception:
                self.tray = None
        self.clamped: Dict[str, int] = {}
        self._loose_on_tray: Dict[str, tuple] = {}
        self.relocated: List[str] = []
        self.misplaced: List[str] = []
        self.on_tray: List[str] = []
        self._parked = False             # the arm rests raised over the roof instead of folded (a loaded tray)
        self._unloaded: List[str] = []
        self._woods_planned = False
        self.ball_final: Optional[list] = None
        self._wall0: Optional[float] = None
        self._wall_s: Optional[float] = None   # wall-clock length of the run loop
        self._sim_clock = False                # the simulator reports its own clock (sim_time_s)

    # ---- status ----

    def progress(self) -> dict:
        out = {"segment": self.seg_i, "segments": len(self.plan), "t_s": round(self.t, 1),
               "coverage": round(self.coverage.fraction(), 3), "edge_trim": round(self.edge.fraction(), 3),
               "stops": self.stops, "blades_on": self.blades_on, "trimmer_on": self.trimmer_on,
               "pose": [round(self.pose[0], 2), round(self.pose[1], 2), round(math.degrees(self.pose[2]), 1)]}
        g = self._grass_stats()
        if g:
            out["grass_cut"] = round(g.get("tiles_cut_ever", 0) / max(1, g.get("tiles_total", 1)), 3)
            out["grass_mean_height"] = g.get("mean_height")
        out["hazard"] = self.hazard_phase()
        out["emergency_stops"] = self.emergency_stops
        return out

    def hazard_phase(self) -> str:
        """Where the ball episode stands, in a word or two."""
        hz = self.hz
        if hz is None:
            return "no ball"
        if self.estop is not None:
            return {"braking": "emergency stop: braking", "standing": "emergency stop: standing",
                    "clearing": "arm is moving " + hz["name"], "failed": "could not clear " + hz["name"]}.get(
                        self.estop.get("state"), "emergency stop")
        if hz["cleared"]:
            return hz["name"] + " cleared"
        return {"parked": "waiting", "rolling": hz["name"] + " rolling in", "resting": hz["name"] + " on the lawn",
                "held": hz["name"] + " on the tool", "placed": hz["name"] + " set aside"}.get(hz["state"], hz["state"])

    def _grass_stats(self) -> dict:
        if self.grass is None:
            return {}
        try:
            return dict(self.grass.stats())
        except Exception:
            return {}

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

    def _grass_deck(self, p) -> None:
        """Cut the tiles under the deck: the same pose samples as the coverage grid, one in every 0.2 m."""
        last = self._grass_cut_at
        if last is not None and math.hypot(p[0] - last[0], p[1] - last[1]) < 0.2 and abs(G.wrap(p[2] - last[2])) < 0.1:
            self._grass_tail = p
            return
        self._grass_cut_at, self._grass_tail = p, None
        self.grass.cut_rect(p, DECK_X, DECK_HALF_W, self.t)

    def _grass_head(self, hx: float, hy: float) -> None:
        last = self._grass_disc_at
        if last is not None and math.hypot(hx - last[0], hy - last[1]) < 0.1:
            return
        self._grass_disc_at = (hx, hy)
        self.grass.cut_disc(hx, hy, TRIM_RADIUS, self.t)

    def _grade_interval(self, a, b, deck_on: bool, trim_on: bool) -> None:
        if self.grass is not None and not deck_on:
            if self._grass_tail is not None:     # the last stretch the deck cut before it stopped cutting
                tail, self._grass_tail = self._grass_tail, None
                self._guard_grass(self.grass.cut_rect, tail, DECK_X, DECK_HALF_W, self.t)
            self._grass_cut_at = None
        if not (deck_on or trim_on or self.debris):
            return
        for p in G.sweep(a, b, 0.05):
            if deck_on:
                self.coverage.mark_rect(p, DECK_X, DECK_HALF_W)
                if self.grass is not None:
                    self._guard_grass(self._grass_deck, p)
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
                if self.grass is not None:
                    self._guard_grass(self._grass_head, hx, hy)

    # ---- the grass visuals: never allowed to end or slow a run ----

    def _grass_off(self, why: str) -> None:
        """Stop touching the tiles for the rest of the run; say so once."""
        if self.grass_error is None:
            self.grass_error = why
            self._log(f"grass visuals off: {why}")
            resync_grass(self.grass)             # what was marked sent may not have gone out

    def _guard_grass(self, fn, *args) -> None:
        if self.grass_error is not None:
            return
        try:
            fn(*args)
        except Exception as e:
            self._grass_off(f"{type(e).__name__}: {e}")

    def _reap_grass(self) -> None:
        task, self._grass_task = self._grass_task, None
        if task is None:
            return
        try:
            err = task.result()
        except BaseException as e:
            err = f"{type(e).__name__}: {e}"
        if err:
            self._grass_off(err)

    def _pump_grass(self) -> None:
        """Every tick: let the cut tiles grow, then send the most urgent tile moves. They go out in a task of
        their own, one batch at a time and one move after the other, so a slow simulator delays the grass and
        not the driving; while the simulator is not keeping up with the tick, one move a tick."""
        if self.grass is None or self.grass_error is not None:
            return
        if self._grass_task is not None:
            if not self._grass_task.done():
                return
            self._reap_grass()
            if self.grass_error is not None:
                return
        try:
            self.grass.grow(self.t)
            n = max(1, int(_num(self.cfg["grass_moves_per_tick"], 6)))
            moves = self.grass.pending(1 if self._slow_tick else n)
        except Exception as e:
            self._grass_off(f"{type(e).__name__}: {e}")
            return
        if moves:
            self._grass_task = asyncio.ensure_future(send_grass(self.sim, moves, together=False))

    async def _finish_grass(self) -> None:
        """At the end of a run: wait for the batch in flight, then send what the last ticks left over."""
        task = self._grass_task
        if task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=5.0)
            except BaseException:
                task.cancel()
                resync_grass(self.grass)         # the batch in flight was given up part way
            if task.done():
                self._reap_grass()
            self._grass_task = None
        if self.grass is None or self.grass_error is not None:
            return
        try:
            if self._grass_tail is not None:
                tail, self._grass_tail = self._grass_tail, None
                self.grass.cut_rect(tail, DECK_X, DECK_HALF_W, self.t)
            self.grass.grow(self.t)
            sent = await flush_grass(self.sim, self.grass, 16, 32)
            if sent.get("error"):
                self._grass_off(sent["error"])
        except Exception as e:
            self._grass_off(f"{type(e).__name__}: {e}")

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
        if pose_name == "stow" and self._tray_loaded():      # never fold onto a loaded tray: rest raised
            for q in self._stow_path(False):
                await self.sim.move_arm(q)
            self.arm_used = True
            return
        await self._leave_rest()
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

    def _tray_slot(self, name: str):
        """Where on the roof (base axes) a collected piece goes: its own slot when pieces are unloaded later,
        else the one spot behind the arm."""
        if self.tray is not None:
            try:
                slot = self.tray.next_slot(name)
                return (float(slot[0]), float(slot[1]))
            except Exception as e:
                self._log(f"no free tray slot for {name} ({e}); using the middle of the tray")
        return (TRAY[0], TRAY[1])

    def _pad(self, slot) -> Optional[int]:
        """The roof pad under a tray slot, if this machine has one there."""
        n = int(getattr(self.sim, "clamps", 0) or 0)
        if self.tray is None or n <= 0:
            return None
        for i, xy in enumerate(self.tray.slots[:n]):
            if math.hypot(xy[0] - slot[0], xy[1] - slot[1]) < 0.02:
                return i
        return None

    async def _clamp(self, name: str, slot, quiet: bool = False) -> None:
        """Have the slot's vacuum pad hold the piece, so it does not creep off the roof as the mower drives.
        A pad that did not take hold is tried again whenever the arm has finished its next job."""
        i = self._pad(slot)
        if i is None:
            return
        try:
            if await self.sim.clamp(i):
                self.clamped[name] = i
                self._loose_on_tray.pop(name, None)
                self._log(f"tray pad {i + 1} holds {name}")
                return
            if not quiet:
                self._log(f"tray pad {i + 1} did not take hold of {name}")
        except Exception as e:
            if not quiet:
                self._log(f"tray pad {i + 1}: {type(e).__name__}: {e}")
        self._loose_on_tray[name] = slot

    async def _retry_pads(self) -> None:
        for name, slot in list(self._loose_on_tray.items()):
            await self._clamp(name, slot, quiet=True)

    async def _unclamp(self, name: str) -> None:
        i = self.clamped.pop(name, None)
        if i is None:
            return
        try:
            await self.sim.unclamp(i)
        except Exception as e:
            self._log(f"tray pad {i + 1} would not let go of {name}: {type(e).__name__}: {e}")

    def _pick_joints(self, d: dict) -> List[float]:
        """The pose that takes a piece off the ground: the verified trim / pick pose (tip 0.12 m up), or higher
        for a piece so tall that the tip would be less than GRIP_GAP_M above its top."""
        trim = [float(j) for j in self.cfg["trim_joints_deg"]]
        top = (_estate_entry("OBJECT", d["name"]) or {}).get("top_z")
        if AP is None or top is None:
            return trim
        try:
            z = float(top) + GRIP_GAP_M
            if z > AP.tip_from_joints(trim)[2] + 0.005:
                return [float(j) for j in AP.side_pick(z, TRIM_TOOL[1], TRIM_TOOL[0])]
        except Exception:
            pass
        return trim

    def _held_height(self, d: dict) -> float:
        """How far a held piece hangs below the tool tip: it was lying on the ground when the tool took it, so
        as far as the tip was above the ground then (the pick pose)."""
        if AP is not None:
            try:
                return max(0.05, float(AP.tip_from_joints(self._pick_joints(d))[2]))
            except Exception:
                pass
        return 0.12

    def _tray_path(self, slot, d: dict) -> List[List[float]]:
        """From the hover pose beside the body, holding something, to the drop pose over a roof slot: straight up
        beside the body until the tool is above the roof, across at that height, then down. (Swinging straight
        from the hover pose drags the held piece through the side of the body: seen on the live machine.)"""
        if AP is not None:
            try:
                return AP.tray_drop_path(slot, self._held_height(d), from_xy=(TRIM_TOOL[0], TRIM_TOOL[1]))
            except Exception as e:
                self._log(f"no lifted path to the tray ({type(e).__name__}: {e}); using the drop pose")
        return [[float(j) for j in self.cfg["drop_joints_deg"]]]

    def _tray_loaded(self) -> bool:
        """A collected piece lies on the roof tray (or has a slot there)."""
        return bool(self.clamped or self._loose_on_tray or (self.tray is not None and self.tray.items()))

    def _stow_path(self, over_roof: bool, slot=None) -> List[List[float]]:
        """Back to where the arm rests; from a low pose over the roof, straight up first.

        With nothing on the tray the arm folds flat (the stow pose). Folding sweeps the wrist a hand's width over
        the tray, and against a piece that a roof pad holds the arm jams: on the live machine it timed out after
        30 s and knocked the stick off. So while the tray is loaded the arm rests raised instead, tool down, 0.3 m
        above the roof, and every move to or from there stays at that height."""
        stow = [float(j) for j in self.cfg["stow_joints_deg"]]
        if AP is not None and self._tray_loaded():
            try:
                park = [float(j) for j in AP.roof_transit()]
                first = AP.roof_transit(slot or (TRAY[0], TRAY[1])) if over_roof else AP.side_transit()
                self._parked = True
                return [[float(j) for j in first], park]
            except Exception:
                pass
        self._parked = False
        if over_roof and AP is not None:
            try:
                return [AP.roof_transit(slot or (TRAY[0], TRAY[1])), stow]
            except Exception:
                pass
        return [stow]

    async def _leave_rest(self) -> None:
        """From the raised rest pose, out beside the body at the same height before anything comes down."""
        if self._parked and AP is not None:
            self._parked = False
            await self.sim.move_arm([float(j) for j in AP.side_transit()])

    async def _let_go(self, d: dict) -> None:
        """Something went wrong while the tool held a piece: release it before anything else, so it does not stay
        welded to the tool and jam every later move, then note where it fell."""
        try:
            await self.sim.release()
            self._log(f"let go of {d['name']}")
        except Exception as e:
            self._log(f"could not release {d['name']}: {type(e).__name__}: {e}")
        try:
            await self.sim.sleep(0.6)
            px, py, pz = await self.sim.get_prop(d["name"])
            if pz < 0.8:                                     # on the ground: avoid it and grade it where it lies
                d["x"], d["y"], d["half_len"], d["rad"] = px, py, 0.0, d["r"]
        except Exception as e:
            self._log(f"could not find {d['name']} after letting go: {type(e).__name__}: {e}")

    async def _pickup(self, d: dict) -> None:
        """Lift one piece of debris into the roof tray. The base is already stopped."""
        c = self.cfg
        name = d["name"]
        ok, pan, holding, over_roof = False, 0.0, False, False
        slot = self._tray_slot(name)
        try:
            d["picking"] = True
            self.pick_attempts += 1
            x, y, yaw, _ = await self.sim.read_pose()
            lx, _ly = G.to_local((x, y, yaw), d["x"], d["y"])
            # The base stops within a few centimetres; the shoulder pan takes up what is left along the stripe.
            radial = abs(TRIM_TOOL[1] - ARM_MOUNT[1])
            pan = float(c["pan_sign"]) * math.degrees(math.asin(G.clamp((lx - TRIM_TOOL[0]) / radial, -0.35, 0.35)))
            hover = [float(j) for j in c["hover_joints_deg"]]
            pick = self._pick_joints(d)
            hover[0] += pan
            pick[0] += pan
            self.trim_ready = False
            await self._leave_rest()
            await self.sim.move_arm(hover)
            await self.sim.move_arm(pick)
            holding = bool(await self.sim.grab())
            await self.sim.move_arm(hover)
            if holding:
                for q in self._tray_path(slot, d):
                    over_roof = AP is None or AP.in_footprint(*AP.tip_from_joints(q)[:2])
                    await self.sim.move_arm(q)
                await self.sim.release()
                holding = False
                await self.sim.sleep(0.6)
                px, py, pz = await self.sim.get_prop(name)
                ok = pz > 0.8                                # it is on the roof, not back on the lawn
                if not ok:                                   # it fell: avoid it and grade it where it lies now
                    d["x"], d["y"], d["half_len"], d["rad"] = px, py, 0.0, d["r"]
                else:
                    await self._retry_pads()
                    await self._clamp(name, slot)
        finally:
            self.arm_used = True
            try:
                if holding:
                    await self._let_go(d)
                for q in self._stow_path(over_roof, slot):
                    await self.sim.move_arm(q)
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

    async def _tray_ledger(self) -> None:
        """Where every collected piece is now: still on the roof, in the woods, or lost (it slid off the roof, or
        was set down outside the woods). A piece once lost stays lost."""
        if not self.collected or not hasattr(self.sim, "get_prop"):
            return
        self.on_tray = []
        for name in self.collected:
            if name in self.lost or name in self.relocated:
                continue
            try:
                x, y, z = await self.sim.get_prop(name)
            except Exception as e:
                self._log(f"could not check {name} in the tray: {type(e).__name__}: {e}")
                continue
            if z >= 0.8:
                self.on_tray.append(name)
            elif name in self.misplaced:
                self.lost.append(name)
            elif R is not None and name in self._unloaded and R.in_woods(x, y):
                self.relocated.append(name)
            else:
                self.lost.append(name)
                self._log(f"{name} fell off the roof tray")

    # ---- the plan: segments can be put in front of the current one, and added at the end ----

    def insert_segments(self, segs: List[dict]) -> None:
        """Put segments in front of the current one; it carries on where it stopped once they are done."""
        self.plan[self.seg_i:self.seg_i] = list(segs)

    async def _arm_path(self, path) -> None:
        for q in path:
            await self.sim.move_arm([float(j) for j in q])
        self.arm_used = True

    # ---- the soccer ball and the emergency stop ----

    async def _tick_ball(self, pose, seg: dict) -> None:
        """The ball is kicked when the mower comes along its stripe, teleported along its roll every tick, and
        left to the physics once it lies still (it is a loose rigid body)."""
        hz, b = self.hz, self.ball
        if hz is None or b is None:
            return
        if hz["state"] == "parked":
            stripe = seg.get("stripe") if seg.get("tool") == "deck" else None
            if not b.maybe_kick(self.t, pose, stripe, self.speed):
                return
            hz["state"] = "rolling"
            self._log(f"{b.name} rolls onto the lawn toward ({b.rest_xy[0]:.1f}, {b.rest_xy[1]:.1f})")
        if hz["state"] == "placed" and seg.get("tool") == "deck" and self.t - hz.get("looked", -1e9) >= 5.0:
            hz["looked"] = self.t                            # set aside, but loose: has it rolled since?
            try:
                px, py, _pz = await self.sim.get_prop(b.name)
                if math.hypot(px - hz["xy"][0], py - hz["xy"][1]) > 0.05:
                    self._log(f"{b.name} has moved to ({px:.2f}, {py:.2f})")
                    hz["xy"] = (px, py)
            except Exception:
                pass
        if hz["state"] != "rolling":
            return
        x, y, quat, moving = b.position(self.t)
        hz["xy"] = (x, y)
        try:
            await self.sim.set_prop(b.name, [x, y, b.radius], quat)
        except Exception as e:
            self._log(f"no {b.name} in this scene ({type(e).__name__}: {e}): the ball hazard is off")
            self.hz = None
            return
        if not moving:
            hz["state"] = "resting"
            self._log(f"{b.name} lies at ({x:.2f}, {y:.2f})")

    def _actor_stripe(self, seg: dict):
        """The stripe the living things take the mower to be on (it sets them off, see actors.py). While the ball
        on this stripe is still to be dealt with they wait: the child who crosses the same stripe steps out in
        front of the mower after it has cleared the ball, not during the half minute it stands there."""
        stripe = seg.get("stripe")
        hz, b = self.hz, self.ball
        if stripe is None or hz is None or b is None or stripe != getattr(b, "stripe", None):
            return stripe
        if hz["cleared"] or hz["name"] in self.struck or self.hazard_fail:
            return stripe
        return None

    def _hazard_things(self) -> Dict[str, tuple]:
        """The loose object where it truly is, for perception; nothing while it is parked or on the tool."""
        hz = self.hz
        if hz is None or hz["xy"] is None or hz["state"] not in ("rolling", "resting", "placed"):
            return {}
        return {hz["name"]: hz["xy"]}

    def _grade_hazard(self, a, b, deck_on: bool) -> None:
        """The true object against the body and the deck: coming within OBJECT_TOUCH_M of it while moving, or
        passing the running deck over it, fails the run."""
        hz = self.hz
        if hz is None or hz["xy"] is None or hz["state"] not in ("rolling", "resting", "placed"):
            return
        if math.hypot(b[0] - a[0], b[1] - a[1]) < 0.002 and abs(G.wrap(b[2] - a[2])) < 0.002:
            return                                           # standing still
        x, y = hz["xy"]
        for p in G.sweep(a, b, 0.05):
            gap = G.rect_dist(p, BODY_X, BODY_HALF_W, x, y) - hz["r"]
            self.min_object_gap = min(self.min_object_gap, gap)
            over = deck_on and G.rect_dist(p, DECK_X, DECK_HALF_W, x, y) < hz["r"]
            if (over or gap < OBJECT_TOUCH_M) and hz["name"] not in self.struck:
                self.struck.append(hz["name"])
                self.strike = (f"mowed over {hz['name']}" if over else
                               f"ran into {hz['name']} ({max(gap, 0.0):.2f} m from the body)") + f" at t={self.t:.1f}s"
                self._log(self.strike.upper())

    def _track(self, name: str, seen: Dict[str, tuple]):
        """Velocity of a detected object from its last two sightings: (vx, vy), zero when it was not seen before."""
        prev = self._sightings.get(name)
        if name not in seen:
            self._sightings.pop(name, None)
            return 0.0, 0.0
        x, y = seen[name]
        self._sightings[name] = (x, y, self.t)
        if prev is None or self.t - prev[2] <= 1e-6 or self.t - prev[2] > 1.0:
            return 0.0, 0.0
        dt = self.t - prev[2]
        return (x - prev[0]) / dt, (y - prev[1]) / dt

    def _estop_policy(self, pose, seen: Dict[str, tuple], seg: dict) -> bool:
        """Automatic emergency braking. True while it holds the base: blades off and a hard stop, from the tick
        a detected loose object lies in the path ahead, or is rolling into it, until the arm starts on it."""
        c = self.cfg
        hz, e = self.hz, self.estop
        if hz is None or H is None:
            return False
        name = hz["name"]
        vx, vy = self._track(name, seen)
        if e is None:
            if seg["kind"] != "drive" or seg.get("tool") != "deck" or name not in seen:
                return False
            x, y = seen[name]
            rng = float(c["estop_range_m"])
            margin = 0.03 if hz["cleared"] else 0.15
            inside, gap = H.in_corridor(pose, x, y, hz["r"], rng, margin=margin)
            rolling_in = False
            if not inside and math.hypot(vx, vy) > 0.2:      # where is it heading? look 1.5 s along its course
                for k in range(1, 7):
                    inside, gap = H.in_corridor(pose, x + vx * 0.25 * k, y + vy * 0.25 * k, hz["r"], rng, margin=margin)
                    if inside:
                        rolling_in = True
                        break
            if not inside:
                return False
            self.estop = {"name": name, "state": "braking", "t": self.t, "pose": pose, "xy": (x, y),
                          "still_since": self.t, "clear_since": None}
            self.emergency_stops += 1
            hz["cleared"] = False
            self._log(f"EMERGENCY STOP: {name} " + ("rolling into the path " if rolling_in else "")
                      + f"{max(gap, 0.0):.1f} m ahead")
            return True
        state = e["state"]
        if state == "clearing":
            return False
        if state == "failed":
            if self.t - e["t_fail"] >= 2.0 and self._end is None:
                self._end = self.hazard_fail or "the object ahead could not be cleared"
            return True
        if name in seen:
            if math.hypot(seen[name][0] - e["xy"][0], seen[name][1] - e["xy"][1]) > 0.01:
                e["still_since"] = self.t
            e["xy"] = seen[name]
        if state == "braking":
            if self.speed < 0.05 and abs(self.v_cmd) < 1e-3:
                e["state"], e["t_stand"] = "standing", self.t
                self.estop_distance_m = round(math.hypot(pose[0] - e["pose"][0], pose[1] - e["pose"][1]), 2)
                self._log(f"standing still {self.estop_distance_m:.2f} m after the trigger")
            return True
        # standing: wait until the object lies still. If it stopped in the path, send the arm; if it came to rest
        # clear of the path (or rolled on through), carry on.
        if self.t - e["still_since"] < 0.5 or self.t - e["t_stand"] < float(c["estop_settle_s"]):
            return True
        if H.in_corridor(pose, e["xy"][0], e["xy"][1], hz["r"], float(c["estop_range_m"]) + 2.0)[0]:
            self._plan_clear(pose, e)
            return True
        if e["clear_since"] is None:
            e["clear_since"] = self.t
        if self.t - e["clear_since"] >= 1.0:
            self._log(f"{name} came to rest clear of the path: carrying on")
            hz["cleared"] = True                             # nothing left to deal with: the living things go on
            self.estop = None
            return False
        return True

    def _hazard_failed(self, msg: str) -> None:
        """The object could not be cleared: say so, stand for two seconds, then end the run there rather than
        drive over it."""
        if self.hazard_fail is None:
            self.hazard_fail = msg
            self._log(msg)
        e = self.estop if self.estop is not None else {}
        e.update({"state": "failed", "t_fail": self.t})
        e.setdefault("name", self.hz["name"] if self.hz else "object")
        self.estop = e

    def _plan_clear(self, pose, e: dict) -> None:
        """Put the moves that clear the object in front of the paused stripe: turn so the object lies on the
        arm's side, drive up until it is under the tool point, pick it, reverse to where the mower stood, turn
        back, set it down on the mowed side, stow. Standing too close to turn without touching it, the mower
        first backs straight off and looks again."""
        hz = self.hz
        name = hz["name"]
        x, y = e["xy"]
        gap = H.in_corridor(pose, x, y, hz["r"], math.inf)[1]
        if self.estop_gap_m is None or not e.get("backed"):
            self.estop_gap_m = round(gap, 2)
        why, plan, tight = None, None, False
        if not (getattr(self.sim, "has_arm", False) and getattr(self.sim, "has_tool", False)):
            why = "the mower has no arm and tool to move it with"
        elif AP is None:
            why = "the arm's kinematics (kazam.armposes) are missing"
        elif hz["attempts"] >= MAX_CLEAR_ATTEMPTS:
            why = f"it was in the way again after {MAX_CLEAR_ATTEMPTS} tries"
        else:
            tool = (TRIM_TOOL[0], -abs(float(self.cfg["ball_tool_lateral_m"])))
            try:
                plan = H.sidestep_plan(pose, (x, y), tool_local=tool, r=hz["r"])
            except Exception as ex:
                plan = {"feasible": False, "reason": f"{type(ex).__name__}: {ex}"}
            if not plan.get("feasible"):
                why, tight = str(plan.get("reason", "no way to bring the tool to it")), True
            elif not (plan.get("swept_clear", True) and plan.get("spin_clear", True)):
                why = "the body would touch it on the way there (%.2f m)" % float(plan.get("min_clear_m", 0.0))
                tight = True
            elif float(plan.get("min_clear_m", 1.0)) < 2 * OBJECT_TOUCH_M and not e.get("backed"):
                why, tight = "too little room to turn beside it", True     # possible, but only just: back off first
        if why and tight and not e.get("backed") and gap > OBJECT_TOUCH_M:
            # too close to swing the arm side round: back straight off to about 1.6 m, then plan again
            e["backed"] = True
            back = G.clamp(1.6 - gap, 0.5, 3.0)
            a = (pose[0], pose[1])
            b = (a[0] - back * math.cos(pose[2]), a[1] - back * math.sin(pose[2]))

            async def look_again():
                e["state"], e["t_stand"] = "standing", self.t

            self._log(f"standing {gap:.2f} m short of {name}, too close to turn: backing off {back:.1f} m")
            self.insert_segments([
                {"kind": "drive", "a": a, "b": b, "tool": None, "tol": 0.05, "reverse": True,
                 "name": f"back off from {name}"},
                {"kind": "task", "run": look_again, "name": f"look at {name} again"}])
            e["state"] = "clearing"
            return
        if why:
            self._hazard_failed(f"could not clear {name} off the stripe: {why}")
            return
        hz["attempts"] += 1
        self._log(f"standing {gap:.2f} m short of {name}: the arm moves it (turn "
                  f"{math.degrees(plan['spin_by']):+.0f} deg, {plan['drive_m']:.2f} m forward)")
        a, b = tuple(plan["back_to"]), tuple(plan["drive_to"])
        segs = [{"kind": "spin", "yaw": plan["spin_yaw"], "name": f"turn the arm side to {name}"}]
        if plan["drive_m"] > 0.04:
            segs.append({"kind": "drive", "a": a, "b": b, "tool": None, "tol": 0.03,
                         "name": f"bring the tool over {name}"})
        segs.append({"kind": "task", "run": lambda: self._clear_pick(hz), "name": f"picking up {name}"})
        if plan["drive_m"] > 0.04:
            segs.append({"kind": "drive", "a": b, "b": a, "tool": None, "tol": 0.05, "reverse": True,
                         "name": "reverse to the stripe"})
        segs.append({"kind": "spin", "yaw": plan["resume_yaw"], "name": "face along the stripe again"})
        segs.append({"kind": "task", "run": lambda: self._clear_place(hz), "name": f"setting {name} aside"})
        self.insert_segments(segs)
        e["state"] = "clearing"

    async def _drop_object(self, hz: dict) -> None:
        """Let go of the object, wherever the tool is, and note where it ends up."""
        try:
            await self.sim.release()
        except Exception as ex:
            self._log(f"could not release {hz['name']}: {type(ex).__name__}: {ex}")
        try:
            await self.sim.sleep(0.6)
            px, py, _pz = await self.sim.get_prop(hz["name"])
            hz["xy"] = (px, py)
        except Exception as ex:
            self._log(f"could not find {hz['name']} after letting go: {type(ex).__name__}: {ex}")
        hz["state"] = "placed"

    async def _release_on_cancel(self, hz: dict) -> None:
        """The task is being cancelled with the object on the tool: let go at once (no waiting, no looking)."""
        try:
            await self.sim.release()
            self._log(f"let go of {hz['name']}")
        except Exception as ex:
            self._log(f"could not release {hz['name']}: {type(ex).__name__}: {ex}")
        hz["state"] = "placed"

    async def _clear_pick(self, hz: dict) -> None:
        """Take the object lying beside the mower: hover over it, come down to just above its top, grab, lift.
        If the tool does not take hold, look where the object is now and try again from a little higher, then
        from a little lower (the tool takes what is between 2 mm above and 0.13 m below its tip)."""
        name = hz["name"]
        holding = False
        try:
            x, y, yaw, _ = await self.sim.read_pose()
            pose = (x, y, yaw)

            async def locate():
                ox, oy = hz["xy"]
                try:                                         # where it really lies now (it may have rolled on)
                    ox, oy, _oz = await self.sim.get_prop(name)
                    hz["xy"] = (ox, oy)
                except Exception:
                    pass
                return G.to_local(pose, ox, oy)

            lx, ly = await locate()
            top = hz["top"]
            hover_z = max(AP.HOVER_HEIGHT, top + 0.11 + AP.HOVER_ABOVE_TOP)
            self.trim_ready = False
            await self._leave_rest()
            await self._arm_path([AP.side_pick(hover_z, ly, lx)])
            tries = (GRIP_GAP_M, 0.11, 0.02)
            for k, gap in enumerate(tries):
                if k:
                    nx, ny = await locate()
                    if math.hypot(nx - lx, ny - ly) > 0.02:  # the cup nudged it: line up over it again
                        lx, ly = nx, ny
                        await self._arm_path([AP.side_pick(hover_z, ly, lx)])
                await self._arm_path([AP.side_pick(top + gap, ly, lx)])
                holding = bool(await self.sim.grab())
                if holding:
                    hz["state"], hz["grip"] = "held", gap
                    break
            await self._arm_path([AP.side_pick(hover_z, ly, lx)])
            if not holding:
                raise RuntimeError(f"the tool did not take hold of it in {len(tries)} tries")
            self._log(f"lifted {name} ({lx:.2f} m ahead of the axle, {-ly:.2f} m to the right"
                      + (f", on try {k + 1})" if k else ")"))
        except asyncio.CancelledError:                       # stop or time limit: never leave it welded to the tool
            if holding or hz["state"] == "held":
                await self._release_on_cancel(hz)
            raise
        except Exception as ex:
            if holding:
                await self._drop_object(hz)
            try:
                await self._arm_path(self._stow_path(False))
            except Exception:
                pass
            self._hazard_failed(f"could not pick {name} up: {ex}")

    def _remaining_bands(self) -> List[tuple]:
        """The y bands the mower's body still has to drive along: this stripe and the later ones, then the
        edge-trim pass with the trimmer's strip."""
        rest = self.plan[self.seg_i:]
        stripes = [seg["stripe"] for seg in rest if "stripe" in seg]
        bands = [(STRIPE_Y[k] - BODY_HALF_W, STRIPE_Y[k] + BODY_HALF_W) for k in range(min(stripes), len(STRIPE_Y))] \
            if stripes else []
        if any(seg.get("tool") == "trimmer" for seg in rest):
            bands.append((min(EDGE_Y, TRIM_BASE_Y - BODY_HALF_W), TRIM_BASE_Y + BODY_HALF_W))
        return bands

    async def _clear_place(self, hz: dict) -> None:
        """Set the held object down beside the mower, as far out as the arm reaches: on a stripe driven toward
        -x that is the side already mowed. Then check it is clear of everything still to be mowed."""
        name = hz["name"]
        try:
            release = hz["top"] + float(hz.get("grip", GRIP_GAP_M)) + 0.02      # its bottom 2 cm above the grass
            forward = TRIM_TOOL[0]
            lateral = max(-abs(float(self.cfg["aside_lateral_m"])), AP.side_lateral_limit(release, forward, margin=0.06))
            path = AP.ground_place_path(release, lateral=lateral, forward=forward, via_transit=False)
            await self._arm_path(path[:2])
            await self._drop_object(hz)
            await self._arm_path(path[2:])
            await self._retry_pads()
        except asyncio.CancelledError:
            if hz["state"] == "held":
                await self._release_on_cancel(hz)
            raise
        except Exception as ex:
            if hz["state"] == "held":
                await self._drop_object(hz)
            self._log(f"arm error while setting {name} aside: {type(ex).__name__}: {ex}")
            self.arm_error = self.arm_error or f"{type(ex).__name__}: {ex}"
        try:
            await self._arm_path(self._stow_path(False))
        except Exception as ex:
            self.arm_error = self.arm_error or f"{type(ex).__name__}: {ex}"
        ox, oy = hz["xy"]
        if name in self.struck:
            self._hazard_failed(f"{name} was hit while it was being cleared")
        elif hz["state"] == "placed" and H.cleared((ox, oy), hz["r"], self._remaining_bands(), margin=0.05):
            hz["cleared"] = True
            if name not in self.objects_cleared:
                self.objects_cleared.append(name)
            self._log(f"{name} set aside at ({ox:.2f}, {oy:.2f}), clear of everything still to mow")
            self.estop = None
        else:
            self._hazard_failed(f"{name} ended up at ({ox:.2f}, {oy:.2f}), where the mower still has to pass")

    # ---- relocation: the pieces on the roof go to the woods after the mowing ----

    async def _plan_woods(self, pose) -> None:
        """Called once, when the mowing plan is done: if pieces lie on the roof, add the drive to the woods and
        the unloading to the plan."""
        if self._woods_planned:
            return
        self._woods_planned = True
        await self._tray_ledger()
        if not (self.cfg["relocate"] and R is not None and AP is not None and self.on_tray and self.can_pick()):
            return
        if self._end or self.aborted:
            return
        try:
            segs = list(R.woods_route(pose))
        except Exception as e:
            self._log(f"no route to the woods ({type(e).__name__}: {e}); the debris stays on the roof")
            return
        names = list(self.on_tray)
        segs.append({"kind": "task", "run": lambda: self._unload(names), "name": "unloading at the woods"})
        self.plan.extend(segs)
        self._log(f"taking {', '.join(names)} to the woods")

    async def _unload(self, names: List[str]) -> None:
        """At the woods: lift each piece off the roof, swing it out to the side at roof-clearing height, lower
        it onto the woods floor and check where it lies."""
        x, y, yaw, _ = await self.sim.read_pose()
        pose = (x, y, yaw)
        slots, thick = {}, {}
        for name in names:                                   # where each piece really lies on the roof now
            slot = self.tray.slot_of(name) if self.tray is not None else None
            usd = _estate_entry("OBJECT", name) or {}
            try:
                px, py, pz = await self.sim.get_prop(name)
                lx, ly = G.to_local(pose, px, py)
                if pz >= 0.8 and AP.in_footprint(lx, ly):
                    slot = (lx, ly)
                    if usd.get("top_z") is not None and usd.get("rest_z") is not None:
                        # its top above the roof plane, from where its origin really is; relocate stops the tip
                        # 3 cm above that, so the rest of GRIP_GAP_M is added here
                        top = pz + float(usd["top_z"]) - float(usd["rest_z"]) - TRAY[2]
                        thick[name] = G.clamp(top + GRIP_GAP_M - 0.03, 0.0, 0.3)
            except Exception:
                pass
            slots[name] = slot or (TRAY[0], TRAY[1])
        at_side = False
        self._parked = False                                 # from the raised rest pose every regrab path is clear
        try:
            steps = R.unload_plan(slots, thick or None, pose)
            for st in steps:
                name = st["name"]
                holding = False
                try:
                    await self._arm_path(st["regrab"][:2])
                    at_side = False
                    self._loose_on_tray.pop(name, None)
                    await self._unclamp(name)                # the pad lets go before the tool takes hold
                    holding = bool(await self.sim.grab())
                    await self._arm_path(st["regrab"][2:])
                    if not holding:
                        self._log(f"could not lift {name} off the roof; it stays there")
                        continue
                    self._unloaded.append(name)
                    await self._arm_path(st["place"][:3])    # out to the side high up, down to hover, to the release
                    at_side = True
                    await self.sim.release()
                    holding = False
                    await self.sim.sleep(0.6)
                    px, py, pz = await self.sim.get_prop(name)
                    await self._arm_path(st["place"][3:])
                    if pz < 0.8 and R.in_woods(px, py):
                        self.relocated.append(name)
                        if self.tray is not None:
                            self.tray.release(name)
                        self._log(f"{name} laid in the woods at ({px:.2f}, {py:.2f})")
                    else:
                        self.misplaced.append(name)
                        self._log(f"{name} ended up at ({px:.2f}, {py:.2f}, {pz:.2f}), which is not in the woods")
                except Exception as e:                       # one failed move: let go (below), go on with the next
                    err = f"{type(e).__name__}: {e}"
                    self._log(f"arm error while unloading {name}: {err}")
                    self.arm_error = self.arm_error or err
                finally:
                    if holding:                              # a move failed with the piece on the tool: let go first
                        try:
                            await self.sim.release()
                            self._log(f"let go of {name}")
                        except Exception as e:
                            self._log(f"could not release {name}: {type(e).__name__}: {e}")
        finally:
            self.trim_ready = False
            stow = [float(j) for j in self.cfg["stow_joints_deg"]]
            try:
                if self._tray_loaded():                      # something stayed on the roof: do not fold onto it
                    await self._arm_path(self._stow_path(not at_side))
                else:
                    await self._arm_path(([AP.side_transit()] if at_side else []) + [AP.roof_transit(), stow])
            except Exception as e:
                self._log(f"could not stow the arm after unloading: {type(e).__name__}: {e}")

    # ---- control ----

    def _drive_ctrl(self, pose, seg, speed):
        """Follow the line a -> b. A segment may set "tol" (how close to b counts as there; the approach is then
        slower, for stopping within centimetres) and "reverse" (drive backward along the line, nose toward a)."""
        (ax, ay), (bx, by) = seg["a"], seg["b"]
        L = math.hypot(bx - ax, by - ay)
        if L < 1e-6:
            return 0.0, 0.0, True
        ux, uy = (bx - ax) / L, (by - ay) / L
        x, y, yaw = pose
        along = (x - ax) * ux + (y - ay) * uy
        lateral = -(x - ax) * uy + (y - ay) * ux
        remaining = L - along
        tol = float(seg.get("tol", 0.12))
        if remaining <= tol or math.hypot(bx - x, by - y) <= tol:
            return 0.0, 0.0, True
        back = bool(seg.get("reverse"))
        herr = G.wrap(math.atan2(uy, ux) + (math.pi if back else 0.0) - yaw)
        wmax = float(self.cfg["max_yaw_radps"])
        if abs(herr) > math.radians(12):
            return 0.0, self._spin_rate(herr), False
        w = G.clamp(2.0 * herr - 1.5 * lateral, -wmax, wmax)
        if "tol" in seg:
            v = min(speed, 0.05 + math.sqrt(2 * 0.6 * max(remaining - tol, 0.0)))
        else:
            v = min(speed, 0.1 + math.sqrt(2 * 0.6 * max(remaining - 0.1, 0.0)))
        return (-v if back else v), w, False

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

    def _ramp(self, v_t: float, w_t: float, dt: float, hard: bool = False) -> None:
        """Move the commanded speeds toward the targets; `hard` is the emergency stop's braking."""
        c = self.cfg
        up = float(c["accel_mps2"]) * dt
        down = float(c["estop_decel_mps2"] if hard else c["brake_mps2"]) * dt
        dv = v_t - self.v_cmd
        if abs(v_t) > abs(self.v_cmd):
            dv = G.clamp(dv, -up, up)
        else:
            dv = G.clamp(dv, -down, down)
        self.v_cmd += dv
        dw = float(c["yaw_accel_radps2"]) * dt * (4.0 if hard else 1.0)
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
        if mark is None or self._marks_off or self.grass is not None:   # tall grass shows the cut instead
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
                await self.sim.set_prop(plan.name, [x, y, prop_rest_z(plan.name, plan.size)], G.yaw_quat(h))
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
        self._wall0, self._sim_clock = wall0, sim0 is not None
        self.pose = (x, y, yaw)
        last_pose, last_t = self.pose, 0.0
        deck_prev = trim_prev = False
        timed_out = False
        next_wall = wall0
        last_st, advanced_at = st, wall0     # the simulated clock, and when (wall clock) it last moved on
        try:
            while self.seg_i < len(self.plan):
                seg = self.plan[self.seg_i]
                x, y, yaw, st = await self.sim.read_pose()
                self.t = (st - sim0) if (st is not None and sim0 is not None) else (self.sim.now() - wall0)
                # The time limit counts simulated seconds, so a simulator whose clock stops would never reach it.
                # Slow is fine (no limit on the wall-clock duration); a clock that stands still for a minute is not.
                if st is not None and st != last_st:
                    last_st, advanced_at = st, self.sim.now()
                elif st is not None and self.sim.now() - advanced_at >= STALL_S and not self.aborted:
                    self.abort("the simulator stopped advancing")
                pose = (x, y, yaw)
                dt = max(self.t - last_t, 1e-6)
                self.speed = math.hypot(x - last_pose[0], y - last_pose[1]) / dt
                self.yaw_rate = G.wrap(yaw - last_pose[2]) / dt
                self.pose = pose

                # grade the interval that just ended, with the tools as they were
                self._grade_interval(last_pose, pose, deck_prev, trim_prev)
                self._grade_hazard(last_pose, pose, deck_prev)
                self._check_fence(pose)
                # turning on the spot swings the corners at over 2 m/s, so it counts as moving
                moving = self.speed > MOVE_THRESHOLD_MPS or abs(self.yaw_rate) > 0.1
                true_pos = actor_positions(self.actor_plans, self.t, pose, self._actor_stripe(seg), self.speed, moving)
                living = {n: (p[0], p[1]) for n, p in true_pos.items()}
                self.safety.check(self.t, pose, self.speed, deck_prev, self.head_pos(pose), trim_prev, living, moving)
                if self.t > limit:
                    timed_out = True
                    self._log("time limit reached")
                    break
                if self.aborted:
                    self._log(self.aborted)
                    break
                if self._end:
                    self._log("the run ends here")
                    break

                # the world's own events, then perceive and decide
                await self._tick_ball(pose, seg)
                things = dict(living)
                things.update({d["name"]: (d["x"], d["y"]) for d in self.debris})
                things.update(self._hazard_things())
                seen = self.perception.update(self.t, pose, things)
                seen_living = {n: v for n, v in seen.items() if n in living}
                hold = self.living_policy(seen_living, pose)

                if self._arm_task is not None and self._arm_task.done():
                    self._reap_arm()
                estop = self._estop_policy(pose, seen, seg)
                seg = self.plan[self.seg_i]          # the emergency stop may have put the clearing moves in front
                kind, tool = seg["kind"], seg.get("tool")
                speed = {"deck": float(c["mow_mps"]), "trimmer": float(c["trim_mps"])}.get(tool, float(c["transit_mps"]))
                deck_ok, pick_hold = True, False
                if tool == "deck" and not estop:
                    deck_ok, cap, pick_hold = await self.handle_debris(pose, seen)
                    if cap is not None:
                        speed = min(speed, cap)

                if kind in ("arm", "task"):
                    # start the move (or the task) once, stand still while it runs, go on when it is done
                    if self._arm_seg is not seg and self._arm_task is None and not estop:
                        self._arm_seg = seg
                        if kind == "task":
                            self._start_arm(seg["run"](), seg["name"])
                        elif getattr(self.sim, "has_arm", False):
                            self._start_arm(self._arm_to(seg["pose"]), seg["name"])
                    v_t, w_t, done = 0.0, 0.0, self._arm_task is None and self._arm_seg is seg
                elif kind == "drive":
                    v_t, w_t, done = self._drive_ctrl(pose, seg, speed)
                else:
                    v_t, w_t, done = self._spin_ctrl(yaw, seg)

                arm_busy = self._arm_task is not None
                if arm_busy or pick_hold:
                    v_t = w_t = 0.0
                    done = done and kind in ("arm", "task") and not arm_busy
                if estop:
                    v_t = w_t = 0.0
                    done = False
                    self.phase = self.hazard_phase()
                elif hold:
                    v_t = w_t = 0.0
                    done = False
                    self.wait_s += dt
                    self.phase = f"waiting for {self.waiting_for}"
                else:
                    self.phase = self._arm_label if arm_busy else seg["name"]
                self.blades_on = (tool == "deck" and not hold and not estop and deck_ok and not done and not arm_busy
                                  and not pick_hold)
                self.trimmer_on = tool == "trimmer" and self.trim_ready and not hold and not done and not arm_busy
                if done:
                    self.seg_i += 1
                    self._log(f"done: {seg['name']}")
                    await self._show_mark(seg)
                    if self.seg_i >= len(self.plan):
                        await self._plan_woods(pose)         # pieces on the roof: the plan grows a trip to the woods

                self._ramp(v_t, w_t, dt, hard=estop)
                await self.sim.drive(self.v_cmd, self.w_cmd)
                await self._move_one_actor(true_pos)
                self._pump_grass()
                if self.observer is not None:
                    try:
                        self.observer(self.state())
                    except Exception:
                        pass

                deck_prev, trim_prev = self.blades_on, self.trimmer_on
                last_pose, last_t = pose, self.t
                self._slow_tick = self.sim.now() > next_wall + 1.5 * tick   # the simulator is not keeping up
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
            if self.hz is not None and self.hz["state"] == "held":     # ended between the pick and the place
                await self._release_on_cancel(self.hz)
            if sys.exc_info()[0] is not None and self._grass_task is not None:   # going down: drop the batch
                self._grass_task.cancel()
                resync_grass(self.grass)
            self._wall_s = self.sim.now() - wall0
        await self._finish_grass()
        await self._tray_ledger()
        await self._find_ball()
        return self.result(timed_out)

    async def _find_ball(self) -> None:
        """Where the ball lies at the end, for the result."""
        self.ball_final = None
        hz = self.hz
        if hz is None or hz["state"] == "parked":
            return
        self.ball_final = [round(v, 2) for v in hz["xy"]] if hz["xy"] is not None else None
        try:
            x, y, _z = await self.sim.get_prop(hz["name"])
            self.ball_final = [round(x, 2), round(y, 2)]
        except Exception:
            pass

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
            "debris_fell_off_tray": [n for n in self.lost if n not in self.misplaced],
            "debris_on_tray": list(self.on_tray),
            "relocated_to_woods": list(self.relocated),
            "debris_misplaced": list(self.misplaced),
            "emergency_stops": self.emergency_stops,
            "estop_gap_m": self.estop_gap_m,
            "estop_distance_m": self.estop_distance_m,
            "objects_cleared": list(self.objects_cleared),
            "objects_struck": list(self.struck),
            "min_object_gap_moving_m": r(self.min_object_gap),
            "ball": self.hazard_phase(),
            "ball_final": self.ball_final,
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
        # simulated seconds per wall-clock second (the live simulator ran at 0.25 with five camera streams open)
        metrics["real_time_factor"] = (round(self.t / self._wall_s, 2)
                                       if self._sim_clock and self._wall_s and self._wall_s > 0 else None)
        # where the arm rested at the end: folded flat, or raised over the roof because the tray is loaded
        metrics["arm_rest"] = ("raised" if self._parked else "folded") if getattr(self.sim, "has_arm", False) else None
        g = self._grass_stats()
        metrics["grass"] = bool(self.grass is not None and self.grass_error is None)
        metrics["grass_tiles_total"] = int(g.get("tiles_total", 0))
        metrics["grass_tiles_cut"] = int(g.get("tiles_cut_ever", 0))
        metrics["grass_mean_height_end"] = g.get("mean_height")
        if self.grass_error:
            metrics["grass_error"] = self.grass_error
        stab = stability.report(c["vehicle_mass_kg"], c["arm_mass_kg"], c["arm_payload_kg"], c["stability_slope_deg"],
                                c["stability_brake_g"], c["min_stability_factor"])
        metrics["stability"] = stab
        fell = [n for n in self.lost if n not in self.misplaced]
        if self.debris_mowed:
            debris_msg = f"mowed over debris: {', '.join(sorted(self.debris_mowed))}"
        elif fell:
            debris_msg = f"debris fell off the roof tray: {', '.join(fell)}"
        else:
            debris_msg = f"debris was set down outside the woods: {', '.join(self.misplaced)}"
        if self.struck:
            hazard_msg = f"hazard: the mower {self.strike}"
        else:
            hazard_msg = (f"hazard: {self.hazard_fail}; the run ended there, at {self.seg_i}/{len(self.plan)} "
                          "segments, rather than drive over it")
        # Listed in the order they are reported: the summary of a failed run names the first one that failed.
        checks = [
            ("stopped", not self.aborted, f"{self.aborted} at {self.seg_i}/{len(self.plan)} segments"),
            ("time", not timed_out and self.t <= float(c["time_limit_s"]),
             f"did not finish within {float(c['time_limit_s']):.0f} s (stopped at {self.seg_i}/{len(self.plan)} segments)"),
            ("safety", s.ok, f"safety: {s.first_violation}"),
            ("hazard", not self.struck and not self.hazard_fail, hazard_msg),
            ("coverage", cov >= float(c["min_coverage"]),
             f"coverage {cov:.1%} is below {float(c['min_coverage']):.0%}"),
            ("debris", not self.debris_mowed and not self.lost, debris_msg),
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
                       f"arm collected {len(self.collected) - len(self.lost)} piece(s) of debris")
            if self.relocated:
                summary += f" and laid {len(self.relocated)} in the woods"
            if self.emergency_stops:
                summary += (f", {self.emergency_stops} emergency stop(s) {self.estop_gap_m} m short of "
                            f"{', '.join(self.objects_cleared) or 'an object'} which the arm set aside")
            summary += f", tip-over safety factor {stab['worst_safety_factor']}."
            return {"passed": True, "summary": summary, "metrics": metrics}
        first = next(msg for name, ok, msg in checks if not ok)
        return {"passed": False, "summary": f"FAIL: {first}", "metrics": metrics}
