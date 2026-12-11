"""Relocating collected debris: roof-tray slots, tray drop / regrab waypoints, the drive to the woods and the unload.

Pure Python, standard library only. Metres; joint angles in degrees; world yaw in radians (kazam.geometry poses
are (x, y, yaw_rad)). "Base axes" = the mower's base_link (rear-axle midpoint on the ground, x forward, y left).

The story: the roof arm picks sticks and stones beside the mower and lays them on the flat roof in TRAY slots.
After the edge-trim pass the mower drives to the tree line (woods_route), turns so its right side faces the woods,
and the arm lifts each item off the roof and sets it down on the woods floor beside the mower (unload_plan), the
last one picked first.

Shared numbers come from kazam.estate when it is importable (TRAY_SLOTS, WOODS_DROP, WOODS_FLOOR, DEBRIS_PILE,
OBJECT); otherwise the local fallbacks below are used. The kinematics come from kazam.armposes; when it is not
importable the waypoint functions raise ImportError when called (importing this module never fails for that).
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from . import scene

try:                                    # the single source of truth for the estate scene, when present
    from . import estate as _estate     # type: ignore
except Exception:                       # noqa: BLE001 (half-written or missing: use the fallbacks)
    _estate = None

try:
    from . import armposes as _armposes  # type: ignore
    _ARMPOSES_ERROR: Optional[BaseException] = None
except Exception as _e:                 # noqa: BLE001
    _armposes = None
    _ARMPOSES_ERROR = _e

XY = Tuple[float, float]

# ---------------------------------------------------------------- constants
ROOF_Z = scene.TRAY[2]                  # 1.38: the flat roof
ROOF_FLAT_X = (-0.35, 0.45)             # flat part of the roof, base axes
ROOF_FLAT_Y = (-0.45, 0.45)
MOUNT_XY: XY = (scene.ARM_MOUNT[0], scene.ARM_MOUNT[1])
TOOL_XY: XY = (scene.TRIM_TOOL[0], scene.TRIM_TOOL[1])     # (0.64, -1.25): the side spot beside the mower

drop_height_m = 0.06                    # tip height above (roof + item thickness) when an item is released
regrab_clearance_m = 0.03               # tip height above an item's top when it is regrabbed from the roof
SAFE_ABOVE_ROOF = 0.30                  # tip height above the roof for every approach / exit over the tray
BEACON_CLEARANCE = 0.25                 # the beacon tops out 0.25 m above the roof: a held item's bottom clears it
GRASP_GAP = 0.03                        # a held item's top hangs this far below the tip
PLACE_HOVER = 0.45                      # tip height above the ground before / after a place
PLACE_BOTTOM_GAP = 0.10                 # a placed item's bottom is released this far above the ground. A long
                                        # piece hangs a little crooked from the tool: with 3 cm one end of the stick
                                        # touched down first and the arm strained against it for 30 s (live machine)
DEFAULT_THICKNESS = 0.05

FALLBACK_TRAY_SLOTS: List[XY] = [(0.05, 0.0), (0.05, 0.24), (0.05, -0.24)]
EDGE_TRIM_END = (scene.STRIPE_X[1], scene.TRIM_BASE_Y, 0.0)          # (13.2, -5.64, 0): end of the edge-trim pass
FALLBACK_WOODS_DROP = (15.9, scene.TRIM_BASE_Y, math.pi / 2)         # right side (and the tool) faces the woods
WOODS_X_MIN = 16.6                      # fallback: the rough woods floor starts here
SIDEWALK_Y = (scene.EDGE_Y - 1.60, scene.EDGE_Y)                      # (-8.59, -6.99)
# (forward, lateral) base-axes spots on the woods floor, one per unloaded item, so items do not land on each other:
# the verified side spot and two neighbours ~0.27 m fore and aft of it at the same reach from the mount (the arm
# cannot reach much further out than y -1.30 at item height), clear of the rear tyre (x < 0.52) and the rollers
FALLBACK_PLACE_SPOTS: Tuple[XY, ...] = ((0.64, -1.25), (0.92, -1.22), (0.40, -1.22))


# ---------------------------------------------------------------- helpers
def _require_armposes():
    if _armposes is None:
        raise ImportError("kazam.relocate needs kazam.armposes (tool_down_joints) for joint waypoints, and it could "
                          f"not be imported: {_ARMPOSES_ERROR!r}")
    return _armposes


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _to_world(pose: Sequence[float], lx: float, ly: float) -> XY:
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return x + c * lx - s * ly, y + s * lx + c * ly


def _to_local(pose: Sequence[float], px: float, py: float) -> XY:
    x, y, yaw = pose
    dx, dy = px - x, py - y
    c, s = math.cos(yaw), math.sin(yaw)
    return c * dx + s * dy, -s * dx + c * dy


def _is_xy(p) -> bool:
    try:
        return len(p) >= 2 and all(isinstance(float(v), float) for v in p[:2])
    except (TypeError, ValueError):
        return False


def _estate_attr(name: str):
    return getattr(_estate, name, None) if _estate is not None else None


def _norm_slots(raw) -> Optional[List[XY]]:
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        raw = list(raw.values())
    out = []
    try:
        for p in raw:
            if isinstance(p, Mapping):
                p = p.get("xy") or p.get("position") or p.get("pos") or (p.get("x"), p.get("y"))
            out.append((float(p[0]), float(p[1])))
    except (TypeError, ValueError, IndexError, KeyError):
        return None
    return out or None


def _norm_pose(raw) -> Optional[Tuple[float, float, float]]:
    """estate.WOODS_DROP in any reasonable shape -> (x, y, yaw_rad) of base_link. A bare (x, y) is taken as the
    world point the tool should hang over; the mower then faces +90 degrees with the tool there."""
    if raw is None:
        return None
    try:
        if isinstance(raw, Mapping):
            if "yaw_deg" in raw:
                yaw = math.radians(float(raw["yaw_deg"]))
            elif "yaw" in raw:
                yaw = float(raw["yaw"])
                yaw = math.radians(yaw) if abs(yaw) > 2 * math.pi + 0.01 else yaw
            else:
                yaw = None
            base = raw.get("base") or raw.get("pose") or raw.get("mower") or raw.get("position")
            if base is None and "x" in raw and "y" in raw:
                base = (raw["x"], raw["y"])
            if base is not None and len(base) >= 3 and yaw is None:
                yaw = float(base[2])
                yaw = math.radians(yaw) if abs(yaw) > 2 * math.pi + 0.01 else yaw
            if base is None:
                tool = raw.get("tool") or raw.get("point") or raw.get("drop")
                return _pose_for_tool_point(float(tool[0]), float(tool[1])) if tool is not None else None
            return float(base[0]), float(base[1]), (math.pi / 2 if yaw is None else yaw)
        vals = [float(v) for v in raw]
        if len(vals) == 2:
            return _pose_for_tool_point(vals[0], vals[1])
        yaw = vals[2]
        yaw = math.radians(yaw) if abs(yaw) > 2 * math.pi + 0.01 else yaw
        return vals[0], vals[1], yaw
    except (TypeError, ValueError, IndexError, KeyError):
        return None


def _pose_for_tool_point(px: float, py: float, yaw: float = math.pi / 2) -> Tuple[float, float, float]:
    c, s = math.cos(yaw), math.sin(yaw)
    lx, ly = TOOL_XY
    return px - (c * lx - s * ly), py - (s * lx + c * ly), yaw


def _norm_polygon(raw) -> Optional[List[XY]]:
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        for k in ("polygon", "points", "outline", "corners", "xy", "footprint"):
            if k in raw:
                return _norm_polygon(raw[k])
        xr, yr = raw.get("x"), raw.get("y")
        if xr is not None and yr is not None:
            try:
                x0, x1, y0, y1 = float(xr[0]), float(xr[1]), float(yr[0]), float(yr[1])
                return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            except (TypeError, ValueError, IndexError):
                return None
        return None
    try:
        pts = [(float(p[0]), float(p[1])) for p in raw]
    except (TypeError, ValueError, IndexError):
        return None
    return pts if len(pts) >= 3 else None


def _point_in_polygon(x: float, y: float, poly: Sequence[XY]) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        if (y0 > y) != (y1 > y):
            xc = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
            if x < xc:
                inside = not inside
    return inside


# ---------------------------------------------------------------- shared numbers (estate first, fallback second)
def tray_slots_default() -> List[XY]:
    return _norm_slots(_estate_attr("TRAY_SLOTS")) or list(FALLBACK_TRAY_SLOTS)


def woods_drop_pose() -> Tuple[float, float, float]:
    """(x, y, yaw_rad) of base_link where the mower unloads: estate.WOODS_DROP or the fallback (15.9, -5.64, +90 deg)."""
    return _norm_pose(_estate_attr("WOODS_DROP")) or FALLBACK_WOODS_DROP


WOODS_POLYGON: Optional[List[XY]] = _norm_polygon(_estate_attr("WOODS_FLOOR"))


def in_work_lawn(x: float, y: float) -> bool:
    return scene.MOW_X[0] <= x <= scene.MOW_X[1] and scene.MOW_Y[0] <= y <= scene.MOW_Y[1]


def on_sidewalk(x: float, y: float) -> bool:
    return SIDEWALK_Y[0] <= y <= SIDEWALK_Y[1]


def in_woods(x: float, y: float) -> bool:
    """True when world (x, y) lies in the woods zone (estate.WOODS_FLOOR polygon, or x >= 16.6 as a fallback) and
    neither on the mowing lawn nor on the sidewalk."""
    if in_work_lawn(x, y) or on_sidewalk(x, y):
        return False
    if WOODS_POLYGON is not None:
        return _point_in_polygon(x, y, WOODS_POLYGON)
    return x >= WOODS_X_MIN


def tool_point_world(pose: Optional[Sequence[float]] = None, forward: float = TOOL_XY[0],
                     lateral: float = TOOL_XY[1]) -> XY:
    """World (x, y) of a base-axes point (default: the side tool spot) with the mower at pose (default: the drop)."""
    return _to_world(pose if pose is not None else woods_drop_pose(), forward, lateral)


# ---------------------------------------------------------------- the roof tray
class TraySlots:
    """Book-keeping of the roof slots: which collected item lies where (base axes, on the roof at z 1.38)."""

    def __init__(self, slots: Optional[Iterable[Sequence[float]]] = None):
        norm = _norm_slots(list(slots)) if slots is not None else None
        self.slots: List[XY] = norm if norm is not None else tray_slots_default()
        self._by_name: Dict[str, int] = {}
        self._order: List[str] = []

    def next_slot(self, name: str) -> XY:
        """Assign the next free slot to the item and remember it (the same slot again if it already has one).
        Raises ValueError when every slot is taken."""
        if name in self._by_name:
            return self.slots[self._by_name[name]]
        used = set(self._by_name.values())
        for i, xy in enumerate(self.slots):
            if i not in used:
                self._by_name[name] = i
                self._order.append(name)
                return xy
        raise ValueError(f"the roof tray is full ({len(self.slots)} slots, holding {self._order}); cannot take {name!r}")

    def slot_of(self, name: str) -> Optional[XY]:
        i = self._by_name.get(name)
        return None if i is None else self.slots[i]

    def items(self) -> List[str]:
        """Names of the items on the tray, in pick order."""
        return list(self._order)

    def release(self, name: str) -> None:
        """Free the item's slot (no-op if it has none)."""
        if self._by_name.pop(name, None) is not None:
            self._order.remove(name)

    def free(self) -> int:
        return len(self.slots) - len(self._by_name)

    def full(self) -> bool:
        return self.free() == 0

    def clear(self) -> None:
        self._by_name.clear()
        self._order.clear()

    def __len__(self) -> int:
        return len(self._order)

    def __contains__(self, name: object) -> bool:
        return name in self._by_name


# ---------------------------------------------------------------- joint waypoints over the tray
def _safe_above_roof(item_thickness: float) -> float:
    """Approach / exit height above the roof: 0.30 m, more if a held item would not clear the beacon."""
    return max(SAFE_ABOVE_ROOF, GRASP_GAP + max(0.0, item_thickness) + BEACON_CLEARANCE)


def _wrist3(ap) -> float:
    return getattr(ap, "DROP_WRIST3", -25.5)


def tray_drop_joints(slot_xy: Sequence[float], item_thickness: float, from_side: bool = True) -> List[List[float]]:
    """Waypoints (degrees) to lay a held item into a roof slot: [side transit, safe over slot, release, safe over
    slot]. The release puts the tip drop_height_m above (roof + item thickness), so the item's bottom is ~3 cm
    over the roof and it does not bounce. The leading side transit (the side spot at the safe height) keeps the
    swing from the side to the roof high (armposes rule 2); pass from_side=False to start over the slot."""
    ap = _require_armposes()
    t = max(0.0, float(item_thickness))
    sx, sy = float(slot_xy[0]), float(slot_xy[1])
    safe_z = ROOF_Z + _safe_above_roof(t)
    w3 = _wrist3(ap)
    safe = ap.tool_down_joints(sx, sy, safe_z, wrist3_deg=w3)
    release = ap.tool_down_joints(sx, sy, ROOF_Z + t + drop_height_m, wrist3_deg=w3)
    path = [safe, release, list(safe)]
    if from_side:
        path.insert(0, ap.tool_down_joints(TOOL_XY[0], TOOL_XY[1], safe_z, wrist3_deg=getattr(ap, "TRIM_WRIST3", -23.7)))
    return path


def tray_regrab_joints(slot_xy: Sequence[float], item_thickness: float) -> List[List[float]]:
    """Waypoints (degrees) to pick an item back off a roof slot: [safe over slot, grasp, safe over slot]. The grasp
    puts the tip regrab_clearance_m above the item's top (inside the suction cup's 0.13 m attach window)."""
    ap = _require_armposes()
    t = max(0.0, float(item_thickness))
    sx, sy = float(slot_xy[0]), float(slot_xy[1])
    w3 = _wrist3(ap)
    safe = ap.tool_down_joints(sx, sy, ROOF_Z + _safe_above_roof(t), wrist3_deg=w3)
    grasp = ap.tool_down_joints(sx, sy, ROOF_Z + t + regrab_clearance_m, wrist3_deg=w3)
    return [safe, grasp, list(safe)]


def place_joints(height_above_ground: float, lateral: float = TOOL_XY[1], forward: float = TOOL_XY[0],
                 via_transit: bool = True, exit_transit: bool = False, ground_z: float = 0.0) -> List[List[float]]:
    """Waypoints (degrees) to set a held item down beside the mower at base (forward, lateral) and lift away.

    height_above_ground = the held item's own height (how far its bottom hangs below its top). The release puts
    the tip GRASP_GAP + height + PLACE_BOTTOM_GAP above the ground (ground_z: the local floor height), so the
    item's bottom is ~3 cm above it. Core: [hover 0.45 m, release, hover]. via_transit prepends the side spot at
    the roof-safe height (needed when the arm comes from the roof: armposes rule 2); exit_transit appends it (so
    the next move back to the roof starts high)."""
    ap = _require_armposes()
    h = max(0.0, float(height_above_ground))
    release_z = ground_z + h + GRASP_GAP + PLACE_BOTTOM_GAP
    hover_z = max(ground_z + PLACE_HOVER, release_z + 0.15)
    w3 = getattr(ap, "TRIM_WRIST3", -23.7)
    hover = ap.tool_down_joints(forward, lateral, hover_z, wrist3_deg=w3)
    release = ap.tool_down_joints(forward, lateral, release_z, wrist3_deg=w3)
    path = [hover, release, list(hover)]
    transit = ap.tool_down_joints(forward, lateral, ROOF_Z + _safe_above_roof(h), wrist3_deg=w3)
    if via_transit:
        path.insert(0, transit)
    if exit_transit:
        path.append(list(transit))
    return path


# ---------------------------------------------------------------- the drive to the woods
def woods_route(end_pose: Optional[Sequence[float]] = None) -> List[dict]:
    """Plan segments (the mission's format) from end_pose (x, y, yaw_rad; default the end of the edge-trim pass,
    (13.2, -5.64, 0)) to the woods drop pose: spin to face the drop point if needed, drive there with the deck
    off, spin to the drop yaw (+90 degrees: the right side and the tool face the woods)."""
    x0, y0, yaw0 = (float(v) for v in (end_pose if end_pose is not None else EDGE_TRIM_END))
    dx, dy, dyaw = woods_drop_pose()
    segs: List[dict] = []
    yaw = yaw0
    if math.hypot(dx - x0, dy - y0) > 1e-3:
        heading = math.atan2(dy - y0, dx - x0)
        if abs(_wrap(heading - yaw)) > math.radians(1.0):
            segs.append({"kind": "spin", "yaw": heading, "name": "face the woods"})
            yaw = heading
        segs.append({"kind": "drive", "a": (x0, y0), "b": (dx, dy), "tool": None, "name": "drive to the woods"})
    if abs(_wrap(dyaw - yaw)) > math.radians(1.0):
        seg = {"kind": "spin", "yaw": dyaw, "name": "turn the arm side to the woods"}
        if abs(_wrap(dyaw - yaw)) > math.radians(170):
            seg["hint"] = 1.0
        segs.append(seg)
    return segs


# ---------------------------------------------------------------- the unload
def _thickness(name: str, thickness_of) -> float:
    if callable(thickness_of):
        return float(thickness_of(name))
    if isinstance(thickness_of, Mapping) and name in thickness_of:
        return float(thickness_of[name])
    obj = _estate_attr("OBJECT")
    if isinstance(obj, Mapping) and isinstance(obj.get(name), Mapping):
        o = obj[name]
        for k in ("thickness", "height"):
            if k in o:
                return float(o[k])
        if "size" in o:
            return float(o["size"][2])
        if "radius" in o:
            return 2.0 * float(o["radius"])
    return DEFAULT_THICKNESS


def _place_spots(n: int, pose: Sequence[float]) -> List[XY]:
    """(forward, lateral) base-axes spots for n placed items. From estate.DEBRIS_PILE (world points, used when they
    are in the woods and reachable) or FALLBACK_PLACE_SPOTS."""
    ap = _armposes
    spots: List[XY] = []
    pile = _estate_attr("DEBRIS_PILE")
    pts = []
    if pile is not None:
        if isinstance(pile, Mapping):
            pile = pile.get("spots") or pile.get("points") or pile.get("positions") or [pile.get("center")]
        if _is_xy(pile):                # a single (x, y) point
            pile = [pile]
        try:
            pts = [(float(p[0]), float(p[1])) for p in pile if p is not None]
        except (TypeError, ValueError, IndexError):
            pts = []
    for px, py in pts:
        f, l = _to_local(pose, px, py)
        if in_woods(px, py) and ap is not None and ap.reachable(f, l, 0.10) and ap.reachable(f, l, ROOF_Z + 0.35):
            spots.append((f, l))
    for f, l in FALLBACK_PLACE_SPOTS:        # top up so that items do not land on each other
        if len(spots) >= n:
            break
        if all(math.hypot(f - a, l - b) >= 0.20 for a, b in spots):
            spots.append((f, l))
    return [spots[i % len(spots)] for i in range(n)]


def unload_plan(collected: Union[TraySlots, Sequence[str], Mapping[str, Sequence[float]]],
                thickness_of: Union[Callable[[str], float], Mapping[str, float], None] = None,
                pose: Optional[Sequence[float]] = None) -> List[dict]:
    """Steps to unload the tray at the woods, last picked first. Each step:
    {"name", "slot": (x, y), "spot": (forward, lateral), "regrab": [...], "place": [...], "expect": "in_woods",
     "world": (x, y) where the item should end up}.

    collected: a TraySlots (its items and slots are used), a mapping name -> slot, or names in pick order (slots
    then assigned in that order from the default slots, as TraySlots would). thickness_of: callable or mapping
    name -> thickness (fallback estate.OBJECT, then 0.05). Every place path starts and ends at the side spot's
    safe height, so steps chain without a low swing over the body."""
    if isinstance(collected, TraySlots):
        names = collected.items()
        slots = {n: collected.slot_of(n) for n in names}
    elif isinstance(collected, Mapping):
        names = list(collected.keys())
        slots = {n: (float(v[0]), float(v[1])) for n, v in collected.items()}
    else:
        tray = TraySlots()
        names = list(collected)
        slots = {n: tray.next_slot(n) for n in names}
    pose = tuple(pose) if pose is not None else woods_drop_pose()
    order = list(reversed(names))
    spots = _place_spots(len(order), pose)
    steps = []
    for name, (fwd, lat) in zip(order, spots):
        t = _thickness(name, thickness_of)
        steps.append({"name": name, "slot": slots[name], "spot": (fwd, lat),
                      "regrab": tray_regrab_joints(slots[name], t),
                      "place": place_joints(t, lateral=lat, forward=fwd, via_transit=True, exit_transit=True),
                      "expect": "in_woods", "world": _to_world(pose, fwd, lat)})
    return steps
