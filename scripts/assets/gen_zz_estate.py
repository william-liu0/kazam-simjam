#!/usr/bin/env python3
"""Compose estate.usda: the ONE static prop that carries the whole Kazam estate.

The file is named gen_zz_* so that scripts/build_assets.py runs it after every other
generator: it only references what they wrote, all flat in the same directory.

estate.usda holds a root Xform "estate" (identity transform, no rigid bodies) with one
child Xform per placed thing. Every child has a translate, a rotateZ and a scale op
and a reference to "./<file>.usda"; a file that is placed more than once is a native
instance (instanceable = true), so its meshes are loaded once.

Where things stand comes from src/kazam/estate.py (MANSION, FOUNTAIN, FENCE, TREES,
SHRUBS, HEDGES, FLOWER_BEDS, FURNITURE, WOODS_FLOOR, DEBRIS_PILE, CAMERAS ...). Whatever
that file does not define comes from FALLBACK, the layout at the top of this one. The
fence polyline is walked here (panels, pillars, the gate, an opening where it crosses
the sidewalk), hedge runs are cut into segments, and the woods (when estate.py lists no
TREES) and the woods-floor litter (logs, stumps, ferns, boulders, wild bushes) are
scattered with a seeded RNG.

Keep-clear zones: the mower's envelope (nothing taller than 5 cm), the debris drop
zone, the sidewalk, where the children and the dog wait and walk (from kazam.actors)
and the first metres in front of each fixed camera. `check_keep_clear` is a pure-Python
check of every placement's ground footprint against them; the scatter obeys them, a
violation is a warning in the manifest entry, and `--check` makes it an error.

A missing asset file never breaks the estate: its placements are skipped with a
warning and the file is listed under "missing" in the manifest entry, so a partial
estate still loads.

Also in estate.usda: /estate/ground_collider, an invisible static slab whose top is
z = 0 (the only collider besides the debris pile's), so the ball, sticks and stones
have ground even if the world's default environment is turned off. The sky is
sky_rtx.usda when it exists (sky.usda plus the OmniPBR emission an RTX renderer needs
for a bright dome; /usr/bin/usdchecker cannot resolve OmniPBR.mdl outside Omniverse and
reports it), else sky.usda; --plain-sky forces sky.usda.

    uv run --with numpy python scripts/assets/gen_zz_estate.py [--out DIR]
        --check                exit 1 if a placement breaks a keep-clear rule
        --list                 print every placement
        --preview              also render preview/estate_overview.png with /usr/bin/usdrecord
        --plain-sky            reference sky.usda, not sky_rtx.usda
        --no-ground-collider   leave the ground slab out
        --deactivate sky/dome  switch a prim inside a placed asset off (repeatable)

Standard library only (numpy is not needed). Deterministic.
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import math
import random
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NAME = "estate"
FILE = "estate.usda"
ROOT = "estate"
SEED = 20261211
USDRECORD = "/usr/bin/usdrecord"

# ------------------------------------------------------------------------------------------------
# What the other generators write. file: (kind, half_x, half_y, height): the footprint of everything
# below 2 m in the asset's own axes at scale 1 (so a broadleaf tree or a pine is its trunk and root flare,
# but a spruce is its skirt of boughs) and the asset's height. Measured on the generated files; used by
# the keep-clear check and the scatter.
# ------------------------------------------------------------------------------------------------
ASSET_INFO: dict[str, tuple[str, float, float, float]] = {
    "terrain.usda": ("terrain", 0.0, 0.0, 0.04),
    "paths.usda": ("paths", 0.0, 0.0, 0.07),
    "sky.usda": ("sky", 0.0, 0.0, 0.0),
    "sky_rtx.usda": ("sky", 0.0, 0.0, 0.0),
    # wings to x +-14, terrace to x +-14.65 and y -15.0, its steps to y -15.8; the back wall is at y +6.5
    "mansion.usda": ("mansion", 14.7, 15.8, 14.4),
    "fountain.usda": ("fountain", 2.2, 2.2, 2.85),
    "fence_panel.usda": ("fence_panel", 1.25, 0.03, 1.8),
    "fence_pillar.usda": ("fence_pillar", 0.31, 0.31, 2.1),
    "fence_gate.usda": ("fence_gate", 2.74, 0.36, 3.32),
    "tree_oak.usda": ("tree", 0.68, 0.68, 11.0),
    "tree_maple.usda": ("tree", 0.43, 0.43, 9.0),
    "tree_birch.usda": ("tree", 0.20, 0.20, 10.0),
    "tree_pine.usda": ("tree", 0.41, 0.41, 13.0),
    "tree_spruce.usda": ("tree", 2.60, 2.60, 12.0),     # boughs down to 1.5 m above the ground
    "hedge_segment.usda": ("hedge", 0.52, 0.38, 1.04),
    "shrub_round.usda": ("shrub", 0.56, 0.56, 1.0),
    "shrub_flowering.usda": ("shrub", 0.69, 0.69, 1.13),
    "topiary_cone.usda": ("topiary", 0.40, 0.40, 1.83),
    "flower_bed.usda": ("flower_bed", 1.01, 0.50, 0.28),
    "planter_box.usda": ("planter_box", 2.50, 0.40, 0.6),
    "bench.usda": ("bench", 0.39, 0.80, 0.9),          # faces +x, 1.6 m along its local y
    "lamp_post.usda": ("lamp_post", 0.19, 0.19, 3.2),
    "urn.usda": ("urn", 0.30, 0.30, 1.1),
    "birdbath.usda": ("birdbath", 0.34, 0.34, 0.9),
    "log.usda": ("log", 1.26, 0.39, 0.53),
    "stump.usda": ("stump", 0.66, 0.85, 0.51),         # with its roots
    "fern.usda": ("fern", 0.33, 0.33, 0.3),
    "rock_big.usda": ("rock", 0.62, 0.53, 0.76),
    "debris_pile.usda": ("debris_pile", 0.78, 0.72, 0.31),
    "bush_wild.usda": ("bush_wild", 0.75, 0.51, 0.82),
}
TREE_FILES = ("tree_oak.usda", "tree_maple.usda", "tree_birch.usda", "tree_pine.usda", "tree_spruce.usda")
# world-coordinate layers: placed at the origin, never moved, exempt from the keep-clear check
WORLD_LAYERS = ("terrain.usda", "paths.usda", "sky.usda", "sky_rtx.usda")
ALIASES = {
    "oak": "tree_oak", "maple": "tree_maple", "birch": "tree_birch", "pine": "tree_pine", "spruce": "tree_spruce",
    "conifer": "tree_spruce", "fir": "tree_spruce", "broadleaf": "tree_oak", "tree": "tree_oak",
    "hedge": "hedge_segment", "shrub": "shrub_round", "round": "shrub_round", "boxwood": "shrub_round",
    "flowering": "shrub_flowering", "rose": "shrub_flowering", "hydrangea": "shrub_flowering",
    "topiary": "topiary_cone", "cone": "topiary_cone", "planter": "planter_box", "lamp": "lamp_post",
    "lamppost": "lamp_post", "lantern": "lamp_post", "rock": "rock_big", "boulder": "rock_big",
    "bush": "bush_wild", "wild_bush": "bush_wild", "pile": "debris_pile", "debris": "debris_pile",
    "gate": "fence_gate", "panel": "fence_panel", "pillar": "fence_pillar", "pier": "fence_pillar",
    "post": "fence_pillar", "bird_bath": "birdbath", "flowerbed": "flower_bed", "flowers": "flower_bed",
    "bed": "flower_bed",
}

# ------------------------------------------------------------------------------------------------
# Fallback layout (world frame, metres, Z up). Used name by name when src/kazam/estate.py is missing
# or does not define that name. The mower starts at the origin facing +x; the work lawn is
# x 0.6..12.6, y -6.99..0.99; the sidewalk runs along y -8.59..-6.99; the mansion stands at +y; the
# woods are on the +x side.
# ------------------------------------------------------------------------------------------------
PANEL_LEN = 2.5            # fence_panel.usda, along its local x
GATE_HALF = 2.68           # fence_gate.usda: 4 m opening plus its own two 0.6 m piers
HEDGE_LEN = 1.0            # hedge_segment.usda, along its local x
ENVELOPE = (-3.6, 19.0, -7.0, 2.4)     # x0, x1, y0, y1: where the mower and its arm go
ENVELOPE_MAX_H = 0.05                  # nothing taller than this inside the envelope
GROUND = (-45.0, 50.0, -22.0, 58.0)    # x0, x1, y0, y1 of the ground
DROP_ZONE_R = 1.6                      # keep this far around the debris pile free of litter
ACTOR_CLEAR_R = 1.3                    # and this far around a waiting child or dog
ACTOR_PAD = 0.6                        # and this far either side of the paths they walk
CAMERA_CLEAR_R = 2.0                   # and this far around a fixed camera
SIDEWALK_GAP = 0.50                    # a fence pillar's centre stands this far off the sidewalk's edge
HOUSE_TREE_GAP = 5.5                   # scattered trunks stay this far from the house: a crown's radius

FALLBACK = {
    # mansion.usda faces -y; its terrace front is 15 m in front of its origin, so the terrace meets the
    # gravel forecourt at y = 16
    "MANSION": {"file": "mansion.usda", "x": 6.6, "y": 31.0, "yaw": 0.0},
    "FOUNTAIN": {"file": "fountain.usda", "x": 6.6, "y": 10.5, "yaw": 0.0},
    # beyond the verge where the children and the dog wait (they go as far as y = -12.5), ending among the
    # trees of the woods, then up the west side
    "FENCE": {"polyline": [(26.5, -14.5), (-16.0, -14.5), (-16.0, 37.5)], "closed": False,
              "gates": [{"x": -6.0, "y": -14.5}]},
    "TREES": [
        {"kind": "oak", "x": -11.0, "y": 1.5, "yaw": 20, "scale": 1.0},
        {"kind": "maple", "x": -12.0, "y": 12.5, "yaw": 140, "scale": 1.0},
        {"kind": "birch", "x": -9.4, "y": -4.4, "yaw": 75, "scale": 0.9},
        {"kind": "birch", "x": -11.0, "y": -5.8, "yaw": 200, "scale": 0.8},
        {"kind": "maple", "x": -12.5, "y": 24.0, "yaw": 310, "scale": 1.05},
        {"kind": "oak", "x": -11.5, "y": 34.0, "yaw": 100, "scale": 1.1},
    ],
    "WOODS_TREES": 54,       # how many more to scatter in WOODS_FLOOR (trunks from WOODS_TRUNK_X)
    "WOODS_TRUNK_X": 19.6,
    "SHRUBS": [
        {"kind": "topiary_cone", "x": 2.6, "y": 15.3}, {"kind": "topiary_cone", "x": 10.6, "y": 15.3},
        {"kind": "shrub_round", "x": -3.6, "y": 15.3, "scale": 1.1}, {"kind": "shrub_flowering", "x": -5.4, "y": 15.2},
        {"kind": "shrub_round", "x": -7.2, "y": 15.3}, {"kind": "shrub_flowering", "x": 14.6, "y": 15.2},
        {"kind": "shrub_round", "x": 16.4, "y": 15.3, "scale": 1.1},
        {"kind": "shrub_flowering", "x": -9.2, "y": 6.4}, {"kind": "shrub_round", "x": -10.4, "y": 7.6},
        {"kind": "shrub_round", "x": -8.3, "y": 7.9, "scale": 0.85},
        {"kind": "shrub_flowering", "x": 15.4, "y": 4.4}, {"kind": "shrub_round", "x": 14.2, "y": 4.0, "scale": 0.9},
        {"kind": "shrub_round", "x": -12.6, "y": -3.2}, {"kind": "shrub_flowering", "x": -13.3, "y": -9.9},
        {"kind": "shrub_round", "x": -12.2, "y": -10.4, "scale": 0.9},
        {"kind": "topiary_cone", "x": -9.0, "y": -13.5}, {"kind": "topiary_cone", "x": -3.0, "y": -13.5},
    ],
    "HEDGES": [
        {"start": (4.2, 3.4), "end": (9.0, 3.4), "z": 0.58},          # in the planter box
        {"start": (-4.6, 6.0), "end": (0.4, 6.0)},                     # the lawn side of the forecourt, open
        {"start": (12.8, 6.0), "end": (15.8, 6.0)},                    # where the fountain and kid_2 are
        {"start": (-15.0, -13.0), "end": (-15.0, -9.4)},               # inside the west fence, open where
        {"start": (-15.0, -6.2), "end": (-15.0, 8.0)},                 # the sidewalk passes
    ],
    "FLOWER_BEDS": [
        {"x": 0.2, "y": 15.3, "yaw": 0}, {"x": 13.0, "y": 15.3, "yaw": 0},
        {"x": -8.7, "y": 10.4, "yaw": 90}, {"x": -8.7, "y": 13.3, "yaw": 90},
    ],
    "FURNITURE": [
        {"kind": "planter_box", "x": 6.6, "y": 3.4, "yaw": 0},
        {"kind": "bench", "x": 8.9, "y": -9.5, "yaw": 90},             # benches face +x at yaw 0
        {"kind": "bench", "x": 1.0, "y": 10.5, "yaw": 0},
        {"kind": "bench", "x": 12.2, "y": 10.5, "yaw": 180},
        {"kind": "lamp_post", "x": -11.6, "y": -9.2}, {"kind": "lamp_post", "x": -4.8, "y": -9.2},
        {"kind": "lamp_post", "x": 13.4, "y": -9.2}, {"kind": "lamp_post", "x": -7.4, "y": 3.0},
        {"kind": "lamp_post", "x": -7.4, "y": 12.6},
        {"kind": "urn", "x": 1.0, "y": 6.0}, {"kind": "urn", "x": 3.1, "y": 13.9},
        {"kind": "urn", "x": 10.1, "y": 13.9},
        {"kind": "birdbath", "x": -9.6, "y": 3.6},
    ],
    "WOODS_FLOOR": (16.6, 50.0, -22.0, 58.0),        # x0, x1, y0, y1
    "FORECOURT": (-12.0, 25.0, 6.5, 16.0),           # the gravel court terrain.usda draws by default
    # beside where the mower unloads (kazam.relocate: base at 15.9, -5.64 facing +y, the tool at 17.15, -5.0)
    "DEBRIS_PILE": {"file": "debris_pile.usda", "x": 20.3, "y": -5.0, "yaw": 25.0},
    "CAMERAS": {"overview": {"position": (-4.0, -17.0, 11.0), "target": (7.0, -2.2, 0.3), "fov_deg": 70.0}},
}
# woods-floor litter per 100 m2 of woods floor near the lawn, and the most of each
SCATTER = {
    "fern.usda": (8.0, 70),
    "bush_wild.usda": (1.6, 14),
    "stump.usda": (0.8, 7),
    "log.usda": (0.7, 6),
    "rock_big.usda": (0.6, 5),
}
SCATTER_DEPTH = 16.0       # scatter within this distance of the woods' lawn-side edge (what a camera sees)


# ------------------------------------------------------------------------------------------------
# small helpers
# ------------------------------------------------------------------------------------------------
_WARNINGS: list[str] = []


def _warn(msg: str) -> None:
    _WARNINGS.append(msg)
    print(f"[estate] WARNING: {msg}", file=sys.stderr)


def _f(v: float) -> str:
    s = f"{float(v):.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_vec(v, lo: int = 2, hi: int = 3) -> bool:
    return isinstance(v, (list, tuple)) and lo <= len(v) <= hi and all(_is_num(c) for c in v)


def _plain(item):
    """A namedtuple, dataclass or simple object becomes a dict; dict keys become lower-case strings."""
    if hasattr(item, "_asdict"):
        item = item._asdict()
    elif dataclasses.is_dataclass(item) and not isinstance(item, type):
        item = dataclasses.asdict(item)
    elif not isinstance(item, (dict, list, tuple, str, int, float, bool, type(None))) and hasattr(item, "__dict__"):
        item = dict(vars(item))
    if isinstance(item, dict):
        return {str(k).lower(): v for k, v in item.items()}
    return item


def _ident(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]", "_", str(name))
    return s if re.match(r"[A-Za-z_]", s) else "p_" + s


def _asset_file(token, default: str | None = None) -> str | None:
    """'oak', 'tree_oak', 'tree_oak.usda', 'Bench' ... -> the asset's file name, or `default`."""
    if not isinstance(token, str) or not token.strip():
        return default
    t = token.strip().rsplit("/", 1)[-1]
    explicit = t.lower().endswith(".usda")
    t = (t[:-5] if explicit else t).lower().replace("-", "_").replace(" ", "_")
    if t + ".usda" in ASSET_INFO:
        return t + ".usda"
    if t in ALIASES:
        return ALIASES[t] + ".usda"
    for pre in ("tree_", "shrub_", "fence_"):
        if pre + t + ".usda" in ASSET_INFO:
            return pre + t + ".usda"
    return t + ".usda" if explicit else default


# ------------------------------------------------------------------------------------------------
# placements
# ------------------------------------------------------------------------------------------------
@dataclass
class Placement:
    name: str                       # prim name under /estate
    file: str                       # asset file in the same directory
    x: float
    y: float
    z: float = 0.0
    yaw: float = 0.0                # degrees about +z
    scale: tuple = (1.0, 1.0, 1.0)
    source: str = "estate.py"       # estate.py | fallback | fence | hedge | scatter
    radius: float | None = None     # ground footprint radius given by the layout, if any

    @property
    def kind(self) -> str:
        return ASSET_INFO.get(self.file, (self.file[:-5],))[0]

    def footprint(self, info: dict) -> tuple[float, float, float]:
        """(half_x, half_y, height) in the placement's own axes, scaled."""
        _, hx, hy, h = info.get(self.file, ("?", 0.5, 0.5, 1.0))
        if self.radius is not None:
            hx = hy = float(self.radius)
        return hx * abs(self.scale[0]), hy * abs(self.scale[1]), h * abs(self.scale[2])


_POS_KEYS = ("position", "pos", "xyz", "xy", "center", "centre", "at", "origin", "location", "base", "translate")
_YAW_DEG_KEYS = ("yaw_deg", "yaw", "heading_deg", "heading", "rotation_deg", "rotate_z", "rotatez", "rot_z",
                 "rotz", "rotation", "angle_deg", "angle", "rot")
_YAW_RAD_KEYS = ("yaw_rad", "heading_rad", "angle_rad", "rotation_rad")
_FILE_KEYS = ("file", "usd", "usda", "usd_path", "asset", "model", "kind", "type", "species", "variant", "what")


def _position(d: dict):
    if _is_num(d.get("x")) and _is_num(d.get("y")):
        return float(d["x"]), float(d["y"]), float(d["z"]) if _is_num(d.get("z")) else 0.0
    for k in _POS_KEYS:
        v = d.get(k)
        if _is_vec(v):
            return float(v[0]), float(v[1]), float(v[2]) if len(v) > 2 else 0.0
    return None


def _yaw(d: dict) -> float:
    for k in _YAW_DEG_KEYS:
        if _is_num(d.get(k)):
            return float(d[k])
    for k in _YAW_RAD_KEYS:
        if _is_num(d.get(k)):
            return math.degrees(float(d[k]))
    return 0.0


def _scale(d: dict) -> tuple:
    for k in ("scale", "uniform_scale", "s"):
        v = d.get(k)
        if _is_num(v) and v > 0:
            return (float(v),) * 3
        if _is_vec(v, 3, 3) and all(c > 0 for c in v):
            return tuple(float(c) for c in v)
    return (1.0, 1.0, 1.0)


def _one(raw, default_file: str | None, source: str) -> Placement | None:
    """One layout entry (dict, tuple, object) -> Placement, or None if it has no position or asset."""
    raw = _plain(raw)
    if isinstance(raw, dict):
        pos = _position(raw)
        if pos is None:
            return None
        file = None
        for k in _FILE_KEYS:
            file = _asset_file(raw.get(k))
            if file:
                break
        file = file or default_file
        if not file:
            return None
        radius = next((float(raw[k]) for k in ("radius", "clear_radius", "footprint_radius", "r")
                       if _is_num(raw.get(k)) and raw[k] > 0), None)
        name = raw.get("name") if isinstance(raw.get("name"), str) else ""
        return Placement(name, file, pos[0], pos[1], pos[2], _yaw(raw), _scale(raw), source,
                         radius if file not in ASSET_INFO else None)
    if isinstance(raw, (list, tuple)):
        strings = [v for v in raw if isinstance(v, str)]
        nested = [v for v in raw if _is_vec(v)]
        nums = [float(v) for v in raw if _is_num(v)]
        file = next((f for f in (_asset_file(s) for s in strings) if f), None) or default_file
        name = next((s for s in strings if _asset_file(s) is None), "")
        if nested:
            pos = (float(nested[0][0]), float(nested[0][1]), float(nested[0][2]) if len(nested[0]) > 2 else 0.0)
        elif len(nums) >= 2:
            pos, nums = (nums[0], nums[1], 0.0), nums[2:]
        else:
            return None
        if not file:
            return None
        yaw = nums[0] if nums else 0.0
        s = nums[1] if len(nums) > 1 and nums[1] > 0 else 1.0
        return Placement(name, file, pos[0], pos[1], pos[2], yaw, (s, s, s), source)
    return None


def _many(value, default_file: str | None, source: str, _depth: int = 0) -> list[Placement]:
    """A layout value (one entry, a list of entries or a name -> entry dict) -> placements."""
    value = _plain(value)
    if value is None:
        return []
    items: list[tuple[str, object]] = []
    if isinstance(value, dict):
        if _position(value) is not None:
            items = [("", value)]
        else:
            items = [(str(k), v) for k, v in value.items()]
    elif isinstance(value, (list, tuple)):
        if _is_vec(value, 2, 4) or (value and isinstance(value[0], str) and any(_is_num(v) for v in value)):
            items = [("", value)]
        else:
            items = [("", v) for v in value]
    out = []
    for key, raw in items:
        p = _one(raw, default_file, source)
        if p is None:
            # a group: {"benches": [...], "lamp_posts": [...]} or a list of lists
            if isinstance(_plain(raw), (dict, list, tuple)) and _depth < 3:
                group = _asset_file(key) or _asset_file(key[:-1] if key.endswith("s") else key) or \
                    _asset_file(key[:-2] if key.endswith("es") else key) or default_file
                out += _many(raw, group, source, _depth + 1)
            continue
        if not p.name and key and _asset_file(key) is None:
            p.name = key
        out.append(p)
    return out


# ------------------------------------------------------------------------------------------------
# geometry for the fence, hedges, scatter and the keep-clear check
# ------------------------------------------------------------------------------------------------
def _polyline(value) -> tuple[list[tuple[float, float]], bool]:
    """A polyline from a list of points or a dict with one; returns (points, closed)."""
    value = _plain(value)
    closed = False
    pts = None
    if isinstance(value, dict):
        closed = bool(value.get("closed", value.get("loop", False)))
        for k in ("polyline", "points", "path", "outline", "vertices", "line", "corners", "polygon"):
            if isinstance(value.get(k), (list, tuple)) and value[k] and _is_vec(value[k][0]):
                pts = value[k]
                closed = closed or k == "polygon"
                break
        if pts is None:
            a = next((value[k] for k in ("start", "from", "a", "p0") if _is_vec(value.get(k))), None)
            b = next((value[k] for k in ("end", "to", "b", "p1") if _is_vec(value.get(k))), None)
            if a is not None and b is not None:
                pts = [a, b]
    elif isinstance(value, (list, tuple)) and value and all(_is_vec(p) for p in value):
        pts = value
    if not pts:
        return [], False
    out = [(float(p[0]), float(p[1])) for p in pts]
    if len(out) > 2 and math.dist(out[0], out[-1]) < 1e-6:
        out, closed = out[:-1], True
    return out, closed


def _segments(pts, closed):
    n = len(pts)
    return [(pts[i], pts[(i + 1) % n]) for i in range(n if closed else n - 1)]


def _region(value):
    """WOODS_FLOOR and the like -> a polygon [(x, y), ...] (a rect is x0, x1, y0, y1)."""
    value = _plain(value)
    if isinstance(value, dict):
        for k in ("polygon", "poly", "points", "outline", "vertices"):
            if isinstance(value.get(k), (list, tuple)) and len(value[k]) >= 3 and _is_vec(value[k][0]):
                return [(float(p[0]), float(p[1])) for p in value[k]]
        for k in ("rect", "bounds", "box", "area", "region", "xyxy"):
            if _is_vec(value.get(k), 4, 4):
                return _region(tuple(value[k]))
        xs = next((value[k] for k in ("x", "xs", "x_range", "xrange") if _is_vec(value.get(k), 2, 2)), None)
        ys = next((value[k] for k in ("y", "ys", "y_range", "yrange") if _is_vec(value.get(k), 2, 2)), None)
        if xs and ys:
            return _region((xs[0], xs[1], ys[0], ys[1]))
        if all(_is_num(value.get(k)) for k in ("x0", "x1", "y0", "y1")):
            return _region((value["x0"], value["x1"], value["y0"], value["y1"]))
        if all(_is_num(value.get(k)) for k in ("x_min", "x_max", "y_min", "y_max")):
            return _region((value["x_min"], value["x_max"], value["y_min"], value["y_max"]))
        return None
    if _is_vec(value, 4, 4):
        x0, x1 = sorted((float(value[0]), float(value[1])))
        y0, y1 = sorted((float(value[2]), float(value[3])))
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    if isinstance(value, (list, tuple)) and len(value) >= 3 and all(_is_vec(p) for p in value):
        return [(float(p[0]), float(p[1])) for p in value]
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(_is_vec(p, 2, 2) for p in value):
        return _region((value[0][0], value[1][0], value[0][1], value[1][1]))   # ((x0, y0), (x1, y1))
    return None


def _in_poly(x: float, y: float, poly) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % n]
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


def _obb_corners(cx, cy, hx, hy, yaw_deg):
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return [(cx + c * dx - s * dy, cy + s * dx + c * dy) for dx, dy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]


def obb_hits_rect(cx, cy, hx, hy, yaw_deg, rect) -> bool:
    """Does the box (centre, half extents, yaw) overlap the axis-aligned rect (x0, x1, y0, y1)? Separating axes."""
    x0, x1, y0, y1 = rect
    box = _obb_corners(cx, cy, hx, hy, yaw_deg)
    if max(p[0] for p in box) <= x0 or min(p[0] for p in box) >= x1:
        return False
    if max(p[1] for p in box) <= y0 or min(p[1] for p in box) >= y1:
        return False
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    corners = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    for ax, ay, half in ((c, s, hx), (-s, c, hy)):
        proj = [(px - cx) * ax + (py - cy) * ay for px, py in corners]
        if min(proj) >= half or max(proj) <= -half:
            return False
    return True


def obb_hits_circle(cx, cy, hx, hy, yaw_deg, px, py, r) -> bool:
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    lx, ly = (px - cx) * c + (py - cy) * s, -(px - cx) * s + (py - cy) * c
    dx, dy = max(abs(lx) - hx, 0.0), max(abs(ly) - hy, 0.0)
    return dx * dx + dy * dy < r * r


# ------------------------------------------------------------------------------------------------
# the layout: estate.py first, the fallback for whatever it lacks
# ------------------------------------------------------------------------------------------------
def load_estate():
    src = str(REPO / "src")
    added = src not in sys.path
    if added:
        sys.path.insert(0, src)
    try:
        return importlib.import_module("kazam.estate")
    except Exception as exc:  # missing or half-written: the fallback layout still gives a whole estate
        _warn(f"src/kazam/estate.py not used ({type(exc).__name__}: {exc}); using the fallback layout")
        return None
    finally:
        if added and src in sys.path:
            sys.path.remove(src)


class Layout:
    """Everything the composer needs, each name taken from estate.py when it has it."""

    def __init__(self, est=None):
        self.est = est
        self.from_estate: list[str] = []
        self.from_fallback: list[str] = []

    def get(self, *names, fallback_key: str | None = None):
        for n in names:
            if self.est is not None and hasattr(self.est, n):
                v = getattr(self.est, n)
                if callable(v) and not isinstance(v, type):
                    try:
                        v = v()
                    except Exception as exc:
                        _warn(f"estate.{n}() raised {type(exc).__name__}: {exc}")
                        continue
                if v is not None:
                    self.from_estate.append(n)
                    return v, "estate.py"
        key = fallback_key or names[0]
        if key in FALLBACK:
            self.from_fallback.append(key)
            return FALLBACK[key], "fallback"
        return None, "fallback"


def lay_fence(points, closed, gates, panel_len=PANEL_LEN, gate_half=GATE_HALF) -> list[Placement]:
    """Walk the fence polyline: a pillar at every vertex and every panel joint, panels between them
    (stretched a few percent along their length so that a whole number fits each run) and a gate,
    which brings its own piers, wherever a gate centre lies on a segment."""
    out: list[Placement] = []
    pillars: dict[tuple[int, int], tuple[float, float, float]] = {}
    used = set()
    segs = _segments(points, closed)
    for (a, b) in segs:
        length = math.dist(a, b)
        if length < 1e-6:
            continue
        ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
        yaw = math.degrees(math.atan2(uy, ux))
        cuts = []
        for gi, g in enumerate(gates):
            t = (g["x"] - a[0]) * ux + (g["y"] - a[1]) * uy
            off = abs(-(g["x"] - a[0]) * uy + (g["y"] - a[1]) * ux)
            if gi in used or off > 0.35 or t < -1e-6 or t > length + 1e-6:
                continue
            used.add(gi)
            half = float(g.get("half", gate_half))
            t = min(max(t, half), length - half) if length > 2 * half else length / 2
            is_gate = not g.get("open")                    # an opening is a gap between two fence pillars
            cuts.append((t - half, t + half, is_gate))
            if is_gate:
                gyaw = g["yaw"] if g.get("yaw") is not None else yaw
                out.append(Placement("fence_gate", "fence_gate.usda", a[0] + ux * t, a[1] + uy * t, 0.0, gyaw,
                                     (1.0, 1.0, 1.0), "fence"))
        cuts.sort()
        runs, s, after = [], 0.0, False
        for c0, c1, is_gate in cuts:
            runs.append((s, max(s, c0), after, is_gate))   # start, end, a gate before it?, a gate after it?
            s, after = min(length, c1), is_gate
        runs.append((s, length, after, False))
        for s0, s1, after_gate, before_gate in runs:
            run = s1 - s0
            n = max(1, round(run / panel_len)) if run >= 0.6 else 0
            pitch = run / n if n else 0.0
            for k in range(n):
                t = s0 + (k + 0.5) * pitch
                out.append(Placement("fence_panel", "fence_panel.usda", a[0] + ux * t, a[1] + uy * t, 0.0, yaw,
                                     (pitch / panel_len, 1.0, 1.0), "fence"))
            for k in range(n + 1):
                # the gate has its own piers: no pillar where a run meets it
                if (k == 0 and after_gate) or (k == n and before_gate):
                    continue
                t = s0 + k * pitch
                px, py = a[0] + ux * t, a[1] + uy * t
                pillars.setdefault((round(px * 1000), round(py * 1000)), (px, py, yaw))
    for px, py, yaw in pillars.values():
        out.append(Placement("fence_pillar", "fence_pillar.usda", px, py, 0.0, yaw, (1.0, 1.0, 1.0), "fence"))
    for gi, g in enumerate(gates):
        if gi not in used and not g.get("open"):
            _warn(f"gate at ({g['x']:.2f}, {g['y']:.2f}) is not on the fence polyline: placed on its own")
            out.append(Placement("fence_gate", "fence_gate.usda", g["x"], g["y"], 0.0, g.get("yaw") or 0.0,
                                 (1.0, 1.0, 1.0), "fence"))
    return out


def sidewalk_openings(points, closed, strip=None) -> list[dict]:
    """An opening (no panel, a pillar either side) wherever the fence line crosses the sidewalk: paths.usda
    lays the sidewalk right across the estate, and a fence panel must not stand on it."""
    y_lo, y_hi = strip or sidewalk_strip()
    yc, half_w = (y_lo + y_hi) / 2, (y_hi - y_lo) / 2
    out = []
    for (a, b) in _segments(points, closed):
        if (a[1] - yc) * (b[1] - yc) >= 0:
            continue                                        # this segment does not cross the centre line
        length = math.dist(a, b)
        t = (yc - a[1]) / (b[1] - a[1])
        sin_a = abs(b[1] - a[1]) / length
        out.append({"x": a[0] + (b[0] - a[0]) * t, "y": yc, "half": (half_w + SIDEWALK_GAP) / max(sin_a, 0.3),
                    "open": True})
    return out


def sidewalk_strip() -> tuple[float, float]:
    """(y_lo, y_hi) of the sidewalk: 1.6 m wide, its lawn edge at kazam.scene.EDGE_Y."""
    src = str(REPO / "src")
    added = src not in sys.path
    if added:
        sys.path.insert(0, src)
    try:
        from kazam import scene
        edge = float(scene.EDGE_Y)
    except Exception:
        edge = -6.99
    finally:
        if added and src in sys.path:
            sys.path.remove(src)
    return edge - 1.6, edge


def lay_hedge(points, closed, rng: random.Random, seg_len=HEDGE_LEN, z: float = 0.0) -> list[Placement]:
    """Hedge segments along a run, overlapping a little rather than leaving gaps; every other one is
    turned round and each is a few percent bigger or smaller, so the instances do not read as a stamp."""
    out = []
    for (a, b) in _segments(points, closed):
        length = math.dist(a, b)
        if length < 0.2:
            continue
        ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
        yaw = math.degrees(math.atan2(uy, ux))
        n = max(1, math.ceil(length / seg_len - 0.05))
        pitch = length / n
        for k in range(n):
            t = (k + 0.5) * pitch
            s = round(1.0 + rng.uniform(-0.03, 0.05), 3)
            out.append(Placement("hedge", "hedge_segment.usda", a[0] + ux * t, a[1] + uy * t, z,
                                 yaw + (180.0 if k % 2 else 0.0), (s, s, s), "hedge"))
    return out


def _gates(fence_value, layout: Layout) -> list[dict]:
    """Gate centres from FENCE['gate' | 'gates'] or a module-level GATE / FENCE_GATE / GATES."""
    raw = []
    fv = _plain(fence_value)
    if isinstance(fv, dict):
        for k in ("gate", "gates", "gate_at", "gate_position", "gate_center", "gate_centre"):
            if fv.get(k) is not None:
                raw.append(fv[k])
    if not raw and layout.est is not None:
        for n in ("GATE", "FENCE_GATE", "GATES", "FENCE_GATES"):
            if getattr(layout.est, n, None) is not None:
                raw.append(getattr(layout.est, n))
                layout.from_estate.append(n)
    gates = []
    for value in raw:
        value = _plain(value)
        entries = value if isinstance(value, (list, tuple)) and value and not _is_num(value[0]) else [value]
        for e in entries:
            e = _plain(e)
            if _is_vec(e):
                gates.append({"x": float(e[0]), "y": float(e[1])})
            elif isinstance(e, dict):
                pos = _position(e)
                if pos is None:
                    continue
                g = {"x": pos[0], "y": pos[1]}
                if any(_is_num(e.get(k)) for k in _YAW_DEG_KEYS + _YAW_RAD_KEYS):
                    g["yaw"] = _yaw(e)
                w = next((float(e[k]) for k in ("total_width", "outer_width") if _is_num(e.get(k))), None)
                if w:
                    g["half"] = w / 2
                gates.append(g)
    return gates


@dataclass
class Zone:
    label: str
    shape: tuple                    # ("rect", x0, x1, y0, y1) or ("circle", x, y, r)
    max_h: float = ENVELOPE_MAX_H   # things no taller than this may stand in the zone
    allow: tuple = ()               # files that belong there

    def hit(self, p: Placement, info: dict, margin: float = 0.0) -> bool:
        hx, hy, h = p.footprint(info)
        if h <= self.max_h or p.file in self.allow or p.file in WORLD_LAYERS:
            return False
        if self.shape[0] == "rect":
            return obb_hits_rect(p.x, p.y, hx + margin, hy + margin, p.yaw, self.shape[1:])
        return obb_hits_circle(p.x, p.y, hx, hy, p.yaw, self.shape[1], self.shape[2], self.shape[3] + margin)


def keep_clear_zones(layout: Layout, pile: Placement | None) -> list[Zone]:
    zones = []
    env, _ = layout.get("MOWER_ENVELOPE", "ENVELOPE", "KEEP_CLEAR", "KEEPOUT", fallback_key="-")
    rect = None
    reg = _region(env) if env is not None else None
    if reg:
        rect = (min(p[0] for p in reg), max(p[0] for p in reg), min(p[1] for p in reg), max(p[1] for p in reg))
    zones.append(Zone("mower envelope", ("rect",) + tuple(rect or ENVELOPE)))
    drop, _ = layout.get("DROP_ZONE", "DEBRIS_DROP", "DROP", "UNLOAD_ZONE", fallback_key="-")
    drop = _plain(drop)
    centre, radius = None, DROP_ZONE_R
    if isinstance(drop, dict):
        pos = _position(drop)
        if pos:
            centre = pos[:2]
        radius = next((float(drop[k]) for k in ("radius", "r", "clear_radius") if _is_num(drop.get(k))), radius)
    elif _is_vec(drop):
        centre = (float(drop[0]), float(drop[1]))
    if centre is None and pile is not None:
        centre = (pile.x, pile.y)
    if centre is not None:
        zones.append(Zone("debris drop zone", ("circle", centre[0], centre[1], radius), 0.0, ("debris_pile.usda",)))
    y_lo, y_hi = sidewalk_strip()          # the slabs and the kerb on their far side
    zones.append(Zone("sidewalk", ("rect", GROUND[0] - 10, GROUND[1] + 10, y_lo - 0.15, y_hi), ENVELOPE_MAX_H))
    # where the children and the dog wait, and the ground they cross
    spots = []
    actors, _ = layout.get("ACTORS", fallback_key="-")
    src = str(REPO / "src")
    added = src not in sys.path
    if added:
        sys.path.insert(0, src)
    try:
        if actors is None:
            from kazam import scene
            actors = scene.ACTORS
        actors_usd = getattr(layout.est, "ACTORS_USD", None) or {}
        raw = _plain(actors)
        entries = list(raw.values()) if isinstance(raw, dict) else list(raw or [])
        entries += [dict(v, name=k) for k, v in actors_usd.items() if isinstance(v, dict)]
        for a in entries:
            a = _plain(a)
            if isinstance(a, dict):
                for k in ("park", "wait", "rest", "start", "home", "spawn"):
                    if _is_vec(a.get(k)):
                        spots.append((str(a.get("name", "actor")), float(a[k][0]), float(a[k][1])))
        for name, x, y in sorted(set(spots)):
            zones.append(Zone(f"{name} waiting spot", ("circle", x, y, ACTOR_CLEAR_R), 0.0))
        zones += actor_corridors()
    except Exception as exc:
        _warn(f"actor keep-clear zones not built ({type(exc).__name__}: {exc})")
    finally:
        if added and src in sys.path:
            sys.path.remove(src)
    return zones


def camera_zones(cameras) -> list[Zone]:
    """Nothing that would fill the picture may stand right at a fixed camera or in the first metres of its view."""
    zones = []
    cams = _plain(cameras)
    if not isinstance(cams, dict):
        return zones
    for name, spec in cams.items():
        spec = _plain(spec)
        if not isinstance(spec, dict):
            continue
        pos = next((spec[k] for k in ("position", "pos", "eye", "from") if _is_vec(spec.get(k), 3, 3)), None)
        tgt = next((spec[k] for k in ("target", "look_at", "lookat", "at", "to") if _is_vec(spec.get(k), 3, 3)), None)
        if pos is None:
            continue
        clear_h = max(0.0, float(pos[2]) - 1.0)        # lower things stay under the picture
        zones.append(Zone(f"{name} camera", ("circle", float(pos[0]), float(pos[1]), CAMERA_CLEAR_R), clear_h))
        if tgt is not None:
            dx, dy = float(tgt[0]) - float(pos[0]), float(tgt[1]) - float(pos[1])
            n = math.hypot(dx, dy)
            if n > 1e-6:
                for d in (2.0, 3.5, 5.0, 6.5):
                    zones.append(Zone(f"{name} camera view", ("circle", float(pos[0]) + dx / n * d,
                                                              float(pos[1]) + dy / n * d, 1.2), clear_h))
    return zones


def scatter_avoid(layout: Layout) -> list[Zone]:
    """Where scattered trees and litter must not land although nothing forbids a placed bench or urn there:
    the sidewalk and the gravel forecourt."""
    y_lo, y_hi = sidewalk_strip()
    zones = [Zone("sidewalk verge", ("rect", GROUND[0] - 10, GROUND[1] + 10, y_lo - 0.45, y_hi + 0.3), 0.0)]
    court, _ = layout.get("FORECOURT", "TERRACE", "GRAVEL")
    cv = _plain(court)
    for entry in (cv if isinstance(cv, (list, tuple)) and cv and not _is_num(cv[0]) and _region(cv) is None
                  else [cv]):
        reg = _region(entry)
        if reg:
            zones.append(Zone("forecourt", ("rect", min(p[0] for p in reg), max(p[0] for p in reg),
                                            min(p[1] for p in reg), max(p[1] for p in reg)), 0.0))
    return zones


def actor_corridors(seeds=range(48), pad: float = ACTOR_PAD) -> list[Zone]:
    """One keep-clear rectangle per leg of each actor's path: the box around that leg over many seeds of
    kazam.actors.plan_actors, padded. Nothing but the ground layers may stand in them."""
    from kazam import actors as A
    legs: dict[tuple[str, int], list[float]] = {}
    for seed in seeds:
        for plan in A.plan_actors(seed):
            pts = [(k[1], k[2]) for k in plan.keys]
            for i in range(len(pts) - 1):
                (xa, ya), (xb, yb) = pts[i], pts[i + 1]
                box = legs.setdefault((plan.name, i), [math.inf, -math.inf, math.inf, -math.inf])
                box[0], box[1] = min(box[0], xa, xb), max(box[1], xa, xb)
                box[2], box[3] = min(box[2], ya, yb), max(box[3], ya, yb)
    return [Zone(f"{name} path (leg {i})", ("rect", b[0] - pad, b[1] + pad, b[2] - pad, b[3] + pad), 0.0)
            for (name, i), b in sorted(legs.items())]


def _touches(x: float, y: float, r: float, others: list[Placement], info: dict) -> bool:
    """Is the disc (x, y, r) on the ground footprint of any of `others`?"""
    for q in others:
        hx, hy, _ = q.footprint(info)
        if obb_hits_circle(q.x, q.y, hx, hy, q.yaw, x, y, r):
            return True
    return False


def scatter_woods(region, trees: list[Placement], zones: list[Zone], info: dict, rng: random.Random,
                  taken: list[Placement]) -> list[Placement]:
    """Litter on the woods floor near its lawn-side edge: ferns in drifts around stumps, logs and trunks,
    the rest spread out. Nothing lands in a keep-clear zone, on a trunk or on something placed before."""
    xs, ys = [p[0] for p in region], [p[1] for p in region]
    x0, x1, y0, y1 = min(xs), min(max(xs), min(xs) + SCATTER_DEPTH), max(min(ys), -16.0), min(max(ys), 34.0)
    if x1 - x0 < 1.0 or y1 - y0 < 1.0:
        return []
    area = (x1 - x0) * (y1 - y0)
    placed: list[Placement] = []
    solid = [q for q in taken if q.file not in WORLD_LAYERS]

    def ok(p: Placement, spacing: float) -> bool:
        hx, hy, _ = p.footprint(info)
        r = max(hx, hy)
        for cx, cy in _obb_corners(p.x, p.y, hx, hy, p.yaw) + [(p.x, p.y)]:
            if not _in_poly(cx, cy, region):
                return False
        if any(z.hit(p, info, margin=0.25) for z in zones):
            return False
        if _touches(p.x, p.y, r * 0.8 + 0.15, solid, info):
            return False
        return all(math.hypot(p.x - q.x, p.y - q.y) >= spacing * (r + max(q.footprint(info)[:2])) for q in placed)

    def drop(file: str, count: int, spacing: float, smin: float, smax: float, anchors=None) -> None:
        tries = 0
        made = 0
        while made < count and tries < count * 60:
            tries += 1
            if anchors and rng.random() < 0.7:
                ax, ay = rng.choice(anchors)
                ang, dist = rng.uniform(0, 2 * math.pi), rng.uniform(0.7, 2.2)
                x, y = ax + dist * math.cos(ang), ay + dist * math.sin(ang)
            else:
                # denser toward the lawn, where it is seen
                x, y = x0 + (x1 - x0) * rng.random() ** 1.6, rng.uniform(y0, y1)
            s = round(rng.uniform(smin, smax), 3)
            p = Placement(file[:-5], file, round(x, 3), round(y, 3), 0.0, round(rng.uniform(0, 360), 1),
                          (s, s, s), "scatter")
            if ok(p, spacing):
                placed.append(p)
                made += 1

    def want(file: str) -> int:
        per100, most = SCATTER[file]
        return min(most, max(2, round(area / 100.0 * per100)))

    drop("log.usda", want("log.usda"), 1.1, 0.8, 1.25)
    drop("rock_big.usda", want("rock_big.usda"), 1.3, 0.6, 1.3)
    drop("stump.usda", want("stump.usda"), 1.5, 0.8, 1.2)
    drop("bush_wild.usda", want("bush_wild.usda"), 1.0, 0.75, 1.25)
    anchors = [(p.x, p.y) for p in placed if p.file in ("log.usda", "stump.usda", "rock_big.usda")]
    anchors += [(t.x, t.y) for t in trees if x0 <= t.x <= x1 and y0 <= t.y <= y1]
    drop("fern.usda", want("fern.usda"), 0.55, 0.7, 1.3, anchors)
    return placed


def scatter_trees(region, count: int, trunk_x: float, rng: random.Random, zones, info,
                  taken: list[Placement]) -> list[Placement]:
    """Fallback only (estate.py lists its own trees): a mixed wood, trunks from trunk_x, denser toward the
    lawn. Trunks keep 2.5 m from everything already placed (the house, the fence) and 3.4 m from each other."""
    xs, ys = [p[0] for p in region], [p[1] for p in region]
    x0, x1, y0, y1 = max(min(xs), trunk_x), max(xs), max(min(ys), -20.0), min(max(ys), 46.0)
    out: list[Placement] = []
    mix = ["tree_oak.usda"] * 3 + ["tree_maple.usda"] * 3 + ["tree_birch.usda"] * 3 + ["tree_pine.usda"] * 3 + \
          ["tree_spruce.usda"] * 3
    solid = [q for q in taken if q.file not in WORLD_LAYERS]
    tries = 0
    while len(out) < count and tries < count * 80:
        tries += 1
        x = x0 + (x1 - x0) * rng.random() ** 1.7
        y = rng.uniform(y0, y1)
        s = round(rng.uniform(0.8, 1.2), 3)
        p = Placement("tree", rng.choice(mix), round(x, 2), round(y, 2), 0.0, round(rng.uniform(0, 360), 1),
                      (s, s, s), "fallback")
        if not _in_poly(x, y, region) or any(z.hit(p, info, margin=0.4) for z in zones):
            continue
        if any(math.hypot(x - q.x, y - q.y) < 3.4 for q in out) or _touches(x, y, 2.5, solid, info):
            continue
        if _touches(x, y, HOUSE_TREE_GAP, [q for q in solid if q.file == "mansion.usda"], info):
            continue
        out.append(p)
    return out


def compose(layout: Layout, info: dict, sky_file: str = "sky.usda") -> tuple[list[Placement], list[Zone], dict]:
    """Every placement of the estate, in file order, plus the keep-clear zones and the cameras."""
    rng = random.Random(SEED)
    out: list[Placement] = [Placement(f[:-5], f, 0.0, 0.0, 0.0, 0.0, (1.0, 1.0, 1.0), "world")
                            for f in ("terrain.usda", "paths.usda", sky_file)]
    out[2].name = "sky"

    def take(names, default_file, fallback_key=None):
        value, source = layout.get(*names, fallback_key=fallback_key or names[0])
        return value, source, _many(value, default_file, source)

    for names, default in ((("MANSION", "HOUSE"), "mansion.usda"), (("FOUNTAIN",), "fountain.usda")):
        out += take(names, default)[2][:1]
    pile = take(("DEBRIS_PILE", "DEBRIS_PILES"), "debris_pile.usda")[2]
    cameras, _ = layout.get("CAMERAS", "CAMERA")
    zones = keep_clear_zones(layout, pile[0] if pile else None) + camera_zones(cameras)
    avoid = zones + scatter_avoid(layout)

    fence_value, _ = layout.get("FENCE", "FENCE_LINE", "FENCE_POLYLINE")
    fv = _plain(fence_value)
    runs = fence_value if isinstance(fv, (list, tuple)) and fv and isinstance(_plain(fv[0]), dict) else [fence_value]
    for run in runs:
        pts, closed = _polyline(run)
        if len(pts) >= 2:
            out += lay_fence(pts, closed, _gates(run, layout) + sidewalk_openings(pts, closed))
        else:
            _warn("FENCE has no polyline this composer can read: no fence laid")

    fixed: list[Placement] = []          # everything the layout names, before the trees and the litter
    fixed += take(("SHRUBS", "BUSHES"), "shrub_round.usda")[2]
    fixed += take(("TOPIARY", "TOPIARIES"), "topiary_cone.usda", "-")[2]
    hedge_value, hedge_src = layout.get("HEDGES", "HEDGE")
    hv = _plain(hedge_value)
    entries = hv if isinstance(hv, (list, tuple)) else list(hv.values()) if isinstance(hv, dict) and \
        not _polyline(hv)[0] else [hv]
    if entries and all(_is_vec(e) for e in entries):       # one bare polyline
        entries = [entries]
    for e in entries or []:
        pts, closed = _polyline(e)
        if len(pts) >= 2:
            ed = _plain(e)
            z = float(ed["z"]) if isinstance(ed, dict) and _is_num(ed.get("z")) else 0.0
            fixed += lay_hedge(pts, closed, rng, z=z)
        else:                                               # a single segment given as a placement
            fixed += _many(e, "hedge_segment.usda", hedge_src)
    fixed += take(("FLOWER_BEDS", "FLOWERBEDS", "BEDS"), "flower_bed.usda")[2]
    fixed += take(("FURNITURE", "GARDEN_FURNITURE"), None)[2]
    for names, default in ((("PLANTERS", "PLANTER_BOXES"), "planter_box.usda"), (("BENCHES",), "bench.usda"),
                           (("LAMP_POSTS", "LAMPS"), "lamp_post.usda"), (("URNS",), "urn.usda"),
                           (("BIRDBATHS", "BIRDBATH"), "birdbath.usda"), (("ROCKS", "BOULDERS"), "rock_big.usda"),
                           (("LOGS",), "log.usda"), (("STUMPS",), "stump.usda"), (("FERNS",), "fern.usda"),
                           (("WILD_BUSHES",), "bush_wild.usda"), (("EXTRAS", "SCENERY", "PROPS_STATIC"), None)):
        fixed += take(names, default, "-")[2]
    fixed += pile[:1]

    trees = take(("TREES",), None)[2]
    for t in trees:
        if t.file not in TREE_FILES and t.file in ASSET_INFO:
            _warn(f"TREES entry at ({t.x}, {t.y}) uses {t.file}")
    woods_value, _ = layout.get("WOODS_FLOOR", "WOODS", "WOODS_AREA")
    woods = _region(woods_value) or _region(FALLBACK["WOODS_FLOOR"])
    if "TREES" in layout.from_fallback:
        trees += scatter_trees(woods, FALLBACK["WOODS_TREES"], FALLBACK["WOODS_TRUNK_X"], rng, avoid, info,
                               out + fixed + trees)
    out += trees + fixed
    out += scatter_woods(woods, trees, avoid, info, rng, out)
    return out, zones, _plain(cameras) or {}


def name_placements(placements: list[Placement]) -> None:
    """Unique, valid prim names: the layout's own name, or <kind>_<nn> counted per asset file."""
    seen: set[str] = set()
    counters: dict[str, int] = {}
    totals: dict[str, int] = {}
    for p in placements:
        totals[p.file] = totals.get(p.file, 0) + 1
    for p in placements:
        base = _ident(p.file[:-5])
        explicit = p.name and p.name not in (base, p.kind, "tree", "hedge")
        if p.source == "world":
            name = "sky" if p.kind == "sky" else base      # /estate/sky whichever sky file is used
        elif explicit:
            name = _ident(p.name)
        elif totals[p.file] == 1:
            name = base
        else:
            counters[p.file] = counters.get(p.file, 0) + 1
            name = f"{base}_{counters[p.file]:02d}"
        while name in seen or name in ("ground_collider", "PhysicsMaterials"):
            counters[p.file] = counters.get(p.file, 0) + 1
            name = f"{base}_{counters[p.file]:02d}"
        seen.add(name)
        p.name = name


def check_keep_clear(placements: list[Placement], zones: list[Zone], info: dict) -> list[str]:
    """Pure-Python keep-clear check: every placement taller than a zone allows whose ground footprint
    (an oriented box) reaches into that zone. Returns one line per violation; empty means clear."""
    bad = []
    for p in placements:
        for z in zones:
            if z.hit(p, info):
                hx, hy, h = p.footprint(info)
                bad.append(f"{p.name} ({p.file}, {p.source}) at ({p.x:.2f}, {p.y:.2f}), footprint "
                           f"{2 * hx:.2f} x {2 * hy:.2f} m, {h:.2f} m tall, is inside the {z.label}")
    return bad


# ------------------------------------------------------------------------------------------------
# looking at the asset files that exist
# ------------------------------------------------------------------------------------------------
def inspect_asset(path: Path) -> dict:
    """defaultPrim, its type, up axis, metres per unit, and whether the root prim has its own xform ops."""
    out = {"default_prim": None, "root_type": None, "up_axis": None, "meters_per_unit": None, "root_xform": False}
    depth = 0
    root_seen = False
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for i, line in enumerate(fh):
                if len(line) > 400 and root_seen:     # array data: no prims, no braces that matter
                    continue
                s = line.strip()
                if not root_seen:
                    m = re.match(r'defaultPrim\s*=\s*"([^"]+)"', s)
                    if m:
                        out["default_prim"] = m.group(1)
                    m = re.match(r'upAxis\s*=\s*"([^"]+)"', s)
                    if m:
                        out["up_axis"] = m.group(1)
                    m = re.match(r"metersPerUnit\s*=\s*([0-9.eE+-]+)", s)
                    if m:
                        out["meters_per_unit"] = float(m.group(1))
                    m = re.match(r'(?:def|over|class)\s+(\w+)?\s*"([^"]+)"', s) if depth == 0 else None
                    if m and (out["default_prim"] is None or m.group(2) == out["default_prim"]):
                        out["root_type"] = m.group(1)
                        out["default_prim"] = out["default_prim"] or m.group(2)
                        root_seen = True
                elif depth == 1 and "xformOpOrder" in s and not re.search(r"=\s*\[\s*\]", s) and "=" in s:
                    out["root_xform"] = True
                depth += s.count("{") - s.count("}")
                if root_seen and depth == 0 and "}" in s:
                    break
    except OSError as exc:
        out["error"] = str(exc)
    return out


def refine_info(out_dir: Path) -> dict:
    """ASSET_INFO plus, for files it does not list, the bounding boxes a manifest.json in out_dir gives."""
    info = dict(ASSET_INFO)
    path = out_dir / "manifest.json"
    if not path.is_file():
        return info
    try:
        data = json.loads(path.read_text())
    except Exception:
        return info

    def walk(node):
        if isinstance(node, dict):
            bbox = node.get("bbox")
            if isinstance(bbox, dict):
                for file, box in bbox.items():
                    try:
                        lo, hi = box
                        if file not in info:
                            info[file] = (file[:-5], max(abs(lo[0]), abs(hi[0])), max(abs(lo[1]), abs(hi[1])),
                                          float(hi[2]))
                    except Exception:
                        pass
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(data)
    return info


# ------------------------------------------------------------------------------------------------
# writing estate.usda
# ------------------------------------------------------------------------------------------------
def _overs(paths: list[str], indent: str) -> str:
    """Nested `over`s that deactivate the given prims (paths below the referenced root, e.g. "dome")."""
    tree: dict = {}
    for path in paths:
        node = tree
        for part in [q for q in path.split("/") if q]:
            node = node.setdefault(_ident(part), {})
    def emit(node: dict, ind: str) -> str:
        text = ""
        for name, kids in node.items():
            if kids:
                text += f'{ind}over "{name}"\n{ind}{{\n{emit(kids, ind + "    ")}{ind}}}\n'
            else:
                text += f'{ind}over "{name}" (\n{ind}    active = false\n{ind})\n{ind}{{\n{ind}}}\n'
        return text
    return emit(tree, indent)


def _prim(p: Placement, instanceable: bool, wrap: bool, off: list[str] = ()) -> str:
    ops = (f"        double3 xformOp:translate = ({_f(p.x)}, {_f(p.y)}, {_f(p.z)})\n"
           f"        float xformOp:rotateZ = {_f(p.yaw % 360.0 if abs(p.yaw) >= 360.0 else p.yaw)}\n"
           f"        float3 xformOp:scale = ({_f(p.scale[0])}, {_f(p.scale[1])}, {_f(p.scale[2])})\n"
           '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ", "xformOp:scale"]\n')
    inst = "        instanceable = true\n" if instanceable and not off else ""
    if wrap:   # the asset's root prim has a transform of its own: keep it, one level down
        return (f'    def Xform "{p.name}"\n    {{\n{ops}\n'
                f'        def Xform "asset" (\n    {inst}            prepend references = @./{p.file}@\n        )\n'
                f'        {{\n{_overs(list(off), "            ")}        }}\n    }}\n')
    more = ("\n" + _overs(list(off), "        ")) if off else ""
    return (f'    def Xform "{p.name}" (\n{inst}        prepend references = @./{p.file}@\n    )\n'
            f"    {{\n{ops}{more}    }}\n")


def _ground_collider(rect) -> str:
    x0, x1, y0, y1 = rect
    return f'''    def Cube "ground_collider" (
        doc = "Invisible static ground for the ball, sticks and stones: a slab whose top is z = 0."
        prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
    )
    {{
        float3[] extent = [(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)]
        rel material:binding:physics = </{ROOT}/PhysicsMaterials/Ground>
        bool physics:collisionEnabled = 1
        uniform token purpose = "guide"
        double size = 1
        double3 xformOp:translate = ({_f((x0 + x1) / 2)}, {_f((y0 + y1) / 2)}, -0.5)
        float3 xformOp:scale = ({_f(x1 - x0)}, {_f(y1 - y0)}, 1)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
    }}

    def Scope "PhysicsMaterials"
    {{
        def Material "Ground" (
            prepend apiSchemas = ["PhysicsMaterialAPI"]
        )
        {{
            float physics:dynamicFriction = 0.8
            float physics:restitution = 0.15
            float physics:staticFriction = 0.9
        }}
    }}
'''


def write_estate(out_dir: Path, placements: list[Placement], ground_rect, layout_source: str,
                 deactivate: list[str] = ()) -> tuple[dict, dict]:
    """Write estate.usda with every placement whose file exists. Returns (placed per file, skipped per file).
    `deactivate` lists prims below /estate to switch off, e.g. "sky/dome"."""
    off: dict[str, list[str]] = {}
    for path in deactivate or ():
        head, _, rest = str(path).strip("/").partition("/")
        if head and rest:
            off.setdefault(_ident(head), []).append(rest)
    placed: dict[str, int] = {}
    skipped: dict[str, int] = {}
    exists: dict[str, bool] = {}
    facts: dict[str, dict] = {}
    for p in placements:
        if p.file not in exists:
            exists[p.file] = (out_dir / p.file).is_file()
            if exists[p.file]:
                facts[p.file] = inspect_asset(out_dir / p.file)
                if not facts[p.file]["default_prim"]:
                    _warn(f"{p.file} has no defaultPrim: a reference to it would be empty, skipping it")
                    exists[p.file] = False
        if exists[p.file]:
            placed[p.file] = placed.get(p.file, 0) + 1
        else:
            skipped[p.file] = skipped.get(p.file, 0) + 1
    for file, n in sorted(skipped.items()):
        _warn(f"{file} is missing from {out_dir}: skipped {n} placement(s)")
    for file, fact in sorted(facts.items()):
        if fact.get("root_type") not in ("Xform", None):
            _warn(f"{file}: root prim is a {fact['root_type']}, not an Xform")
        if fact.get("up_axis") not in ("Z", None) or fact.get("meters_per_unit") not in (1.0, None):
            _warn(f"{file}: upAxis {fact.get('up_axis')} metersPerUnit {fact.get('meters_per_unit')} (want Z, 1)")
        if fact.get("root_xform"):
            _warn(f"{file}: its root prim has xform ops of its own; kept by referencing it one level down")

    lines = [
        "#usda 1.0", "(", f'    defaultPrim = "{ROOT}"',
        f'    doc = "Kazam estate: every static thing in the scene, composed by scripts/assets/gen_zz_estate.py '
        f'from {layout_source}. Place this prop at the world origin."',
        "    metersPerUnit = 1", '    upAxis = "Z"', ")", "",
        f'def Xform "{ROOT}" (', '    kind = "assembly"', ")", "{",
    ]
    body = []
    for p in placements:
        if not exists[p.file]:
            continue
        fact = facts[p.file]
        wrap = bool(fact.get("root_xform")) or fact.get("root_type") not in ("Xform", None)
        body.append(_prim(p, placed[p.file] > 1, wrap, off.get(p.name, ())))
    if ground_rect is not None:
        body.append(_ground_collider(ground_rect))
    text = "\n".join(lines) + "\n" + "\n".join(body) + "}\n"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / FILE).write_text(text)
    return placed, skipped


# ------------------------------------------------------------------------------------------------
# preview
# ------------------------------------------------------------------------------------------------
def _camera(cameras: dict, name: str = "overview") -> tuple[tuple, tuple, float]:
    cam = FALLBACK["CAMERAS"]["overview"]
    if isinstance(cameras, dict):
        pick = cameras.get(name) or next((v for k, v in cameras.items() if name in str(k)), None)
        pick = _plain(pick)
        if isinstance(pick, dict):
            pos = next((pick[k] for k in ("position", "pos", "eye", "from") if _is_vec(pick.get(k), 3, 3)), None)
            tgt = next((pick[k] for k in ("target", "look_at", "lookat", "at", "to") if _is_vec(pick.get(k), 3, 3)), None)
            if pos and tgt:
                fov = next((float(pick[k]) for k in ("fov_deg", "fov", "hfov_deg") if _is_num(pick.get(k))), 70.0)
                return tuple(pos), tuple(tgt), fov
    return tuple(cam["position"]), tuple(cam["target"]), float(cam["fov_deg"])


def write_preview_stage(out_dir: Path, eye, target, fov_deg: float, name: str = "estate_overview",
                        extra: list[tuple[str, str, tuple]] = ()) -> Path:
    """preview/<name>.usda: the estate plus a camera like the simulator's (USD cameras look along -Z).
    `extra` adds other files at a position: (prim name, file, (x, y, z))."""
    fx, fy, fz = (target[i] - eye[i] for i in range(3))
    n = math.sqrt(fx * fx + fy * fy + fz * fz)
    fx, fy, fz = fx / n, fy / n, fz / n
    rx, ry, rz = fy, -fx, 0.0                       # forward x world up
    n = math.hypot(rx, ry)
    rx, ry = rx / n, ry / n
    ux, uy, uz = ry * fz - rz * fy, rz * fx - rx * fz, rx * fy - ry * fx
    aperture = 36.0
    focal = aperture / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    more = "".join(
        f'    def Xform "{n_}" (\n        prepend references = @../{f_}@\n    )\n    {{\n'
        f"        double3 xformOp:translate = ({_f(p_[0])}, {_f(p_[1])}, {_f(p_[2])})\n"
        '        uniform token[] xformOpOrder = ["xformOp:translate"]\n    }\n' for n_, f_, p_ in extra)
    text = f'''#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "World"
{{
    def Xform "{ROOT}" (
        prepend references = @../{FILE}@
    )
    {{
    }}
{more}
    def Camera "overview"
    {{
        float2 clippingRange = (0.2, 2000)
        float focalLength = {focal:.4f}
        float horizontalAperture = {aperture}
        float verticalAperture = {aperture * 9 / 16}
        matrix4d xformOp:transform = ( ({rx:.6f}, {ry:.6f}, {rz:.6f}, 0), ({ux:.6f}, {uy:.6f}, {uz:.6f}, 0), ({-fx:.6f}, {-fy:.6f}, {-fz:.6f}, 0), ({eye[0]}, {eye[1]}, {eye[2]}, 1) )
        uniform token[] xformOpOrder = ["xformOp:transform"]
    }}
}}
'''
    folder = out_dir / "preview"          # a subfolder: scripts/upload_assets.py packs only the top level
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.usda"
    path.write_text(text)
    return path


def render_preview(out_dir: Path, cameras: dict, width: int = 1280) -> Path | None:
    if not Path(USDRECORD).exists():
        _warn(f"{USDRECORD} not found: no preview")
        return None
    eye, target, fov = _camera(cameras)
    stage = write_preview_stage(out_dir, eye, target, fov)
    png = stage.with_suffix(".png")
    cmd = [USDRECORD, "--camera", "overview", "--imageWidth", str(width), "--complexity", "low", str(stage), str(png)]
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0 or not png.is_file():
        _warn(f"usdrecord failed ({done.returncode}): {(done.stderr or done.stdout).strip()[-400:]}")
        return None
    return png


# ------------------------------------------------------------------------------------------------
# the generator entry points
# ------------------------------------------------------------------------------------------------
def pick_sky(out_dir: Path | None, layout: Layout, plain: bool = False) -> str:
    """sky_rtx.usda (sky.usda plus the OmniPBR emission RTX needs for a bright sky dome) when it was
    generated, unless estate.SKY_FILE or `plain` says otherwise; sky.usda is the fallback."""
    wanted = getattr(layout.est, "SKY_FILE", None) if layout.est is not None else None
    if isinstance(wanted, str) and wanted.endswith(".usda"):
        return wanted
    if not plain and out_dir is not None and (out_dir / "sky_rtx.usda").is_file() \
            and (out_dir / "sky.usda").is_file():
        return "sky_rtx.usda"
    return "sky.usda"


def plan(out_dir: Path | None = None, plain_sky: bool = False):
    """(placements, zones, cameras, layout, info) without writing anything."""
    del _WARNINGS[:]
    layout = Layout(load_estate())
    info = refine_info(out_dir) if out_dir else dict(ASSET_INFO)
    placements, zones, cameras = compose(layout, info, pick_sky(out_dir, layout, plain_sky))
    name_placements(placements)
    return placements, zones, cameras, layout, info


def build(out_dir, ground_collider: bool | None = None, strict: bool = False, plain_sky: bool = False,
          deactivate: list[str] | None = None) -> dict:
    """Write estate.usda into out_dir and return its manifest entry."""
    out_dir = Path(out_dir)
    placements, zones, cameras, layout, info = plan(out_dir, plain_sky)
    if deactivate is None:
        wanted = getattr(layout.est, "ESTATE_DEACTIVATE", None) if layout.est is not None else None
        deactivate = [str(v) for v in wanted] if isinstance(wanted, (list, tuple)) else []
    if ground_collider is None:
        ground_collider = bool(getattr(layout.est, "GROUND_COLLIDER", True)) if layout.est is not None else True
    ground_value, _ = layout.get("GROUND", "GROUND_RECT", "ESTATE_BOUNDS", fallback_key="-")
    reg = _region(ground_value) if ground_value is not None else None
    ground = (min(p[0] for p in reg), max(p[0] for p in reg), min(p[1] for p in reg), max(p[1] for p in reg)) \
        if reg else GROUND
    ground = (min(ground[0], GROUND[0]) - 5.0, max(ground[1], GROUND[1]) + 5.0,
              min(ground[2], GROUND[2]) - 5.0, max(ground[3], GROUND[3]) + 5.0)
    violations = check_keep_clear(placements, zones, info)
    for v in violations:
        _warn("keep-clear: " + v)
    source = "src/kazam/estate.py" if layout.est is not None else "the composer's fallback layout"
    placed, skipped = write_estate(out_dir, placements, ground if ground_collider else None, source, deactivate)

    by_kind: dict[str, int] = {}
    for p in placements:
        if p.file in placed:
            by_kind[p.kind] = by_kind.get(p.kind, 0) + 1
    by_source: dict[str, int] = {}
    for p in placements:
        if p.file in placed:
            by_source[p.source] = by_source.get(p.source, 0) + 1
    path = out_dir / FILE
    entry = {
        "files": [FILE],
        "root_prim": f"/{ROOT}",
        "origin": "world origin; place the prop at [0, 0, 0] with no rotation",
        "bytes": path.stat().st_size,
        "placed": sum(placed.values()),
        "counts": dict(sorted(by_kind.items())),
        "by_file": dict(sorted(placed.items())),
        "by_source": dict(sorted(by_source.items())),
        "instanced": sorted(f for f, n in placed.items() if n > 1),
        "missing": sorted(skipped),
        "skipped_placements": sum(skipped.values()),
        "ground_collider": bool(ground_collider),
        "sky": next((p.file for p in placements if p.kind == "sky" and p.file in placed), None),
        "deactivated": [f"/{ROOT}/{d.strip('/')}" for d in deactivate],
        "layout": {"estate_py": layout.est is not None, "from_estate": sorted(set(layout.from_estate)),
                   "from_fallback": sorted(set(n for n in layout.from_fallback if n != "-"))},
        "keep_clear": {"zones": [z.label for z in zones], "violations": violations},
        "warnings": list(_WARNINGS),
    }
    if strict and violations:
        raise SystemExit(f"[estate] {len(violations)} keep-clear violation(s)")
    return entry


generate = build   # either name, whichever scripts/build_assets.py looks for


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO / "build" / "estate-assets")
    ap.add_argument("--check", action="store_true", help="exit 1 if a placement breaks a keep-clear rule")
    ap.add_argument("--list", action="store_true", help="print every placement")
    ap.add_argument("--preview", action="store_true", help="render preview/estate_overview.png with usdrecord")
    ap.add_argument("--no-ground-collider", action="store_true", help="leave the invisible ground slab out")
    ap.add_argument("--plain-sky", action="store_true",
                    help="reference sky.usda even when sky_rtx.usda (its OmniPBR variant for RTX) exists")
    ap.add_argument("--deactivate", action="append", metavar="CHILD/PRIM",
                    help='switch a prim of a placed asset off, e.g. "sky/dome" or "sky/far_ground" (repeatable)')
    args = ap.parse_args(argv)
    entry = build(args.out, ground_collider=False if args.no_ground_collider else None, plain_sky=args.plain_sky,
                  deactivate=args.deactivate)
    if args.list:
        placements = plan(args.out, args.plain_sky)[0]
        for p in placements:
            print(f"  {p.name:24s} {p.file:22s} ({p.x:8.2f}, {p.y:8.2f}, {p.z:5.2f}) yaw {p.yaw:7.1f} "
                  f"scale {p.scale[0]:.2f} {p.source}")
    print(json.dumps({k: v for k, v in entry.items() if k != "warnings"}, indent=2))
    print(f"[estate] wrote {args.out / FILE}: {entry['placed']} placements, "
          f"{len(entry['missing'])} asset file(s) missing, {len(entry['keep_clear']['violations'])} keep-clear "
          f"violation(s)")
    if args.preview:
        cameras = plan(args.out, args.plain_sky)[2]
        png = render_preview(args.out, cameras)
        if png:
            print(f"[estate] preview: {png}")
    if args.check and entry["keep_clear"]["violations"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
