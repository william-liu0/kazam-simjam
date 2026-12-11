"""Kinematics of the roof arm: a UR20 on the mower roof with a 0.25 m two-in-one tool (picker + string trimmer).

Pure Python, standard library only. Everything is in metres and degrees unless a name says otherwise.

Sign conventions (all of them, so nobody has to guess):
- Base axes: the mower's base_link, the midpoint of the rear axle on the ground. x forward, y left, z up.
  Every (x, y, z) taken or returned here is in base axes, z measured from the ground.
- The arm's DH base frame IS the arm_mount frame: origin scene.ARM_MOUNT = (0.64, -0.40, 1.3955), axes parallel
  to base axes (no extra rotation). Mount plane = z 1.3955 (the top of the steel plate on the roof).
- Joint order and names: q1 shoulder_pan, q2 shoulder_lift, q3 elbow, q4 wrist_1, q5 wrist_2, q6 wrist_3.
  Angles are degrees in (-180, 180], the range the poses verified on the live machine use.
- Standard UR Denavit-Hartenberg convention, T_i = Rz(q_i) Tz(d_i) Tx(a_i) Rx(alpha_i), with
  d1 = 0.2363, a2 = -0.8620, a3 = -0.7287, d4 = 0.2010, d5 = 0.1593, d6 = 0.1543, alpha = (90, 0, 0, 90, -90, 0).
  Joint zero = Isaac's UR20 joint zero (confirmed by the four verified poses below).
- Pan: the upper arm points along azimuth q1 + 180 degrees (azimuth measured from base +x toward +y), because
  a2 is negative. q1 = 76.3 points the arm at azimuth 256.3 (mostly -y, the mower's right side).
- Lift / elbow: q2 > 0 tips the upper arm BELOW horizontal; q2 < 0 raises it. q2 + q3 is the forearm's angle
  below horizontal. q3 > 0 is the "elbow up" (elbow outboard, above the wrist) branch; every verified pose uses it.
- Tool down: the tool points straight down (-z) exactly when q5 = 90 and q2 + q3 + q4 = 90.
  Then the tool tip lies at in-plane radius r_w1 - d5 and lateral offset +d4 (counter-clockwise, seen from
  above) from the arm plane, where r_w1 = 0.8620 cos q2 + 0.7287 cos(q2 + q3) is the wrist-1 centre's horizontal
  distance from the shoulder axis; its azimuth from the mount axis is q1 + 180 + atan2(d4, r_w1 - d5); its height
  is mount + d1 - (0.8620 sin q2 + 0.7287 sin(q2 + q3)) - d6 - 0.25. q6 does not move the tip; it only turns
  the tool about its own axis: the flange x axis then points along azimuth q1 - 90 - q6.
- Tool tip = flange origin + 0.25 m along the flange z axis. It is the pick point and the trimmer head.
- Heights named "height_above_ground" are tool-tip z; "height_above_roof" is tip z minus ROOF_Z (1.38).

Path rule (every path helper obeys it; clearance_report() checks it numerically):
  1. Down at the side, the tool only moves vertically: hover -> grasp/release -> hover at one (x, y), and q1 is
     the same in all three (q1 depends only on the target's x, y).
  2. The tool never changes (x, y) between the side and the roof while it is low. It first rises at the side to
     TRANSIT_Z (0.30 m above the roof, more when it holds something), swings at that height to the roof slot,
     and only then descends onto the roof (and the reverse on the way back).
  The simulator moves between waypoints by linear interpolation in joint space; q5 and q2 + q3 + q4 stay
  constant along every move between two tool-down poses, so the tool keeps pointing down all the way.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from .scene import ARM_MOUNT, BODY_HALF_W, BODY_X, TRAY, TRIM_TOOL

# ---- UR20 geometry (metres) ----
D1, A2, A3, D4, D5, D6 = 0.2363, -0.8620, -0.7287, 0.2010, 0.1593, 0.1543
TOOL_LEN = 0.25
L2, L3 = -A2, -A3                      # upper arm and forearm lengths
DH: List[Tuple[float, float, float]] = [   # (d, a, alpha_deg) per joint, standard UR convention
    (D1, 0.0, 90.0), (0.0, A2, 0.0), (0.0, A3, 0.0), (D4, 0.0, 90.0), (D5, 0.0, -90.0), (D6, 0.0, 0.0)]
MOUNT = tuple(ARM_MOUNT)               # (0.64, -0.40, 1.3955) in base axes
ROOF_Z = TRAY[2]                       # 1.38: the flat roof the tray sits on

# ---- the four poses verified on the live machine (degrees) ----
TRIM_JOINTS = [76.3, 28.9, 42.7, 18.4, 90.0, -23.7]      # tip at (0.64, -1.25), 0.12 m up, pointing down
HOVER_JOINTS = [76.3, 4.0, 76.1, 9.9, 90.0, -23.7]       # same spot, 0.45 m up
DROP_JOINTS = [-50.5, -69.4, 111.6, 47.8, 90.0, -25.5]   # tip over TRAY (0.05, 0.0), ~0.165 m above the roof
STOW_JOINTS = [-60.0, 0.0, 170.0, 60.0, 0.0, 0.0]        # folded flat over the roof
POSES: Dict[str, List[float]] = {"trim": TRIM_JOINTS, "hover": HOVER_JOINTS, "drop": DROP_JOINTS,
                                 "stow": STOW_JOINTS}

TRIM_HEIGHT = 0.12                     # tip height above ground in the trim / pick pose
HOVER_HEIGHT = 0.45                    # tip height above ground in the hover pose
DROP_HEIGHT_ABOVE_ROOF = 0.165         # tip height above the roof in the drop pose
TRIM_WRIST3 = -23.7
DROP_WRIST3 = -25.5
SIDE_XY = (TRIM_TOOL[0], TRIM_TOOL[1])  # (0.64, -1.25): the side spot of the verified poses
GRASP_GAP = 0.03                       # tip stops this far above the top of the thing it picks
HOVER_ABOVE_TOP = 0.15                 # hover at least this far above an object's top
TRANSIT_ABOVE_ROOF = 0.30              # tip height above the roof for every side <-> roof swing
TRANSIT_Z = ROOF_Z + TRANSIT_ABOVE_ROOF
HELD_MARGIN = 0.05                     # keep a held object's bottom this far above what it swings over
TRAY_MIN_RADIUS = 0.35                 # practical: closer than this to the mount axis the wrist meets the arm's base

ELBOWS = ("auto", "up", "down")


# ---------------------------------------------------------------- small helpers
def _wrap(deg: float) -> float:
    """Angle in (-180, 180]."""
    a = math.fmod(deg + 180.0, 360.0)
    if a <= 0.0:
        a += 360.0
    return a - 180.0


def _matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def _dh(theta_deg: float, d: float, a: float, alpha_deg: float):
    t, al = math.radians(theta_deg), math.radians(alpha_deg)
    ct, st, ca, sa = math.cos(t), math.sin(t), math.cos(al), math.sin(al)
    return [[ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0]]


def fk_frames(joints_deg: Sequence[float]):
    """4x4 transforms of DH frames 0..6 in base axes (frame 0 = the mount)."""
    if len(joints_deg) != 6:
        raise ValueError(f"need 6 joint angles, got {len(joints_deg)}")
    T = [[1.0, 0.0, 0.0, MOUNT[0]], [0.0, 1.0, 0.0, MOUNT[1]], [0.0, 0.0, 1.0, MOUNT[2]], [0.0, 0.0, 0.0, 1.0]]
    frames = [T]
    for q, (d, a, al) in zip(joints_deg, DH):
        T = _matmul(T, _dh(float(q), d, a, al))
        frames.append(T)
    return frames


def tip_from_joints(joints_deg: Sequence[float]) -> Tuple[float, float, float]:
    """Tool tip (x, y, z) in base axes, by full forward kinematics (any joints, not only tool-down)."""
    T = fk_frames(joints_deg)[6]
    return tuple(T[i][3] + TOOL_LEN * T[i][2] for i in range(3))


def tool_axis(joints_deg: Sequence[float]) -> Tuple[float, float, float]:
    """Unit vector the tool points along (flange z axis), base axes. (0, 0, -1) is straight down."""
    T = fk_frames(joints_deg)[6]
    return (T[0][2], T[1][2], T[2][2])


def chain_points(joints_deg: Sequence[float]) -> List[Tuple[float, float, float]]:
    """Points on the arm's centre line (joint axes): shoulder, elbow, wrist 1, wrist 2, wrist 3, flange, tip.
    The real links are offset along the joint axes from this line; use it only as a rough self-check."""
    F = fk_frames(joints_deg)
    pts = [tuple(F[k][i][3] for i in range(3)) for k in range(1, 7)]
    pts.append(tip_from_joints(joints_deg))
    return pts


# ---------------------------------------------------------------- inverse kinematics (tool pointing down)
def tool_down_joints(x: float, y: float, z: float, wrist3_deg: float = TRIM_WRIST3, elbow: str = "auto",
                     tool_yaw_deg: Optional[float] = None) -> List[float]:
    """Joint angles (degrees) that put the tool tip at base (x, y, z) with the tool pointing straight down.

    elbow: "up" (q3 > 0, elbow outboard and high; both the side poses and the roof poses verified on the machine
    use it), "down" (q3 < 0; it drops the elbow into the body at the side and into the roof over it, so never use
    it on this mower), or "auto" = "up". (One could expect a different branch over the roof: there is none. The
    sign of q2 just follows the target: q2 > 0 for low side targets, q2 < 0 over the roof.)
    wrist3_deg sets q6 (it only turns the tool about its axis); tool_yaw_deg, if given, overrides it so that the
    flange x axis points along that azimuth in base axes (q6 = q1 - 90 - yaw).
    Raises ValueError with the reason when the point is out of reach.
    """
    if elbow not in ELBOWS:
        raise ValueError(f"elbow must be one of {ELBOWS}, got {elbow!r}")
    px, py, pz = x - MOUNT[0], y - MOUNT[1], z - MOUNT[2]
    R = math.hypot(px, py)
    if R <= D4 + 1e-9:
        raise ValueError(f"tool-down target ({x:.3f}, {y:.3f}, {z:.3f}) is out of reach: it is {R:.3f} m from the "
                         f"arm's mount axis, the wrist offset d4 makes {D4:.3f} m the minimum")
    rho = math.sqrt(R * R - D4 * D4)            # in-plane radius of the tip
    q1 = math.degrees(math.atan2(py, px)) - 180.0 - math.degrees(math.atan2(D4, rho))
    r = rho + D5                                # wrist-1 centre: horizontal distance from the shoulder axis
    dep = D1 - (pz + D6 + TOOL_LEN)             # wrist-1 centre: depth below the shoulder
    dist = math.hypot(r, dep)
    c3 = (r * r + dep * dep - L2 * L2 - L3 * L3) / (2.0 * L2 * L3)
    if c3 > 1.0 + 1e-12 or c3 < -1.0 - 1e-12:
        lim = "beyond the arm's full stretch" if c3 > 1.0 else "inside the arm's folded limit"
        raise ValueError(f"tool-down target ({x:.3f}, {y:.3f}, {z:.3f}) is out of reach: the wrist-1 centre would "
                         f"be {dist:.3f} m from the shoulder, {lim} ({abs(L2 - L3):.3f}..{L2 + L3:.3f} m)")
    c3 = max(-1.0, min(1.0, c3))
    q3 = math.acos(c3) if elbow in ("auto", "up") else -math.acos(c3)
    q2 = math.atan2(dep, r) - math.atan2(L3 * math.sin(q3), L2 + L3 * math.cos(q3))
    q2d, q3d = math.degrees(q2), math.degrees(q3)
    q4 = 90.0 - q2d - q3d
    q6 = wrist3_deg if tool_yaw_deg is None else q1 - 90.0 - tool_yaw_deg
    return [round(_wrap(v), 4) for v in (q1, q2d, q3d, q4, 90.0, q6)]


def reachable(x: float, y: float, z: float, elbow: str = "auto") -> bool:
    """True when the tool tip can be put at base (x, y, z) pointing straight down."""
    try:
        tool_down_joints(x, y, z, elbow=elbow)
        return True
    except ValueError:
        return False


def max_side_reach(z: float, margin: float = 0.0) -> float:
    """Largest horizontal distance from the mount axis at which the tool tip can be at height z pointing down.
    margin shortens the full stretch (L2 + L3) to stay off the straight-arm singularity. 0.0 when z is out of
    reach at any distance."""
    dep = D1 - (z - MOUNT[2] + D6 + TOOL_LEN)
    lmax = L2 + L3 - margin
    if abs(dep) >= lmax:
        return 0.0
    rho = math.sqrt(lmax * lmax - dep * dep) - D5
    return math.hypot(rho, D4) if rho > 0 else 0.0


def side_lateral_limit(z: float, forward: float = SIDE_XY[0], margin: float = 0.0) -> float:
    """Most negative base y (farthest right) the tip can reach at height z, at base x = forward."""
    R = max_side_reach(z, margin)
    dx = forward - MOUNT[0]
    if R <= abs(dx):
        raise ValueError(f"height {z:.3f} m at x {forward:.3f} is out of reach")
    return MOUNT[1] - math.sqrt(R * R - dx * dx)


# ---------------------------------------------------------------- convenience poses
def side_pick(height_above_ground: float, lateral: float = SIDE_XY[1], forward: float = SIDE_XY[0],
              wrist3_deg: float = TRIM_WRIST3) -> List[float]:
    """Tool down at base (forward, lateral), tip height_above_ground. side_pick(0.12) is the trim pose,
    side_pick(0.45) the hover pose."""
    return tool_down_joints(forward, lateral, height_above_ground, wrist3_deg=wrist3_deg)


def tray_pose(slot_xy: Sequence[float] = TRAY[:2], height_above_roof: float = DROP_HEIGHT_ABOVE_ROOF,
              wrist3_deg: float = DROP_WRIST3) -> List[float]:
    """Tool down over a roof slot (base x, y), tip height_above_roof over the roof (z 1.38).
    tray_pose() is the verified drop pose."""
    return tool_down_joints(slot_xy[0], slot_xy[1], ROOF_Z + height_above_roof, wrist3_deg=wrist3_deg)


def tray_slot_limits(height_above_roof: float = DROP_HEIGHT_ABOVE_ROOF, margin: float = 0.0) -> Tuple[float, float]:
    """(min, max) horizontal distance from the mount axis for a tool-down roof slot at that height. The minimum is
    the practical TRAY_MIN_RADIUS (the tool would meet the arm's own base closer in), not the geometric d4."""
    return TRAY_MIN_RADIUS, max_side_reach(ROOF_Z + height_above_roof, margin)


def _transit_z(held_height: float) -> float:
    return max(TRANSIT_Z, ROOF_Z + held_height + 0.25)   # the beacon tops out at 1.63, 0.25 above the roof


def side_transit(lateral: float = SIDE_XY[1], forward: float = SIDE_XY[0], held_height: float = 0.0,
                 wrist3_deg: float = TRIM_WRIST3) -> List[float]:
    """Tool down at the side spot, high enough to swing over the roof (rule 2)."""
    return tool_down_joints(forward, lateral, _transit_z(held_height), wrist3_deg=wrist3_deg)


def roof_transit(slot_xy: Sequence[float] = TRAY[:2], held_height: float = 0.0,
                 wrist3_deg: float = DROP_WRIST3) -> List[float]:
    """Tool down over a roof slot at transit height: the safe pose before descending onto the roof."""
    return tool_down_joints(slot_xy[0], slot_xy[1], _transit_z(held_height), wrist3_deg=wrist3_deg)


# ---------------------------------------------------------------- paths (lists of joint waypoints)
def ground_pick_path(object_top: float, lateral: float = SIDE_XY[1], forward: float = SIDE_XY[0],
                     wrist3_deg: float = TRIM_WRIST3) -> List[List[float]]:
    """[hover, grasp, hover] over an object at base (forward, lateral) whose top is object_top above the ground.
    Grasp = tip GRASP_GAP above the top; hover = max(HOVER_HEIGHT, top + HOVER_ABOVE_TOP). Start it with the
    arm at the side (trim, hover or side_transit), never straight from the roof (rule 2)."""
    hover_z = max(HOVER_HEIGHT, object_top + HOVER_ABOVE_TOP)
    hover = side_pick(hover_z, lateral, forward, wrist3_deg)
    grasp = side_pick(object_top + GRASP_GAP, lateral, forward, wrist3_deg)
    return [hover, grasp, list(hover)]


def tray_drop_path(slot_xy: Sequence[float] = TRAY[:2], held_height: float = 0.0,
                   from_xy: Sequence[float] = SIDE_XY, wrist3_deg: float = DROP_WRIST3) -> List[List[float]]:
    """[side transit, roof transit, drop] from the side spot from_xy (where the arm hovers after a pick) to a
    roof slot. held_height = how far the held thing hangs below the tip; the drop height is then raised so
    its bottom stays HELD_MARGIN above the roof (verified drop height when nothing big is held)."""
    h = max(DROP_HEIGHT_ABOVE_ROOF, held_height + HELD_MARGIN)
    return [side_transit(from_xy[1], from_xy[0], held_height),
            roof_transit(slot_xy, held_height, wrist3_deg),
            tray_pose(slot_xy, h, wrist3_deg)]


def tray_regrab_path(slot_xy: Sequence[float] = TRAY[:2], thickness: float = 0.05,
                     wrist3_deg: float = DROP_WRIST3) -> List[List[float]]:
    """[roof transit, grasp, roof transit] to pick an item of the given thickness lying on the roof (z 1.38) at
    a slot: the grasp puts the tip GRASP_GAP above its top. Start it from stow or any roof pose."""
    up = roof_transit(slot_xy, thickness, wrist3_deg)
    grasp = tray_pose(slot_xy, thickness + GRASP_GAP, wrist3_deg)
    return [up, grasp, list(up)]


def ground_place_path(release_height: float, lateral: float = SIDE_XY[1], forward: float = SIDE_XY[0],
                      held_height: float = 0.0, wrist3_deg: float = TRIM_WRIST3,
                      via_transit: bool = True) -> List[List[float]]:
    """[side transit, hover, release, hover] to set something down at base (forward, lateral).
    release_height = tip height at the release (for a held object: its height + GRASP_GAP). The leading
    transit makes it safe to call from the roof (rule 2). via_transit=False drops it ([hover, release, hover]):
    only for a move from another side spot, hover to hover, both outside the body (e.g. nudging a ball aside);
    clearance_report() checks that case too."""
    hover_z = max(HOVER_HEIGHT, release_height + HOVER_ABOVE_TOP)
    hover = side_pick(hover_z, lateral, forward, wrist3_deg)
    path = [hover, side_pick(release_height, lateral, forward, wrist3_deg), list(hover)]
    return ([side_transit(lateral, forward, held_height, wrist3_deg)] + path) if via_transit else path


def unstow_path(lateral: float = SIDE_XY[1], forward: float = SIDE_XY[0],
                wrist3_deg: float = TRIM_WRIST3) -> List[List[float]]:
    """[roof transit, side transit, hover]: from STOW to the side. The direct STOW -> trim / hover move of the
    live mission swings the wrist through the roof shell (see clearance_report); this route keeps it out."""
    return [roof_transit(), side_transit(lateral, forward, 0.0, wrist3_deg),
            side_pick(HOVER_HEIGHT, lateral, forward, wrist3_deg)]


def stow_path(from_side: bool = True, lateral: float = SIDE_XY[1], forward: float = SIDE_XY[0],
              slot_xy: Sequence[float] = TRAY[:2]) -> List[List[float]]:
    """Back to STOW: from the side [side transit, roof transit, stow], from a roof pose [roof transit, stow]."""
    tail = [roof_transit(slot_xy), list(STOW_JOINTS)]
    return ([side_transit(lateral, forward)] + tail) if from_side else tail


def trim_path(lateral: float = SIDE_XY[1], forward: float = SIDE_XY[0],
              height_above_ground: float = TRIM_HEIGHT) -> List[List[float]]:
    """[hover, trim] to lower the trimmer head beside the body."""
    return [side_pick(HOVER_HEIGHT, lateral, forward), side_pick(height_above_ground, lateral, forward)]


# ---------------------------------------------------------------- the body, for the clearance self-check
def _shell_top(x: float, y: float) -> Optional[float]:
    """The body shell (superellipsoid upper half of scripts/gen_mower.py, XL variant): its top z at (x, y)."""
    xc, z0, a, b, c, e1, e2 = 0.99, 0.72, 1.41, 0.715, 0.66, 0.35, 0.5
    r = (abs((x - xc) / a) ** (2 / e2) + abs(y / b) ** (2 / e2)) ** (e2 / e1)
    return None if r >= 1 else z0 + c * (1 - r) ** (e1 / 2)


# (x0, x1, y0, y1, top) boxes and (cx, cy, radius, top) cylinders: the XL parts that stick up, from gen_mower.py
_BOXES = [(-0.32, 2.08, -0.59, 0.59, 0.78),          # chassis
          (2.02, 2.46, 0.53, 0.74, 0.59), (2.02, 2.46, -0.74, -0.53, 0.59),     # casters and forks
          (0.60, 1.65, -1.03, 1.03, 0.235),          # deck
          (0.55, 1.73, -1.08, 1.08, 0.12),           # rollers
          (2.24, 2.48, -0.715, 0.715, 0.75),         # bumper
          (2.31, 2.37, 0.2675, 0.6125, 1.1325), (2.31, 2.37, -0.6125, -0.2675, 1.1325),   # headlights
          (1.767, 1.913, 0.537, 0.563, 1.40), (1.767, 1.913, -0.563, -0.537, 1.40),     # grab handles
          (0.007, 0.153, 0.537, 0.563, 1.392), (0.007, 0.153, -0.563, -0.537, 1.392),
          (0.49, 0.79, -0.55, -0.25, 1.3955)]        # arm mount plate
_CYLS = [(1.63, -0.08, 0.105, 1.515),                # lidar
         (0.48, 0.26, 0.045, 1.63),                  # beacon
         (1.15, 0.29, 0.05, 1.435),                  # e-stop
         (2.2007, 0.585, 0.03, 1.092), (2.2007, -0.585, 0.03, 1.092)]           # eye cameras


def in_footprint(x: float, y: float) -> bool:
    return BODY_X[0] <= x <= BODY_X[1] and abs(y) <= BODY_HALF_W


def body_top(x: float, y: float) -> float:
    """Highest point of the mower body at base (x, y); 0.0 (the ground) outside every part."""
    top = 0.0
    s = _shell_top(x, y)
    if s is not None:
        top = s
    for x0, x1, y0, y1, t in _BOXES:
        if x0 <= x <= x1 and y0 <= y <= y1:
            top = max(top, t)
    for cx, cy, rad, t in _CYLS:
        if math.hypot(x - cx, y - cy) <= rad:
            top = max(top, t)
    if abs(x) < 0.52 and 0.62 <= abs(y) <= 0.98:     # rear tyres: radius 0.52, axle at x 0, z 0.52, along y
        top = max(top, 0.52 + math.sqrt(0.52 * 0.52 - x * x))
    return top


def simple_box_top(x: float, y: float) -> float:
    """The cruder body model: 1.38 over the whole footprint for x <= 1.4, the shell's centre line in front."""
    if not in_footprint(x, y):
        return 0.0
    return ROOF_Z if x <= 1.4 else max(0.75, _shell_top(x, 0.0) or 0.0)


def interpolate(path: Sequence[Sequence[float]], step_deg: float = 5.0) -> List[List[float]]:
    """Joint-space samples along a path, no joint moving more than step_deg between samples (endpoints kept)."""
    out = [list(map(float, path[0]))]
    for a, b in zip(path, path[1:]):
        n = max(1, math.ceil(max(abs(float(bj) - float(aj)) for aj, bj in zip(a, b)) / step_deg))
        for k in range(1, n + 1):
            out.append([float(aj) + (float(bj) - float(aj)) * k / n for aj, bj in zip(a, b)])
    return out


def path_clearance(path: Sequence[Sequence[float]], held_height: float = 0.0, step_deg: float = 5.0,
                   top=body_top) -> Dict[str, object]:
    """Sample a path and measure the tool tip (minus held_height, the hanging object) against the body.
    over_body: min height above the body top for samples inside the footprint (None if none);
    above_ground: min height above the ground outside the footprint; chain_over_body: the same for the arm's
    centre line (elbow .. flange), a rough self-collision hint."""
    over, ground, chain, worst = None, None, None, None
    for q in interpolate(path, step_deg):
        x, y, z = tip_from_joints(q)
        z -= held_height
        if in_footprint(x, y):
            c = z - top(x, y)
            if over is None or c < over:
                over, worst = c, (round(x, 3), round(y, 3), round(z, 3))
        else:
            ground = z if ground is None else min(ground, z)
        for px, py, pz in chain_points(q)[1:6]:
            if in_footprint(px, py):
                c = pz - top(px, py)
                chain = c if chain is None else min(chain, c)
    return {"over_body": over, "worst_tip": worst, "above_ground": ground, "chain_over_body": chain}


ALLOWED_EMPTY = 0.05                   # an empty tool tip stays at least this far above the body during moves


def _report_paths() -> List[Tuple[str, List[List[float]], float, float]]:
    """(name, waypoints, held height, allowed min over body) for the standard sequences. held height = how far
    below the tip the held thing's bottom hangs (its height + the grasp gap); the check then follows that bottom."""
    stick, ball = 0.04, 0.22                       # a stick 0.04 m thick, a soccer ball 0.22 m across
    regrab = tray_regrab_path(TRAY[:2], stick)
    return [
        ("reference, the live mission's direct moves: stow -> trim -> hover -> drop -> stow",
         [STOW_JOINTS, TRIM_JOINTS, HOVER_JOINTS, DROP_JOINTS, STOW_JOINTS], 0.0, ALLOWED_EMPTY),
        ("trim: unstow -> trim -> hover -> stow",
         [STOW_JOINTS] + unstow_path() + trim_path()[1:] + [HOVER_JOINTS] + stow_path(True), 0.0, ALLOWED_EMPTY),
        ("stick to tray, empty-tip check: hover -> pick -> drop -> stow",
         [HOVER_JOINTS] + ground_pick_path(stick) + tray_drop_path(held_height=stick) + stow_path(False),
         0.0, ALLOWED_EMPTY),
        ("stick to tray, held: lift -> drop (stick bottom tracked)",
         ground_pick_path(stick)[1:] + tray_drop_path(held_height=stick), stick + GRASP_GAP, HELD_MARGIN),
        ("soccer ball, held: pick at (0.64, -1.30) -> set down at (0.20, -1.40), side to side",
         ground_pick_path(ball, -1.30)[1:] + ground_place_path(ball + GRASP_GAP, -1.40, 0.20, ball, via_transit=False)[:2],
         ball + GRASP_GAP, HELD_MARGIN),
        ("tray to woods, empty-tip check: stow -> regrab at tray -> place at side -> stow",
         [STOW_JOINTS] + regrab + ground_place_path(stick + GRASP_GAP) + stow_path(True), 0.0, stick + GRASP_GAP - 0.005),
        ("tray to woods, held: lift off the roof -> set down at the side (stick bottom tracked)",
         regrab[1:] + ground_place_path(stick + GRASP_GAP, held_height=stick)[:3], stick + GRASP_GAP, -0.005),
    ]


def clearance_report(step_deg: float = 5.0) -> List[Dict[str, object]]:
    """Self-check: sample each standard path at step_deg joint interpolation (what the simulator does between
    waypoints) and report the tool tip's lowest height over the body (and over the ground outside it).
    over_body: tip (or held bottom) height above the body top, inside the footprint x -0.52..2.48, |y| <= 1.08,
    with the body modelled part by part from gen_mower.py (shell, tyres, lidar, beacon...); over_simple_box: the
    same against the crude model (1.38 over the whole footprint for x <= 1.4); chain_over_body: the same for the
    arm's centre line (elbow, wrists, flange). ok = over_body >= allowed (ALLOWED_EMPTY for an empty tip, the
    grasp gap where the path grasps on the roof, HELD_MARGIN for a held object), nothing below the ground and the
    arm's centre line never inside the body. The first row (the live mission's direct moves) is a reference and
    is expected to fail: its stow -> trim move swings the wrist through the roof and hover -> drop passes the
    tip ~6 cm through the right rear tyre."""
    rows = []
    for name, path, held, allowed in _report_paths():
        c = path_clearance(path, held, step_deg)
        simple = path_clearance(path, held, step_deg, top=simple_box_top)["over_body"]
        over, ground, chain = c["over_body"], c["above_ground"], c["chain_over_body"]
        ok = ((over is None or over >= allowed) and (ground is None or ground >= -0.001)
              and (chain is None or chain >= 0.0))
        rows.append({"path": name, "waypoints": len(path), "over_body": over, "worst_tip": c["worst_tip"],
                     "over_simple_box": simple, "above_ground": ground, "chain_over_body": chain,
                     "allowed": allowed, "ok": ok})
    return rows


def _fmt(v) -> str:
    return "   -  " if v is None else f"{v:+.3f}"


if __name__ == "__main__":   # python -m kazam.armposes
    for n, q in POSES.items():
        x, y, z = tip_from_joints(q)
        print(f"{n:6s} tip ({x:+.3f}, {y:+.3f}, {z:.3f})  axis {tuple(round(v, 3) for v in tool_axis(q))}")
    for zz in (0.12, 0.25):
        print(f"max side reach at z {zz:.2f}: {max_side_reach(zz):.3f} m  (lateral limit y {side_lateral_limit(zz):.3f})")
    print("min over body / simple box / above ground / chain:")
    for r in clearance_report():
        print(f"{'ok ' if r['ok'] else 'BAD'} {_fmt(r['over_body'])} {_fmt(r['over_simple_box'])} "
              f"{_fmt(r['above_ground'])} {_fmt(r['chain_over_body'])}  {r['path']}  worst {r['worst_tip']}")
