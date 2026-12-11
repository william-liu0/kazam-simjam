"""The scene, shared by the machine-config builder and the test. Metres, world frame.

The mower spawns at the world origin facing +x. Its base_link is the midpoint of
the rear axle, on the ground. It mows four stripes, working from the far side of
the lawn toward the sidewalk (-y), then trims the lawn edge along the sidewalk.

        y
        ^      stripe 0 (base y =  0.00)  ----->  +x
        |      stripe 1 (base y = -1.88)  <-----
        |      stripe 2 (base y = -3.76)  ----->
        |      stripe 3 (base y = -5.64)  <-----
        |      ================================  lawn edge, y = EDGE_Y
        |      sidewalk
        +-----------------------------------------> x
"""

# ---- the robot, in base_link axes (x forward, y left, z up) ----
BODY_X = (-0.52, 2.48)        # rear and front of the body
BODY_HALF_W = 1.08
DECK_X = (0.60, 1.65)         # the cutting deck sits under the front half
DECK_HALF_W = 0.99            # 78-inch cut
ARM_MOUNT = (0.64, -0.40, 1.3955)   # the arm_mount link of the URDF: roof, right of centre
TRIM_TOOL = (0.64, -1.25)     # where the tool tip hangs in the trim / pick pose: right of the body
TRIM_RADIUS = 0.25            # string-trimmer swath radius
TRAY = (0.05, 0.0, 1.38)      # where the arm drops debris: the flat roof behind the arm

# ---- the mowing plan ----
STRIPE_PITCH = 1.88
N_STRIPES = 4
STRIPE_Y = [-STRIPE_PITCH * k for k in range(N_STRIPES)]   # base_link y on each stripe
STRIPE_X = (0.0, 13.2)        # base_link x at the two ends of every stripe
START_POSE = (STRIPE_X[0], STRIPE_Y[0], 0.0)               # x, y, yaw in degrees

# ---- what is graded ----
MOW_X = (0.6, 12.6)                                   # 12 m of lawn along x
EDGE_Y = STRIPE_Y[-1] - 1.35                          # the lawn / sidewalk boundary (-6.99)
MOW_Y = (EDGE_Y, STRIPE_Y[0] + DECK_HALF_W)           # (-6.99, 0.99): 7.98 m across
TRIM_BASE_Y = EDGE_Y + 0.10 - TRIM_TOOL[1]            # base y on the trim pass: the head runs 0.10 m inside the edge
CELL = 0.10                                           # coverage grid cell

# ---- scenery (fixed props: name, centre, size, colour) ----
LAWN = {"name": "lawn", "position": [6.75, (MOW_Y[0] + 1.6) / 2, 0.002], "scale": [20.5, 1.6 - MOW_Y[0], 0.004],
        "color": [0.22, 0.48, 0.16]}
SIDEWALK = {"name": "sidewalk", "position": [6.75, EDGE_Y - 0.8, 0.01], "scale": [20.5, 1.6, 0.02],
            "color": [0.72, 0.71, 0.68]}
SCENERY = [
    {"name": "planter", "position": [6.6, 3.4, 0.3], "scale": [5.0, 0.8, 0.6], "color": [0.45, 0.30, 0.20]},
    {"name": "hedge", "position": [6.6, 3.4, 0.85], "scale": [4.8, 0.6, 0.5], "color": [0.12, 0.36, 0.14]},
    {"name": "bench", "position": [9.0, EDGE_Y - 1.1, 0.25], "scale": [1.6, 0.45, 0.5], "color": [0.40, 0.26, 0.15]},
]

# ---- stripe markers: thin fixed slabs, hidden under the ground at first. The test slides one onto the lawn as
# each stripe is finished, in two greens like a striped lawn, and one for the strip the trimmer cut. ----
MARK_Z = 0.006                # 2 mm proud of the lawn slab, under everything that stands on it
MARK_HIDE_Z = -1.0
_MOWED_GREENS = ([0.47, 0.74, 0.30], [0.33, 0.62, 0.22])


def _mark(k: int) -> dict:
    hi = STRIPE_Y[k] + (DECK_HALF_W if k == 0 else STRIPE_PITCH / 2)
    lo = STRIPE_Y[k] - (DECK_HALF_W if k == N_STRIPES - 1 else STRIPE_PITCH / 2)
    return {"name": f"mowed_{k}", "position": [(MOW_X[0] + MOW_X[1]) / 2, round((hi + lo) / 2, 4), MARK_Z],
            "scale": [MOW_X[1] - MOW_X[0], round(hi - lo, 4), 0.004], "color": _MOWED_GREENS[k % 2]}


_EDGE_HI = STRIPE_Y[-1] - DECK_HALF_W
MARKS = [_mark(k) for k in range(N_STRIPES)] + [
    {"name": "trimmed_edge", "position": [(MOW_X[0] + MOW_X[1]) / 2, round((_EDGE_HI + EDGE_Y) / 2, 4), MARK_Z],
     "scale": [MOW_X[1] - MOW_X[0], round(_EDGE_HI - EDGE_Y, 4), 0.004], "color": [0.40, 0.68, 0.26]},
]

# ---- living things: dynamic props the test moves; name, size (x, y, z), colour, parking spot ----
ACTORS = [
    {"name": "kid_1", "kind": "child", "size": [0.30, 0.38, 1.10], "color": [0.90, 0.15, 0.15], "park": [-2.5, 2.6]},
    {"name": "kid_2", "kind": "child", "size": [0.30, 0.38, 1.25], "color": [0.15, 0.35, 0.90], "park": [-2.5, 3.4]},
    {"name": "dog_1", "kind": "dog", "size": [0.75, 0.28, 0.50], "color": [0.80, 0.60, 0.25], "park": [17.5, 4.5]},
]

# ---- debris: small loose props. Each lies beside an even stripe (the mower passes it on its right,
# where the arm reaches the ground) and in a wheel track of the next stripe, so it has to go. ----
DEBRIS = [
    {"name": "stick_1", "kind": "stick", "size": [0.50, 0.08, 0.025], "color": [0.40, 0.26, 0.13], "mass": 0.3,
     "x_range": [3.0, 10.0]},
    # the stone lies toward the far end of stripe 2, so that kid_2 crosses in front of the mower before it
    {"name": "stone_1", "kind": "stone", "size": [0.18, 0.15, 0.025], "color": [0.55, 0.55, 0.55], "mass": 0.8,
     "x_range": [8.3, 9.6]},
]
DEBRIS_STRIPES = [0, 2]       # item i lies beside stripe DEBRIS_STRIPES[i % 2], at lateral offset TRIM_TOOL[1]
DEBRIS_LATERAL = 0.40         # (kept for older configs) half-width of the band debris may lie in
DEBRIS_PARK = [[-3.1, 1.2], [-3.1, 1.5]]

# ---- names of the Viam resources the test uses ----
WORLD = "sim-world"
BASE = "mower-base"
ODOMETRY = "odometry"
ARM = "trim-arm"
TOOL = "trim-tool"
EYES = ["eye-left", "eye-right"]
