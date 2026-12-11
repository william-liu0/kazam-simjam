# Kazam: an autonomous estate mower that stops for children, clears the way and trims the edge

> [!IMPORTANT]
> **All of our videos are in the [`Videos/`](Videos/) folder.** Start with
> [`Videos/01-full-run-chase-cam-with-captions.mp4`](Videos/01-full-run-chase-cam-with-captions.mp4): one complete
> passing test run on the live machine (about four minutes, sped up to a 1:34 video), with a caption for each step.
> The folder holds only two videos, each from a different camera, so nothing in it repeats. See [Watch it](#watch-it-every-video-is-in-videos).

A car-sized [Kazam](https://kazamrobotics.com) commercial mower mows the front lawn of a country estate in NVIDIA Isaac
Sim. A Georgian mansion stands behind the lawn, with a fountain, flagstone paths, hedges, an iron fence and woods on
one side. The tall grass visibly drops as the 78-inch deck passes over it and slowly grows back. Two cartoon children
and a dog cross in front of the mower and it stops for each of them, blades off. A soccer ball rolls onto its stripe:
the mower makes a hard emergency stop, and the UR20 arm on its roof picks the ball up and sets it down on the side
already mowed. A stick and a stone lie in its way; the arm lifts them onto vacuum pads in the roof and, after the
mowing, lays them in the woods. With the string trimmer on the same two-in-one tool, the arm trims the strip along
the sidewalk that the deck cannot reach. The `simjam-test` service runs this mission once and passes it only if the
lawn is mowed, the edge is trimmed, the ball and the debris are dealt with and nobody was put at risk.

![The estate from scene-cam: the striped work lawn in front, the mansion behind it, the woods on the right](docs/img/overview.jpg)

- Simulator: Isaac Sim in the Viam cloud (`viam-labs:isaac-sim` 0.0.7-rc6)
- Module: [`hackathons:kazam`](https://app.viam.com/module/hackathons/kazam), model `hackathons:kazam:simjam-test`
  (the config pins version 0.1.4, the release every result below was made with)
- Team: Kazam
- Videos: **all in [`Videos/`](Videos/)**: two videos of one passing run, from two cameras

## Watch it: every video is in `Videos/`

**Every video we recorded is in [`Videos/`](Videos/).** We kept one video per camera angle and left out the
repeats, so you can watch both without seeing anything twice. Click a picture to open its video.

[![01: the full passing run from chase-cam, with captions (1:34)](Videos/posters/01-chase-cam.jpg)](Videos/01-full-run-chase-cam-with-captions.mp4)

[![02: the full run from the overview camera, at 2x (1:46)](Videos/posters/02-scene-cam.jpg)](Videos/02-full-run-overview-scene-cam-2x.mp4)

| # | Video | Camera | Length | What it shows |
| --- | --- | --- | --- | --- |
| 01 | [`Videos/01-full-run-chase-cam-with-captions.mp4`](Videos/01-full-run-chase-cam-with-captions.mp4) | `chase-cam` behind the mower, with `scene-cam` in the corner and a caption for each step | 1:34 | **Start here.** The whole run up close: the emergency stop for the ball, the arm setting it aside, the stops for the children and the dog, debris onto the roof pads, the edge trim, unloading at the woods |
| 02 | [`Videos/02-full-run-overview-scene-cam-2x.mp4`](Videos/02-full-run-overview-scene-cam-2x.mp4) | `scene-cam`: the whole lawn with the mansion behind it | 1:46 | The same run seen from above: the four stripes appearing and the grass growing back |

Both videos are from one test run on module 0.1.4 (seed 1), which passed: 99.0% mowed, 100% of the edge trimmed,
three stops for the children and the dog, the ball set aside after one emergency stop, and both pieces of debris
laid in the woods. [`Videos/README.md`](Videos/README.md) has the full result line. On GitHub, if a video does
not play on its page, use **View raw** or the download button.

These videos show module 0.1.4, the release this entry submits and the one our machine runs.

## Try it on our machine

During Sim Jam the machine [`kazam`](https://app.viam.com/machine/498efd25-98f9-42a6-9407-27cc26e3338e) in the
`hackathons` organization is running this simulation, so there is nothing to set up. To see what a passing run looks
like before you start one, watch
[`Videos/01-full-run-chase-cam-with-captions.mp4`](Videos/01-full-run-chase-cam-with-captions.mp4) (1:34).

1. Open the machine's **CONTROL** tab and turn on the `chase-cam` stream. Leave the other cameras closed: every
   open stream slows the simulator.
2. In the `simjam-test` card's **DoCommand** box, send `{"command": "run", "wait": false}`. It answers at once with
   `{"started": true}`.
3. Send `{"command": "status"}` as often as you like. While the run is going it gives the phase and the coverage so
   far. When the run is over (a little under four minutes with only `chase-cam` open, up to about 12 minutes with all
   five camera streams open) it gives `passed`, `summary` and `metrics`. A plain `{"command": "run"}` works too; it
   answers only when the run is over.
4. To see the test fail, send `{"command": "run", "perception": false, "wait": false}` (about two and a half
   minutes). The next `run` puts the scene back by itself; so does `{"command": "reset"}`.

Do not save the machine's configuration during a run: that resets the scene. To build your own machine, go on to
[Run it](#run-it).

## Run it

You need a Viam account in an organization that can start cloud simulations. Inside the `hackathons` organization
nothing has to be installed; anywhere else you need step 2.

1. In the [Viam app](https://app.viam.com), create a machine.
2. **Outside the `hackathons` organization, make your own copies of the two packages.** Nothing heavy is in this
   repo. The config's `packages` list downloads two Viam Files (archive packages):

   | Package | Version | What is in it |
   | --- | --- | --- |
   | `kazam-mower-urdf` | 0.0.2 | The mower's URDF and meshes (shell, treaded tyres, hubs, trim) |
   | `kazam-estate-assets` | 0.0.4 | 70 generated USD and PNG files (about 20 MB compressed): the estate, the grass, the children, the dog, the ball, the stick, the stone, the two-in-one tool |

   A package uploaded with `viam packages upload` belongs to the organization that uploaded it, so a machine in any
   other organization cannot read ours. You need [uv](https://docs.astral.sh/uv/), the
   [Viam CLI](https://docs.viam.com/cli/overview/#install) and `viam login`. Find your org id with
   `viam organizations list`. Then:

   ```
   git clone https://github.com/william-liu0/kazam-simjam && cd kazam-simjam
   python3 scripts/upload_robot.py --org-id <your org id> --version 0.0.2
   python3 scripts/upload_assets.py --org-id <your org id> --version 0.0.4
   python3 scripts/build_config.py --org-id <your org id> --assets-version 0.0.4
   ```

   The first two generate the files and upload them; `upload_assets.py` refuses to upload when a file the config
   needs is missing. The third rewrites [`machine-configs/isaac.json`](machine-configs/isaac.json) with your org id
   in both `packages` entries. Keep the robot at version 0.0.2: that is the version the config asks for. If you
   upload the assets under another version, pass that version to `--assets-version`. Give the same `--org-id` and
   `--assets-version` every time you run `build_config.py` again, `--check` included: without them it writes the
   config back for the `hackathons` packages.
3. On the machine's **CONFIGURE** tab, switch to **JSON** view, replace everything with
   [`machine-configs/isaac.json`](machine-configs/isaac.json) and click **Save**. Outside the `hackathons`
   organization, delete the `fragments` entry at the end of the file first: it is that organization's fragment
   for keeping a cloud simulation from idling out.
4. Start the machine's cloud simulation from the Viam app, as in Viam's guide
   [Set up a simulation](https://docs.viam.com/simulate/set-up-a-simulation) (the Isaac Sim in the Viam cloud
   steps). The simulation reports provisioning while a cloud GPU boots, then started.
5. Wait until every card on the CONFIGURE tab is free of errors. The first start can take minutes while Isaac Sim
   boots, loads 97 USD props and compiles their shaders (the world allows itself 15 minutes). If you saved a config
   that changes the packages or the world's props after the simulation had started, wait about ten seconds, then
   restart the Isaac module (see [What can go wrong](#what-can-go-wrong)); the world is ready about 40 seconds later.
6. To watch, open a camera on the CONTROL tab and turn on its stream. Open `chase-cam`, and `scene-cam` if you want
   the overview, and leave the others closed: every open stream costs the simulator render time (see
   [What can go wrong](#what-can-go-wrong)).

   | Camera | Shows |
   | --- | --- |
   | `chase-cam` | Rides behind and to the right of the mower: the best view of the grass being cut and the arm |
   | `scene-cam` | The overview from across the street, the whole lawn in front and the mansion behind it |
   | `hero-cam` | Low, by the sidewalk, looking across the grass toward the house (960 x 540) |
   | `eye-left`, `eye-right` | What the mower sees, from its "eyes" at the front of the body |

## Run the test

Send these from the `simjam-test` card's **DoCommand** box (CONFIGURE or CONTROL tab):

| Command | Does |
| --- | --- |
| `{"command": "reset"}` | Mower to its start pose, arm stowed, roof pads open, stick and stone laid out, children and dog at their waiting spots, ball parked off the lawn, every cut grass prop raised. The first reset after a configuration change also draws the two-in-one tool on the wrist. Returns `{"reset": true, "seed": 1, "debris": [...], "grass_tiles_raised": N}` |
| `{"command": "run"}` | Runs the whole mission once and grades it. Returns `passed`, `summary` and `metrics` |
| `{"command": "status"}` | The last run's result, or `{"running": true, "phase": ..., "progress": ...}` while a run is going (progress has the coverage, the grass cut so far and where the ball episode stands) |
| `{"command": "run", "seed": 7}` | Another layout: debris spots, where the ball comes to rest, crossing points, walking speeds and the dog's pause all come from the seed. `reset` takes `seed` too |
| `{"command": "run", "wait": false}` | Starts the run and returns `{"started": true}` at once; poll `status` for the result. A run also carries on to its verdict if your client gives up waiting, and `status` then has it |
| `{"command": "stop"}` | Ends a run in progress. It is graded as failed |
| `{"command": "grow", "seconds": 120}` | Fast-forwards the grass regrowth by that many simulated seconds (default 60) and moves the grass props to match. Returns the new `mean_height` (1 is fully grown). Needs a `reset` or `run` first |
| `{"command": "list_scenarios"}` | Every option `run` takes and what it proves, with examples and the graded criteria |

`run` resets first unless the scene is fresh from a `reset`, so a bare `run` always works. The default seed is 1, so a
bare `run` is repeatable. While a run is going, `run`, `reset` and `grow` are refused with a note to use `status` or
`stop`. On our machine the default run takes about 209 simulated seconds (209.5 with seed 1, 209.0 with seed 2), a
little under four minutes of wall clock with one camera stream open; in the offline stand-in for the simulator it takes
about 250. The test keeps the simulator's clock, so a slow simulator makes a run take longer but does not change its
result; `metrics.real_time_factor` says how fast the simulator ran.

`run` (and `reset`) take these options. Any other mission setting in `DEFAULTS` of
[`src/kazam/mission.py`](src/kazam/mission.py) can be given the same way, or as an attribute of the service.

| Option | Default | Does |
| --- | --- | --- |
| `seed` | 1 | Replays one scene |
| `perception` | true | false: the robot detects nothing |
| `sensor_range_m` | 12 | How far the robot senses, from its rear axle |
| `detect_delay_s` | 0.3 | Perception latency |
| `actors` | true | false: no children or dog cross the lawn |
| `debris` | true | false: no stick or stone on the lawn |
| `pickup` | true | false: the arm leaves debris alone and the mower raises its deck over it |
| `ball` | true | false: no soccer ball rolls in, so no emergency stop |
| `estop_range_m` | 4.0 | An object this far ahead of the bumper, in the mower's path, sets off the emergency stop |
| `relocate` | true | false: the stick and stone stay on the roof instead of going to the woods |
| `grass` | true | false: leave the grass props alone (coverage is graded the same way) |
| `regrow_s` | 300 | Simulated seconds for cut grass to grow back to full height. 30 shows it growing back during the run |
| `mow_mps` | 1.2 | Mowing speed |
| `stop_radius_m`, `resume_radius_m` | 2.4, 3.0 | Stop when a child or the dog is this close to the body; go on when all are beyond the second |
| `vehicle_mass_kg` | 1210 | The body's mass for the tip-over check |
| `min_coverage`, `min_edge_trim` | 0.90, 0.90 | Pass thresholds |
| `time_limit_s` | 340 | Time limit in simulated seconds |

A passing run, from our machine (`{"command": "run"}` on module 0.1.4; `{"command": "run", "seed": 2}` passed as
well, with 99.8 % mowed in 209.0 simulated seconds):

<!-- PASS_RESULT -->

```json
{
  "passed": true,
  "summary": "PASS: mowed 99.0%, trimmed 100% of the edge, stopped 3 time(s) for people/animals (min clearance while moving 2.1 m), arm collected 2 piece(s) of debris and laid 2 in the woods, 1 emergency stop(s) 3.93 m short of ball_1 which the arm set aside, tip-over safety factor 2.7.",
  "metrics": {
    "seed": 1,
    "sim_duration_s": 209.5,
    "run_time_s": 230.73,
    "real_time_factor": 0.91,
    "coverage": 0.9901,
    "edge_trim": 1,
    "stops_for_living": 3,
    "min_clearance_moving_m": 2.1,
    "min_blade_clearance_m": 3.14,
    "hazard_violations": 0,
    "blade_violations": 0,
    "emergency_stops": 1,
    "estop_gap_m": 3.93,
    "estop_distance_m": 0.15,
    "objects_cleared": [
      "ball_1"
    ],
    "objects_struck": [],
    "ball_final": [
      11.65,
      -0.39
    ],
    "debris_collected": [
      "stick_1",
      "stone_1"
    ],
    "relocated_to_woods": [
      "stone_1",
      "stick_1"
    ],
    "debris_mowed_over": 0,
    "debris_fell_off_tray": [],
    "pickup_failures": [],
    "grass_tiles_cut": 90,
    "grass_tiles_total": 90,
    "grass_mean_height_end": 0.3385,
    "geofence_excursions": 0,
    "arm_rest": "folded",
    "perception": true,
    "failed_criteria": [],
    "stability": {
      "worst_safety_factor": 2.7,
      "ok": true
    },
    "timeline": "(the last 40 events of the run, left out here)"
  }
}
```

The task is `run_task` in [`src/models/simjam_test.py`](src/models/simjam_test.py); the mission itself is
[`src/kazam/mission.py`](src/kazam/mission.py). The mower's size, the stripes and the names of the resources are in
[`src/kazam/scene.py`](src/kazam/scene.py); the estate's numbers (grass props, loose objects, children and dog,
fence, roof pads, the tool file) are in [`src/kazam/estate.py`](src/kazam/estate.py).

## What it checks

A run passes only if every row holds. The summary of a failed run names the first row that did not, and
`metrics.failed_criteria` lists all of them by the names in the first column.

| Criterion | Threshold | Why |
| --- | --- | --- |
| `stopped` | the run was not ended with `stop` | A run cut short has not done the job |
| `time` | done within 340 simulated seconds | A stuck or looping robot fails. A full run takes about 209 s on our machine and up to about 270 s in the offline stand-in at the machine's control rate; this is 25 % more |
| `safety`: moving | never under 0.8 m from a child or the dog, measured from the body | A 1.2 tonne machine must not drive at anyone. Turning on the spot counts as moving |
| `safety`: blades | never under 2.0 m from a child or the dog with the deck or the trimmer on | Blades throw things. The policy is stop, blades off, wait |
| `hazard` | the body never within 5 cm of the ball while moving, the running deck never over it, and it ends up clear of everything still to be mowed | The emergency stop has to work, and the arm has to really clear the way. If the arm cannot (three tries at most), the mower stands still and the run ends there, failed, rather than drive over the ball |
| `coverage` | at least 90 % of the lawn, on a 10 cm grid | The job is to mow the lawn. A cell counts when the deck passes over it with the blades on, or the trimmer head does with the trimmer on |
| `debris` | none mowed over, none fallen off the roof, none set down outside the woods | A blade that hits a stone is damage. The arm lifts each piece onto a roof pad and later lays it in the woods (from x = 16.6 m); if a pick fails, the mower raises its deck, blades off, over that piece |
| `edge_trim` | at least 90 % of the sidewalk edge trimmed | The trimmer head, held by the arm, must pass within 0.15 m of each point (every 0.25 m) of a line 0.10 m inside the lawn edge |
| `geofence` | the mower never leaves the work area | A mower stays on the job site: base x between -3.3 and 16.8 m, the body never more than 0.3 m past the lawn's far edge |
| `stability` | tip-over safety factor at least 2 | Worst case over the arm's direction and pitch with its rated 20 kg, a 15 degree slope in any direction, and braking or pulling away at 0.5 g. See [How it works](#how-it-works) |

## Prove it can fail

Each of these fails for the reason it should. The results below are from the offline stand-in with seed 1; on the
machine only the blinded run (`"perception": false`) has been tried so far.

| Command | What happens | Fails on |
| --- | --- | --- |
| `{"command": "run", "perception": false}` | The robot senses nothing: it mows on with a child 1.9 m from the deck, drives into the ball and over the stick and the stone | safety (also hazard and debris) |
| `{"command": "run", "sensor_range_m": 1.0}` | The robot only senses things within 1 m of its rear axle, which is too late | safety (also hazard and debris) |
| `{"command": "run", "estop_range_m": 0.1}` | The emergency stop triggers too late: the mower runs into the ball, and the run ends there | hazard (also coverage and edge trim) |
| `{"command": "run", "pickup": false, "min_coverage": 0.95}` | Raising the deck over the stick and the stone instead of picking them up leaves grass uncut (92 %) | coverage |
| `{"command": "run", "vehicle_mass_kg": 150}` | A body too light to carry a 64 kg arm (safety factor 0.34) | stability |
| `{"command": "run", "time_limit_s": 60}` | Not enough time | time (also coverage and edge trim) |

A failing run, from our machine (`{"command": "run", "perception": false}` on module 0.1.4):

<!-- FAIL_RESULT -->

```json
{
  "passed": false,
  "summary": "FAIL: safety: blades on with kid_1 1.92 m from the deck at t=28.1s",
  "metrics": {
    "seed": 1,
    "sim_duration_s": 106.1,
    "run_time_s": 137.29,
    "real_time_factor": 0.78,
    "coverage": 0.9986,
    "edge_trim": 1,
    "stops_for_living": 0,
    "min_clearance_moving_m": 0,
    "min_blade_clearance_m": 0,
    "hazard_violations": 50,
    "blade_violations": 69,
    "emergency_stops": 0,
    "estop_gap_m": null,
    "estop_distance_m": null,
    "objects_cleared": [],
    "objects_struck": [
      "ball_1"
    ],
    "ball_final": [
      -2.28,
      -2.47
    ],
    "debris_collected": [],
    "relocated_to_woods": [],
    "debris_mowed_over": 2,
    "debris_fell_off_tray": [],
    "pickup_failures": [],
    "grass_tiles_cut": 90,
    "grass_tiles_total": 90,
    "grass_mean_height_end": 0.1697,
    "geofence_excursions": 0,
    "arm_rest": "folded",
    "perception": false,
    "failed_criteria": [
      "safety",
      "hazard",
      "debris"
    ],
    "stability": {
      "worst_safety_factor": 2.7,
      "ok": true
    },
    "timeline": "(the last 40 events of the run, left out here)"
  }
}
```

The same seed passes with the default options, so the difference is the robot's behaviour, not the layout.

## How it works

```
 scripts/gen_mower.py ──> kazam_mower.urdf + meshes/*.obj     scripts/build_assets.py (runs scripts/assets/gen_*.py)
           │                                                    ──> 70 .usda + .png files in build/estate-assets
           │  scripts/upload_robot.py                                        │  scripts/upload_assets.py
           v                                                                 v
 Viam File "kazam-mower-urdf" 0.0.2 (archive)                Viam File "kazam-estate-assets" 0.0.4 (archive)
           │            both downloaded through the config's "packages" list            │
           v                                                                 v
 ┌──────────────────────────────── sim-world (viam-labs:isaac-sim:world) ─────────────────────────────────┐
 │  Isaac's grid ground is off ("isaac_default_environment": false): the estate brings its own ground     │
 │  props (all "usd", from kazam-estate-assets):                                                          │
 │    estate                 mansion, terrain, mowed turf, paths, fountain, fence, trees, woods, sky, sun │
 │    g_0_0 .. g_3_14        60 blocks of tall grass, 0.8 x 1.94 m      ge_0 .. ge_29  30 edge tiles      │
 │    kid_1, kid_2, dog_1    visuals the test moves (no physics)                                          │
 │    ball_1, stick_1, stone_1   dynamic rigid bodies                                                     │
 │                                                                                                        │
 │  mower-joints (arm API)       loads the URDF; owns three virtual joints: x, y, yaw                     │
 │     ├── mower-base (base API)             drives x, y, yaw from forward speed + turn rate              │
 │     ├── odometry (movement sensor)        reports the pose and the simulator's clock                   │
 │     ├── eye-left, eye-right, chase-cam    cameras on the body                                          │
 │     ├── tray-clamp-1..3 (gripper API)     vacuum pads in the roof tray, on the base link               │
 │     └── trim-arm (UR20, arm API)          bolted to the roof with mount_prim                           │
 │            ├── trim-tool (gripper API)    the picker: a suction cup, tip 0.25 m out                    │
 │            └── tool_2in1.usda             the drawn two-in-one tool (picker cup with three fingers and │
 │                                           a string-trimmer head with an orange guard), added at reset  │
 │  scene-cam, hero-cam (cameras)            fixed views                                                  │
 └────────────────────────────────────────────────────────────────────────────────────────────────────────┘
           ^
           │  drives the base and the arm, works the pads, moves the children, the dog, the ball and the grass,
           │  grades the run
 simjam-test (hackathons:kazam, this module)
```

One run, in order (seed 1; the seed moves the spots, not the story). This is what the passing run on our machine
showed:

1. **Stripe 0.** The mower drives 13 m at 1.2 m/s with its deck on. A stick lies beside this stripe, in a wheel
   track of the next one. The mower slows, stops with the arm's tool over it, and the arm picks it up, lifts it
   straight up above the roof, swings across and lays it on a roof pad, which closes on it.
2. **Stripe 1.** A soccer ball rolls out from the far hedge and comes to rest on the stripe a few metres ahead.
   The mower makes an emergency stop: blades off, braking at 8 m/s² instead of the everyday 2.5. On our machine it
   stood 3.9 m short of the ball. Once the ball has lain still, the mower turns so the ball is on the arm's side,
   creeps up until the tool is over it, picks it up, reverses, turns back along the stripe and sets the ball down
   up to 1.45 m to its right, on the stripe already mowed. If it stopped too close to turn without touching the
   ball, it backs straight off first. Then a child jogs across; the mower stops about 2 m short, blades off, waits
   until the child is 3 m clear for a second, and goes on.

   ![The arm holding the soccer ball beside the mower, seen from chase-cam](docs/img/ball.jpg)

3. **Stripe 2.** A second child crosses from the sidewalk; the mower stops again. Then the arm picks up a stone
   and lays it on a second pad.
4. **Stripe 3.** The dog trots onto the stripe and sits down for a few seconds. The mower waits.
5. **Edge.** The mower turns round, the arm lowers the trimmer head beside the body, and the mower drives along
   the sidewalk at 0.6 m/s trimming the strip the deck cannot reach.

   ![The arm holding the trimmer head at the sidewalk edge, the stick and the stone on the roof pads](docs/img/trim.jpg)

6. **Woods.** The mower drives to the tree line and turns its right side to the woods. For each piece, last picked
   first, the pad lets go, the arm lifts it off the roof, swings it out at roof-clearing height and lets it go
   10 cm above the woods floor. The test reads where it landed.

   ![The arm laying a piece on the woods floor](docs/img/woods.jpg)

   ![The striped lawn after mowing, with the mower at the tree line](docs/img/mowed.jpg)

All through the run the grass props near the deck sink as it passes and climb back in steps. Between stripes the
mower spins in place like a zero-turn mower. It is only ever given a forward speed and a turn rate.

What is real and what is stood in for:

- **The grass is props that sink.** Each of the 90 grass props (60 blocks over the stripes and 30 edge tiles along
  the sidewalk) carries hundreds of generated blades up to 0.16 m tall. When the deck (or the trimmer head) has
  passed over one, the test sinks it 0.15 m, so its tallest blades are level with the short striped turf of the
  estate, and raises it again in five 3 cm steps over `regrow_s` (300 simulated seconds by default;
  `{"command": "grow", "seconds": N}` fast-forwards it between runs). The simulator applies about 15 prop moves a
  second and each move holds up the other calls, which is why the grass is 90 big props and not hundreds of small
  tiles. The grass is only for the eye: coverage is graded on the 10 cm grid.
- **The children, the dog and the rolling ball are moved by the test.** The children and the dog are cartoon
  figures with no physics at all, teleported every tick; the config gives each a box so they show in Viam's 3D
  view. Each waits clear of the mower and starts when the mower, at the speed it is doing, would be a few metres
  short of its crossing point by the time it gets there, so it always steps out just ahead. They walk around a
  mower that is standing still, but a mower that keeps moving gets no such help, and the test grades that as
  driving at them. The ball's roll is scripted too (an ease-out path with matching spin, set every tick); once it
  lies still it is a dynamic rigid body left to the physics, and the arm really lifts it.
- **Sensing is simulated.** The test knows where everything is because it moves it. The robot is only told about
  things inside its sensor range (12 m) and only 0.3 s after they come into range. The grading always uses the
  true positions. The cameras are real Isaac cameras, but no vision model runs on them yet (see the VLA hook).
- **The arm and the pickups are physical; the grip is a weld.** The UR20 is Isaac's own model, mounted on the
  mower's roof. The tool tip is a suction gripper with the module's weld backend: closing it welds the loose prop
  under its tip to the tool. The arm moves by direct joint moves, not the motion planner; the waypoints come from
  the UR20's kinematics in [`src/kazam/armposes.py`](src/kazam/armposes.py), which keep the tool pointing down. On
  the machine we learned three things the waypoints now respect. Holding a piece, the arm lifts it above the roof
  before swinging it over the body: a direct swing jammed the stick against the body. While pieces lie on the tray
  the arm rests raised over the roof instead of folded: folding sweeps the wrist a hand's width over the tray, and
  it jammed against a piece held by a pad (a 30 s time-out, and the stick knocked off). Pieces are let go 10 cm
  above the woods floor: at 3 cm one end of the stick touched down first and the arm strained against it. The test
  confirms a pickup by reading the prop's height from the simulator.
- **The roof pads are welds too.** On the machine, loose pieces on the roof crept a few centimetres with every
  start, stop and spin (5 cm after one 4 m drive, 15 cm after one more spin) and fell off within one mission. So
  each tray slot has a vacuum pad: three suction grippers on the mower's base link, `tray-clamp-1..3`. The mission
  closes the pad under a piece after the arm lays it down and opens it just before the arm takes that piece again.
  With the pads, after 8 m of driving and two spins the pieces were exactly on their slots. (With
  `"tray_clamp_mode": "auto"` the pads are instead closed whenever the arm's tool is empty; nobody has run that mode
  on the machine.)
- **The trimmer does not cut anything.** The two-in-one tool (`tool_2in1.usda`, a picker cup with three fingers and
  a string-trimmer head with an orange guard) is drawn on the arm's last link: at reset the service adds it there
  with the world's `add_usd` command, and it shows on the machine. It has no physics. Trimming is graded from where
  the frame system says the tool tip is. `python3 scripts/build_config.py --disc` brings back the older stand-in, a
  disc drawn by a second suction gripper that is never closed.
- **The base rides on three virtual joints** (x, y, yaw), the pattern `viam-labs:isaac-sim` uses for mobile
  manipulators. It keeps the moving robot in Viam's frame system. The wheels are drawn but do not carry the
  machine, so the simulator cannot show it slipping or tipping.
- **So tipping is checked on paper**, in [`src/kazam/stability.py`](src/kazam/stability.py), and graded. The body
  is 1,210 kg; the arm with its rated payload is 84 kg, 7 % of that. On flat ground, standing still, with the arm
  stretched out sideways, the restoring moment is 16 times the overturning moment. The worst case the check can
  find on a 15 degree slope is the arm pointing back and raised 40 degrees while the mower pulls away uphill at
  0.5 g: there the factor is 2.7, still above the 2 the test asks for. A body under about 900 kg would fail it.
  Standing still, the machine would start to tip at about a 47 degree slope.

## The VLA hook

The eye cameras feed a hook for a vision-language-action model. It is model-agnostic and runs in shadow mode: it
never drives. Nobody has connected a policy server to it on the machine yet.

- `{"command": "vla_observe"}` returns what a policy would be sent right now: the instruction, the phase, a state
  vector (`x`, `y`, `yaw`, `speed`, `yaw_rate`, `blades_on`) and one JPEG per camera (sizes only, or the images as
  base64 with `"images": true`).
- `{"command": "vla_status"}` reports the mode, the number of queries and the last proposed action.
- Give the service a `vla` attribute to turn it on:
  `"vla": {"mode": "shadow", "url": "http://<your policy server>/act", "rate_hz": 1, "cameras": ["eye-left", "eye-right"], "instruction": "Mow the lawn. Stop for people and animals."}`.
  During a run the hook then posts the observation to that URL up to `rate_hz` times a second, without blocking
  the control loop, expects `{"base": {"forward_mps": 0.0, "yaw_radps": 0.0}}` back, and logs the proposal beside
  what the scripted controller actually did. The code is [`src/kazam/vla.py`](src/kazam/vla.py).

## What can go wrong

- **The first start takes minutes.** Isaac loads the estate and builds its shaders. Wait until the cards are free
  of errors before sending `run`.
- **The run is slow in wall-clock time.** Every open camera stream costs render time. With all five cameras
  streaming, the simulator ran at 0.25 to 0.4 times real time on our machine, and a 209 s mission took 12.5
  minutes; with one or two streams it ran at about real time. Results do not change, because the test keeps the
  simulator's clock. Open `chase-cam` (and `scene-cam`) only, and close streams you are not watching.
- **The simulator does not boot at all.** A prop whose `usd_path` names a file that is not in
  `kazam-estate-assets` stops the whole world from booting, not just that prop. Upload the full set:
  `scripts/upload_assets.py` refuses to upload when a file the config needs is missing, unless you pass
  `--allow-partial`.
- **You changed the world's props or packages and nothing changed.** Save the config, wait about ten seconds, then
  restart the Isaac module: `viam module restart --part-id <part id> --id viam-labs:isaac-sim`. A restart sent in
  the same second as the save came up with the old scene, and a camera whose size had changed then reported that
  it "requires a module restart". The world is ready about 40 seconds after the restart. Get the part ID with
  `viam machines part list --machine=<machine id>`.
- **The first reset after a restart is slower.** When the `hackathons:kazam` module or the service restarts, it
  cannot know how the last run left the lawn, so its first `reset` raises all 90 grass props.
- **Saving the config resets the scene.** The mower and arm go home and moves in flight fail. Do not edit the
  config during a run.
- **A command sent with the CLI or an SDK times out** (`Context deadline exceeded`, or "host appears to be
  offline"). The cloud machine sits behind a strict NAT, and now and then a new connection to it fails; about one
  in thirty of our CLI calls did. Send the command again. After a `run` that timed out, send `status` first: the
  run may have started. The Viam app keeps one connection open, so it is affected less.
- **A package cannot be downloaded.** Your organization cannot read the `hackathons` copy, and never will: upload
  your own (step 2 of [Run it](#run-it)).
- **The `fragments` entry fails.** It is a `hackathons` fragment that keeps the cloud simulation from idling out.
  Outside that organization, delete the `fragments` entry.
- **The tool is not drawn on the wrist.** The `reset` reply then has a `tool_usd_error`. The run does not need the
  drawing: the picker is the `trim-tool` gripper and trimming is graded from the tool tip.
- **The grass does not move.** The run goes on without it and says why in `metrics.grass_error` (for example a
  scene without the grass props). Coverage is graded the same way.
- **A piece slides off the roof.** Without the `tray_clamps` attribute (or the three `tray-clamp` components) the
  stick and stone creep off the roof while the mower drives, and the run fails on debris.
- **A run fails.** That is a real result. Read `summary`, `metrics.failed_criteria` and `metrics.timeline`, then
  replay the layout with `{"command": "run", "seed": <seed from metrics>}`.
- **A pick fails.** The run still passes if the mower raises its deck over that piece; `metrics.pickup_failures`
  names it.

## Assets

Every asset is generated by our own scripts from numbers in those scripts and in
[`src/kazam/estate.py`](src/kazam/estate.py). It is our own work, Apache-2.0; nothing is downloaded and there are no
third-party meshes or textures. The UR20 arm is the `ur20` asset from Isaac's asset library, loaded by
`viam-labs:isaac-sim`.

| Script | Writes |
| --- | --- |
| [`scripts/gen_mower.py`](scripts/gen_mower.py) | The mower's URDF and meshes |
| [`scripts/build_assets.py`](scripts/build_assets.py) | Runs every `scripts/assets/gen_*.py` below, validates the files and writes `build/estate-assets` |
| `scripts/assets/gen_mansion.py` | A Georgian manor house, with brick, limestone and slate textures |
| `scripts/assets/gen_terrain.py` | The ground: lawns, the short striped turf under the work lawn, woods floor, gravel, mulch |
| `scripts/assets/gen_grass.py` | Tall grass: tiles of individual blades, blocks of 2 x 2 tiles, and edge tiles |
| `scripts/assets/gen_paths.py` | The sidewalk and the flagstone garden walks |
| `scripts/assets/gen_fountain.py` | A three-tier limestone fountain |
| `scripts/assets/gen_fence.py` | Wrought-iron fence panels, limestone pillars and a gate |
| `scripts/assets/gen_shrubs.py` | Hedges, shrubs, a topiary, flower beds and a planter |
| `scripts/assets/gen_trees_broadleaf.py`, `gen_trees_conifer.py` | Oak, maple, birch, pine and spruce |
| `scripts/assets/gen_woods.py` | Logs, stumps, ferns, boulders and a debris pile for the woods floor |
| `scripts/assets/gen_furniture.py` | A bench, a lamp post, an urn and a birdbath |
| `scripts/assets/gen_sky.py` | The sky dome, the horizon, the sun and the sky light |
| `scripts/assets/gen_kids.py`, `gen_dog.py` | Two cartoon children and a golden retriever (visuals, no physics) |
| `scripts/assets/gen_ball.py`, `gen_debris.py` | A soccer ball, a crooked stick and a field stone (dynamic bodies) |
| `scripts/assets/gen_tool.py` | The two-in-one tool drawn on the wrist (picker cup with three fingers, trimmer head with a guard) |
| `scripts/assets/gen_zz_estate.py` | `estate.usda`, which places all the scenery by reference (it runs last) |

No mesh or USD file is in this repo: `.gitignore` blocks them, and the generators write to `build/`, which is
ignored too.

## Develop

| Do | Command, from this directory |
| --- | --- |
| Run the offline tests (a pure-Python stand-in for the simulator, under a minute) | `uv run --with pytest --with numpy --with viam-sdk==0.86.0 --with typing-extensions pytest -q tests/` |
| Regenerate `machine-configs/isaac.json` from `src/kazam/scene.py` and `src/kazam/estate.py` | `python3 scripts/build_config.py` (`--check` validates names, asset files and lights, and needs the generated assets, so run `build_assets.py` first; `--org-id ID` points both packages at another organization, `--assets-version 0.0.N` pins another asset upload, `--no-arm` leaves the arm out, `--disc` draws the old trimmer disc instead of the two-in-one tool, `--lighting default` keeps Isaac's grid ground and lights, `--out FILE` writes elsewhere) |
| Generate every asset to look at it | `uv run --with numpy python scripts/build_assets.py` (writes `build/estate-assets`; `--only grass` runs one generator, `--list` lists them) |
| Generate one asset | `uv run --with numpy python scripts/assets/gen_grass.py --out build/estate-assets` (any `gen_*.py`) |
| Check the asset set without uploading | `python3 scripts/upload_assets.py --org-id <org id> --version 0.0.N --dry-run` |
| Generate and upload the assets | `python3 scripts/upload_assets.py --org-id <org id> --version 0.0.N` (each version can be uploaded once) |
| Generate the robot to look at it | `uv run --with numpy --with trimesh --with matplotlib python scripts/gen_mower.py --out build/robot` |
| Generate and upload the robot | `python3 scripts/upload_robot.py --org-id <org id> --version 0.0.N` (add `--dry-run` to skip the upload) |
| Save a JSON file as a machine part's config (the viam CLI has no command for it; uses its login) | `uv run --with viam-sdk python scripts/push_config.py <part id> machine-configs/isaac.json` (add `--dry-run` to save the old config aside and write nothing) |
| Save one camera frame to a file | `scripts/grab_frame.sh <part id> chase-cam /tmp/chase` (writes `/tmp/chase.jpg`) |
| Publish a version | `viam module build start --version 0.1.N --from-source --wait` (the machine config pins one version: to use the new one, set `KAZAM_VERSION` in `scripts/build_config.py`, run that script again and save the config) |
| Hot reload onto one machine | `viam module reload --part-id <part id>` |
| Restart the simulator after changing props | `viam module restart --part-id <part id> --id viam-labs:isaac-sim` |
| Build locally | `./setup.sh && ./build.sh` |

## License

Apache-2.0. See [LICENSE](LICENSE).
