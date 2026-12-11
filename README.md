# Kazam: an autonomous estate mower that stops for children, clears the way and trims the edge

A car-sized [Kazam](https://kazamrobotics.com) commercial mower mows the front lawn of a country estate in NVIDIA Isaac
Sim. A Georgian mansion stands behind the lawn, with a fountain, flagstone paths, hedges, an iron fence and woods on
one side. The tall grass visibly drops as the 78-inch deck passes over it and slowly grows back. Two cartoon children
and a dog cross in front of the mower and it stops for each of them, blades off. A soccer ball rolls onto its stripe:
the mower makes a hard emergency stop, and the UR20 arm on its roof picks the ball up and sets it down on the side
already mowed. A stick and a stone lie in its way; the arm lifts them onto vacuum pads in the roof and, after the
mowing, lays them in the woods. With the string trimmer on the same tool, the arm trims the strip along the sidewalk
that the deck cannot reach. The `simjam-test` service runs this mission once and passes it only if the lawn is
mowed, the edge is trimmed, the ball and the debris are dealt with and nobody was put at risk.

- Simulator: Isaac Sim in the Viam cloud (`viam-labs:isaac-sim` 0.0.7-rc6)
- Module: [`hackathons:kazam`](https://app.viam.com/module/hackathons/kazam), model `hackathons:kazam:simjam-test`
  (version 0.1.x; the config asks for `latest`)
- Team: Kazam
- Video: TODO

## Run it

You need a Viam account in an organization that can start cloud simulations. Nothing has to be installed unless
step 3 applies to you.

1. In the [Viam app](https://app.viam.com), create a machine.
2. On its **CONFIGURE** tab, switch to **JSON** view, replace everything with
   [`machine-configs/isaac.json`](machine-configs/isaac.json) and click **Save**. Outside the `hackathons`
   organization, delete the `fragments` entry at the end of the file first: it is that organization's fragment
   for keeping a cloud simulation from idling out.
3. Nothing heavy is in this repo. The config's `packages` list downloads two Viam Files (archive packages) from the
   `hackathons` organization:

   | Package | Version | What is in it |
   | --- | --- | --- |
   | `kazam-mower-urdf` | 0.0.1 | The mower's URDF and meshes |
   | `kazam-estate-assets` | 0.0.2 | About 70 generated USD and PNG files (20 MB compressed): the estate, the grass, the children, the dog, the ball, the stick, the stone |

   If your machine's LOGS say it cannot find or read one of them, make your own copies. You need
   [uv](https://docs.astral.sh/uv/), the [Viam CLI](https://docs.viam.com/cli/overview/#install) and `viam login`.
   Find your org id with `viam organizations list`. Then, from a clone of this repo:

   ```
   git clone https://github.com/william-liu0/kazam-simjam && cd kazam-simjam
   python3 scripts/upload_robot.py --org-id <your org id> --version 0.0.1
   python3 scripts/upload_assets.py --org-id <your org id> --version 0.0.2
   ```

   Each script generates its files, uploads them and prints a `packages` entry. In the JSON view, put each one in
   place of the entry with the same `name`: only the org id at the start of `package` changes (and `version`, if
   you used another). The props refer to the files as `${packages.archive.kazam-estate-assets}/<file>.usda`, so no
   other line changes. Save.
4. Start the machine's cloud simulation from the Viam app, as in Viam's guide
   [Set up a simulation](https://docs.viam.com/simulate/set-up-a-simulation) (the Isaac Sim in the Viam cloud
   steps). The simulation reports provisioning while a cloud GPU boots, then started.
5. Wait until every card on the CONFIGURE tab is free of errors. The first start can take minutes while Isaac Sim
   boots, loads about a hundred USD props and compiles their shaders (the world allows itself 15 minutes). If you
   changed the packages or the world's props after the simulation had started, restart the Isaac module (see
   [What can go wrong](#what-can-go-wrong)); the world is ready about 40 seconds later.
6. To watch, open a camera on the CONTROL tab and turn on its stream:

   | Camera | Shows |
   | --- | --- |
   | `chase-cam` | Rides behind the mower: the best view of the grass being cut |
   | `scene-cam` | The overview from above the street corner, the lawn in front and the mansion behind it |
   | `hero-cam` | Low, by the sidewalk, looking across the grass toward the house |
   | `eye-left`, `eye-right` | What the mower sees, from its "eyes" at the front of the body |

## Run the test

Send these from the `simjam-test` card's **DoCommand** box (CONFIGURE or CONTROL tab):

| Command | Does |
| --- | --- |
| `{"command": "reset"}` | Mower to its start pose, arm stowed, roof pads open, stick and stone laid out, children and dog at their waiting spots, ball parked off the lawn, every cut grass prop raised. Returns `{"reset": true, "seed": 1, "debris": [...], "grass_tiles_raised": N}` |
| `{"command": "run"}` | Runs the whole mission once and grades it. Returns `passed`, `summary` and `metrics` |
| `{"command": "status"}` | The last run's result, or `{"running": true, "phase": ..., "progress": ...}` while a run is going (progress has the coverage, the grass cut so far and where the ball episode stands) |
| `{"command": "run", "seed": 7}` | Another layout: debris spots, where the ball comes to rest, crossing points, walking speeds and the dog's pause all come from the seed. `reset` takes `seed` too |
| `{"command": "run", "wait": false}` | Starts the run and returns `{"started": true}` at once; poll `status` for the result. A run also carries on to its verdict if your client gives up waiting, and `status` then has it |
| `{"command": "stop"}` | Ends a run in progress. It is graded as failed |
| `{"command": "grow", "seconds": 120}` | Fast-forwards the grass regrowth by that many simulated seconds (default 60) and moves the grass props to match. Returns the new `mean_height` (1 is fully grown). Needs a `reset` or `run` first |
| `{"command": "list_scenarios"}` | Every option `run` takes and what it proves, with examples and the graded criteria |

`run` resets first unless the scene is fresh from a `reset`, so a bare `run` always works. The default seed is 1, so a
bare `run` is repeatable. While a run is going, `run`, `reset` and `grow` are refused with a note to use `status` or
`stop`. In the offline stand-in for the simulator a full run takes about 240 simulated seconds; the first full run on
our machine of the mowing, the stops, the pickups and the edge trim (without the ball and the trip to the woods) took
146 simulated seconds, with 99.9 % coverage and 100 % of the edge trimmed.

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
| `time_limit_s` | 300 | Time limit in simulated seconds |

A passing run, from our machine:

<!-- PASS_RESULT -->

The task is `run_task` in [`src/models/simjam_test.py`](src/models/simjam_test.py); the mission itself is
[`src/kazam/mission.py`](src/kazam/mission.py). The mower's size, the stripes and the names of the resources are in
[`src/kazam/scene.py`](src/kazam/scene.py); the estate's numbers (grass props, loose objects, children and dog,
fence, cameras, roof pads) are in [`src/kazam/estate.py`](src/kazam/estate.py).

## What it checks

A run passes only if every row holds. The summary of a failed run names the first row that did not, and
`metrics.failed_criteria` lists all of them.

| Criterion | Threshold | Why |
| --- | --- | --- |
| Not stopped | the run was not ended with `stop` | A run cut short has not done the job |
| Time | done within 300 simulated seconds | A stuck or looping robot fails. A full run takes about 240 s in the offline stand-in; this is 25 % more |
| Distance to a child or dog while moving | never under 0.8 m from the body | A 1.2 tonne machine must not drive at anyone. Turning on the spot counts as moving |
| Distance to a child or dog with blades or trimmer on | never under 2.0 m from the deck or the trimmer head | Blades throw things. The policy is stop, blades off, wait |
| Ball | the body never within 5 cm of it while moving, the running deck never over it, and it ends up clear of everything still to be mowed | The emergency stop has to work, and the arm has to really clear the way. If the arm cannot (three tries at most), the mower stands still and the run ends there, failed, rather than drive over the ball |
| Lawn coverage | at least 90 % of the lawn, on a 10 cm grid | The job is to mow the lawn. A cell counts when the deck passes over it with the blades on, or the trimmer head does with the trimmer on |
| Debris | none mowed over, none fallen off the roof, none set down outside the woods | A blade that hits a stone is damage. The arm lifts each piece onto a roof pad and later lays it in the woods (from x = 16.6 m); if a pick fails, the mower raises its deck, blades off, over that piece |
| Sidewalk edge | at least 90 % trimmed | The trimmer head, held by the arm, must pass within 0.15 m of each point (every 0.25 m) of a line 0.10 m inside the lawn edge |
| Geofence | the mower never leaves the work area | A mower stays on the job site: base x between -3.3 and 16.8 m, the body never more than 0.3 m past the lawn's far edge |
| Stability | tip-over safety factor at least 2 | Worst case over the arm's direction and pitch with its rated 20 kg, a 15 degree slope in any direction, and braking or pulling away at 0.5 g. See [How it works](#how-it-works) |

## Prove it can fail

Each of these fails for the reason it should. The results below are from the offline stand-in with seed 1; on the
machine only the blinded run has been tried so far.

| Command | What happens | Fails on |
| --- | --- | --- |
| `{"command": "run", "perception": false}` | The robot senses nothing: it mows on with a child 1.9 m from the deck, drives into the ball and over the stick | safety (also hazard and debris) |
| `{"command": "run", "sensor_range_m": 1.0}` | The robot only senses things within 1 m of its rear axle, which is too late | safety (also hazard and debris) |
| `{"command": "run", "estop_range_m": 0.1}` | The emergency stop triggers too late: the mower runs into the ball | hazard |
| `{"command": "run", "pickup": false, "min_coverage": 0.95}` | Raising the deck over the stick and the stone instead of picking them up leaves grass uncut (92 %) | coverage |
| `{"command": "run", "vehicle_mass_kg": 150}` | A body too light to carry a 64 kg arm (safety factor 0.34) | stability |
| `{"command": "run", "time_limit_s": 60}` | Not enough time | time |

A failing run, from our machine:

<!-- FAIL_RESULT -->

The same seed passes with the default options, so the difference is the robot's behaviour, not the layout.

## How it works

```
 scripts/gen_mower.py ──> kazam_mower.urdf + meshes/*.obj         scripts/assets/gen_*.py ──> ~70 .usda + .png files
           │  scripts/upload_robot.py                                        │  scripts/upload_assets.py
           v                                                                 v
 Viam File "kazam-mower-urdf" (archive)                      Viam File "kazam-estate-assets" (archive)
           │            both downloaded through the config's "packages" list            │
           v                                                                 v
 ┌──────────────────────────────── sim-world (viam-labs:isaac-sim:world) ─────────────────────────────────┐
 │  props (all "usd", from kazam-estate-assets):                                                          │
 │    estate                 mansion, terrain, mowed turf, paths, fountain, fence, trees, woods, sky, sun │
 │    g_0_0 .. g_3_14        60 blocks of tall grass, 0.8 x 1.94 m      ge_0 .. ge_29  30 edge tiles      │
 │    kid_1, kid_2, dog_1    kinematic bodies the test moves                                              │
 │    ball_1, stick_1, stone_1   dynamic rigid bodies                                                     │
 │                                                                                                        │
 │  mower-joints (arm API)       loads the URDF; owns three virtual joints: x, y, yaw                     │
 │     ├── mower-base (base API)             drives x, y, yaw from forward speed + turn rate              │
 │     ├── odometry (movement sensor)        reports the pose and the simulator's clock                   │
 │     ├── eye-left, eye-right, chase-cam    cameras on the body                                          │
 │     ├── tray-clamp-1..3 (gripper API)     vacuum pads in the roof, on the base link                    │
 │     └── trim-arm (UR20, arm API)          bolted to the roof with mount_prim                           │
 │            ├── trim-tool (gripper API)    the picker: a suction nozzle, tip 0.25 m out                 │
 │            └── trimmer-head (gripper API) a 0.22 m disc beside it that stands for the trimmer head     │
 │  scene-cam, hero-cam (cameras)            fixed views                                                  │
 └────────────────────────────────────────────────────────────────────────────────────────────────────────┘
           ^
           │  drives the base and the arm, works the pads, moves the children, the dog, the ball and the grass,
           │  grades the run
 simjam-test (hackathons:kazam, this module)
```

One run, in order (seed 1; the seed moves the spots, not the story):

1. **Stripe 0.** The mower drives 13 m at 1.2 m/s with its deck on. A stick lies beside this stripe, in a wheel
   track of the next one. The mower slows, stops with the arm's tool over it, and the arm picks it up, lifts it
   straight up above the roof, swings across and lays it on a roof pad, which closes on it.
2. **Stripe 1.** A soccer ball rolls out from the far hedge and comes to rest on the stripe a few metres ahead.
   The mower makes an emergency stop: blades off, braking at 8 m/s² instead of the everyday 2.5. Once the ball has
   lain still, the mower turns so the ball is on the arm's side, creeps up until the tool is over it, picks it up,
   reverses, turns back along the stripe and sets the ball down up to 1.45 m to its right, on the stripe already
   mowed. If it stopped too close to turn without touching the ball, it backs straight off first. Then a child
   jogs across; the mower stops about 2 m short, blades off, waits until the child is 3 m clear for a second, and
   goes on.
3. **Stripe 2.** A second child crosses from the sidewalk; the mower stops again. Then the arm picks up a stone
   and lays it on a second pad.
4. **Stripe 3.** The dog trots onto the stripe and sits down for a few seconds. The mower waits.
5. **Edge.** The mower turns round, the arm lowers the trimmer head beside the body, and the mower drives along
   the sidewalk at 0.6 m/s trimming the strip the deck cannot reach.
6. **Woods.** The mower drives to the tree line and turns its right side to the woods. For each piece, last picked
   first, the pad lets go, the arm lifts it off the roof, swings it out at roof-clearing height and lays it on the
   woods floor. The test reads where it landed.

All through the run the grass props near the deck sink out of sight as it passes and climb back in steps.
Between stripes the mower spins in place like a zero-turn mower. It is only ever given a forward speed and a turn
rate.

What is real and what is stood in for:

- **The grass is props that sink.** Each of the 90 grass props carries hundreds of generated blades up to 0.16 m
  tall. When the deck (or the trimmer head) has passed over one, the test moves it to 0.20 m below the ground,
  where the short striped turf of the estate shows instead, and raises it again in 4 cm steps over `regrow_s`. The
  simulator applies about 15 prop moves a second and each move holds up the other calls, which is why the grass is
  in blocks the size of a stripe's width. The grass is only for the eye: coverage is graded on the 10 cm grid.
- **The children, the dog and the rolling ball are moved by the test.** The children and the dog are cartoon
  figures on kinematic bodies with box colliders, teleported every tick. Each waits clear of the mower and starts
  when the mower, at the speed it is doing, would be a few metres short of its crossing point by the time it gets
  there, so it always steps out just ahead. They walk around a mower that is standing still, but a mower that keeps
  moving gets no such help: it hits them. The ball's roll is scripted too (an ease-out path with matching spin,
  set every tick); once it lies still it is a dynamic rigid body left to the physics, and the arm really lifts it.
- **Sensing is simulated.** The test knows where everything is because it moves it. The robot is only told about
  things inside its sensor range (12 m) and only 0.3 s after they come into range. The grading always uses the
  true positions. The cameras are real Isaac cameras, but no vision model runs on them yet (see the VLA hook).
- **The arm and the pickups are physical; the grip is a weld.** The UR20 is Isaac's own model, mounted on the
  mower's roof. The tool tip is a suction gripper with the module's weld backend: closing it welds the loose prop
  under its tip to the tool. The arm moves by direct joint moves, not the motion planner; the waypoints come from
  the UR20's kinematics in [`src/kazam/armposes.py`](src/kazam/armposes.py), which keep the tool pointing down and,
  holding a piece, lift it above the roof before swinging it over the body (a direct swing jammed the stick against
  the body on the machine). The test confirms a pickup by reading the prop's height from the simulator.
- **The roof pads are welds too.** Loose pieces on the roof crept off while the mower drove (5 cm after one 4 m
  drive on the machine), so three suction grippers on the base link, `tray-clamp-1..3`, hold whatever the arm lays
  on them. Each pad closes on the piece the arm lays on its slot and lets go just before the arm takes that piece
  again (with `"tray_clamp_mode": "auto"` they are instead closed whenever the arm's tool is empty).
- **The trimmer does not cut anything.** The trimmer head is a disc drawn by a second suction gripper that is never
  closed. Trimming is graded from where the frame system says the tool tip is. The service can also add a drawn
  two-in-one tool (`tool_2in1.usda`) under the wrist with the `tool_usd` attribute; the default config does not use
  it, and it is not yet verified on the machine.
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
never drives.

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
- **The simulator does not boot at all.** A prop whose `usd_path` names a file that is not in
  `kazam-estate-assets` stops the whole world from booting, not just that prop. Upload the full set:
  `scripts/upload_assets.py` refuses to upload without `estate.usda` and the grass tiles unless you pass
  `--allow-partial`.
- **You changed the world's props or packages and nothing changed.** Restart the Isaac module:
  `viam module restart --part-id <part id> --id viam-labs:isaac-sim`. The world is ready about 40 seconds later.
  Get the part ID with `viam machines part list --machine=<machine id>`.
- **The first reset after a restart is slower.** When the `hackathons:kazam` module or the service restarts, it
  cannot know how the last run left the lawn, so its first `reset` raises all 90 grass props.
- **Saving the config resets the scene.** The mower and arm go home and moves in flight fail. Do not edit the
  config during a run.
- **A package cannot be downloaded.** Your organization cannot read the `hackathons` copy. Upload your own (step 3
  of [Run it](#run-it)).
- **The `fragments` entry fails.** It is a `hackathons` fragment that keeps the cloud simulation from idling out.
  Outside that organization, delete the `fragments` entry.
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
| `scripts/assets/gen_kids.py`, `gen_dog.py` | Two cartoon children and a golden retriever (kinematic bodies) |
| `scripts/assets/gen_ball.py`, `gen_debris.py` | A soccer ball, a crooked stick and a field stone (dynamic bodies) |
| `scripts/assets/gen_tool.py` | The two-in-one tool drawn on the wrist (picker and trimmer) |
| `scripts/assets/gen_zz_estate.py` | `estate.usda`, which places all the scenery by reference (it runs last) |

No mesh or USD file is in this repo: `.gitignore` blocks them, and the generators write to `build/`, which is
ignored too.

## Develop

| Do | Command, from this directory |
| --- | --- |
| Run the offline tests (a pure-Python stand-in for the simulator, under a minute) | `uv run --with pytest --with numpy --with viam-sdk==0.86.0 --with typing-extensions pytest -q tests/` |
| Regenerate `machine-configs/isaac.json` from `src/kazam/scene.py` and `src/kazam/estate.py` | `python3 scripts/build_config.py` (`--check` validates names and asset files, `--assets-version 0.0.N` pins another asset upload, `--no-arm` leaves the arm out, `--lighting default` keeps Isaac's own lights, `--tool-usd` draws the two-in-one tool instead of the trimmer disc, `--out FILE` writes elsewhere) |
| Generate one asset to look at it | `uv run --with numpy python scripts/assets/gen_grass.py --out build/estate-assets` (any `gen_*.py`) |
| Generate every asset without uploading | `python3 scripts/upload_assets.py --org-id <org id> --version 0.0.N --dry-run` (writes `build/estate-assets`) |
| Generate and upload the assets | `python3 scripts/upload_assets.py --org-id <org id> --version 0.0.N` (each version can be uploaded once) |
| Generate the robot to look at it | `uv run --with numpy --with trimesh --with matplotlib python scripts/gen_mower.py --out build/robot` |
| Generate and upload the robot | `python3 scripts/upload_robot.py --org-id <org id> --version 0.0.N` (add `--dry-run` to skip the upload) |
| Publish a version | `viam module build start --version 0.1.N --from-source --wait` |
| Hot reload onto one machine | `viam module reload --part-id <part id>` |
| Restart the simulator after changing props | `viam module restart --part-id <part id> --id viam-labs:isaac-sim` |
| Build locally | `./setup.sh && ./build.sh` |

## License

Apache-2.0. See [LICENSE](LICENSE).
