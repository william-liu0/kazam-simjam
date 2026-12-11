# Kazam: an autonomous mower that stops for children, clears debris and trims the edge

A car-sized [Kazam](https://kazamrobotics.com) commercial mower mows a 12 m by 8 m lawn in NVIDIA Isaac Sim. Two
children and a dog step in front of it, a stick and a stone lie in its way, and a UR20 arm on its roof picks the
debris up and trims the sidewalk edge. The `simjam-test` service runs this mission once and passes it only if the
lawn is mowed, the edge is trimmed, the debris is dealt with and nobody was put at risk.

- Simulator: Isaac Sim in the Viam cloud (`viam-labs:isaac-sim` 0.0.7-rc6)
- Module: [`hackathons:kazam`](https://app.viam.com/module/hackathons/kazam), model `hackathons:kazam:simjam-test`
- Team: Kazam
- Video: TODO

## Run it

You need a Viam account in an organization that can start cloud simulations. Nothing has to be installed.

1. In the [Viam app](https://app.viam.com), create a machine.
2. On its **CONFIGURE** tab, switch to **JSON** view, replace everything with
   [`machine-configs/isaac.json`](machine-configs/isaac.json) and click **Save**. Outside the `hackathons`
   organization, delete the `fragments` entry at the end of the file first: it is that organization's fragment
   for keeping a cloud simulation from idling out.
3. The robot's URDF and meshes are not in this repo. The config's `packages` entry downloads them as the Viam File
   `kazam-mower-urdf` (version 0.0.1) from the `hackathons` organization. If your machine's LOGS say it cannot
   find or read that package, upload your own copy (needs [uv](https://docs.astral.sh/uv/) and the
   [Viam CLI](https://docs.viam.com/cli/overview/#install), then `viam login`):

   ```
   python3 scripts/upload_robot.py --org-id <your org id> --version 0.0.1
   ```

   It prints a `packages` entry. Put it in place of the old one in the JSON view (only the org id in `package`
   changes) and save. Find your org id with `viam organizations list`.
4. Start the machine's cloud simulation from the Viam app, as in Viam's guide
   [Set up a simulation](https://docs.viam.com/simulate/set-up-a-simulation) (the Isaac Sim in the Viam cloud
   steps). The simulation reports provisioning while a cloud GPU boots, then started.
5. Wait until every card on the CONFIGURE tab is free of errors. On our machine that was about two minutes after
   starting the simulation; Viam's guide warns that a world's first start can take minutes while Isaac Sim boots
   and builds its caches.
6. To watch, open the `scene-cam` camera on the CONTROL tab and turn on its stream. `eye-left` and `eye-right`
   show what the mower sees.

## Run the test

Send these from the `simjam-test` card's **DoCommand** box (CONFIGURE or CONTROL tab):

| Command | Does |
| --- | --- |
| `{"command": "reset"}` | Mower to its start pose, arm stowed, debris laid out, children and dog at their waiting spots. Returns `{"reset": true, "seed": 1, "debris": [...]}` |
| `{"command": "run"}` | Runs the whole mission once (about two and a half minutes) and grades it. Returns `passed`, `summary` and `metrics` |
| `{"command": "status"}` | The last run's result, or `{"running": true, "phase": ..., "progress": ...}` while a run is going |
| `{"command": "run", "seed": 7}` | Another layout: debris spots, crossing points, walking speeds and the dog's pause all come from the seed. `reset` takes `seed` too |
| `{"command": "run", "wait": false}` | Starts the run and returns at once; poll `status` for the result. A run also carries on to its verdict if your client gives up waiting, and `status` then has it |
| `{"command": "stop"}` | Ends a run in progress. It is graded as failed |
| `{"command": "list_scenarios"}` | Every option `run` takes and what it proves |

`run` resets first when the scene is not fresh, so a bare `run` always works. The default seed is 1, so a bare
`run` is repeatable. While a run is going, `run` and `reset` are refused with a note to use `status` or `stop`.
As each stripe is finished, a lighter band appears on the lawn, so the scene camera shows the stripes build up.

A passing run, from our machine:

<!-- PASS_RESULT -->

The task is `run_task` in [`src/models/simjam_test.py`](src/models/simjam_test.py); the mission itself is
[`src/kazam/mission.py`](src/kazam/mission.py). The lawn, the stripes, the robot's size and the names of the props
are in [`src/kazam/scene.py`](src/kazam/scene.py).

## What it checks

A run passes only if every row holds. The summary of a failed run names the first row that did not.

| Criterion | Threshold | Why |
| --- | --- | --- |
| Lawn coverage | at least 90 % of the lawn, on a 10 cm grid | The job is to mow the lawn. A cell counts when the deck passes over it with the blades on, or the trimmer head does with the trimmer on |
| Distance to a child or dog while moving | never under 0.8 m from the body | A 1.2 tonne machine must not drive at anyone. Turning on the spot counts as moving |
| Distance to a child or dog with blades or trimmer on | never under 2.0 m from the deck or the trimmer head | Blades throw things. The policy is stop, blades off, wait |
| Debris | none mowed over, none lost | A blade that hits a stone is damage. The arm lifts each piece into the roof tray, and it must still be there at the end; if a pick fails the mower raises its deck, blades off, over that piece |
| Sidewalk edge | at least 90 % trimmed | The trimmer head, held by the arm, must pass within 0.15 m of each point of the edge |
| Geofence | the mower never leaves the work area | A mower stays on the job site |
| Stability | tip-over safety factor at least 2 | Worst case over the arm's direction and pitch with its rated 20 kg, a 15 degree slope in any direction, and braking or pulling away at 0.5 g. See [How it works](#how-it-works) |
| Time | done within 240 simulated seconds | A stuck or looping robot fails |

## Prove it can fail

Each of these fails for the reason it should:

| Command | What happens | Fails on |
| --- | --- | --- |
| `{"command": "run", "perception": false}` | The robot senses nothing: it drives at the children, into the dog sitting on its stripe, and over the debris | safety |
| `{"command": "run", "sensor_range_m": 1.0}` | The robot only senses things within 1 m of its rear axle, which is too late | safety |
| `{"command": "run", "vehicle_mass_kg": 150}` | A body too light to carry a 64 kg arm | stability |
| `{"command": "run", "min_coverage": 0.995}` | A coverage target the turns cannot meet | coverage |
| `{"command": "run", "time_limit_s": 60}` | Not enough time | time |

A blinded run, from our machine:

<!-- FAIL_RESULT -->

The same seed passes with perception on, so the difference is the robot's behaviour, not the layout.

## How it works

```
 scripts/gen_mower.py ──> kazam_mower.urdf + meshes/*.obj        (generated, never committed)
           │  scripts/upload_robot.py
           v
 Viam File "kazam-mower-urdf" (archive package, hackathons org)
           │  downloaded through the config's "packages" entry
           v
 ┌──────────────────────── sim-world (viam-labs:isaac-sim:world) ────────────────────────┐
 │  lawn, sidewalk, planter, hedge, bench           kid_1, kid_2, dog_1, stick_1, stone_1  │
 │                                                                                        │
 │  mower-joints (arm API)   loads the URDF; owns three virtual joints: x, y, yaw         │
 │     ├── mower-base (base API)               drives x, y, yaw from forward speed + turn │
 │     ├── odometry (movement sensor)          reports the pose and the simulator's clock │
 │     ├── eye-left, eye-right (cameras)       in the mower's "eyes"                      │
 │     └── trim-arm (UR20, arm API)            bolted to the roof with mount_prim         │
 │            └── trim-tool (gripper API)      a vacuum nozzle: picks debris, marks the   │
 │                                            trimmer head                                │
 │  scene-cam (camera)                         overview                                   │
 └────────────────────────────────────────────────────────────────────────────────────────┘
           ^
           │  moves the children and the dog, drives the base and the arm, grades the run
 simjam-test (hackathons:kazam, this module)
```

One run, in order:

1. **Stripe 0.** The mower drives 13 m at 1.2 m/s with its 78-inch deck on. A stick lies beside this stripe, in a
   wheel track of the next one. The mower stops with the arm's tool over it. The arm picks the stick up, lifts it
   straight up above the roof, swings it over the roof tray and lowers it in.
2. **Stripe 1.** A child jogs across from the far side. The mower stops about 2 m short, blades off, waits until the
   child is 3 m clear for a second, and goes on.
3. **Stripe 2.** A second child crosses from the sidewalk; the mower stops again. Then the arm picks up a stone.
4. **Stripe 3.** The dog trots onto the stripe and sits down for a few seconds. The mower waits.
5. **Edge.** The mower turns round, the arm lowers the trimmer head beside the body, and the mower drives along
   the sidewalk trimming the strip the deck cannot reach.

Between stripes the mower spins in place like a zero-turn mower. It is only ever given a forward speed and a turn
rate.

What is real and what is stood in for:

- **The children and the dog are set off by the mower itself.** Each waits clear of the mower and starts when the
  mower, at the speed it is doing, would be a few metres short of its crossing point by the time it gets there. So
  it always steps out just ahead, however long the mower was held up earlier. They are boxes that the test moves.
  They walk around a mower that is standing still, but a mower that keeps moving gets no such help: it hits them.
- **Sensing is simulated.** The test knows where everything is because it moves it. The robot is only told about
  things inside its sensor range (12 m) and only 0.3 s after they come into range. The grading always uses the
  true positions. The eye cameras are real Isaac cameras, but no vision model runs on them yet (see the VLA hook).
- **The arm, the pickup and the trimming are physical.** The UR20 is Isaac's own model, mounted on the mower's
  roof; the test moves it between six joint poses that were checked on the machine (stow, hover, pick or trim,
  lift, over the tray, drop). The nozzle attaches whichever loose prop is under its tip, and the test confirms a
  pickup by reading the prop's height on the roof from the simulator. The base stops within a few centimetres of
  the pick point and the arm's shoulder turns to take up the rest. A carried piece goes up before it goes across:
  swung straight from the side to the tray, the stick caught on the body and jammed the wrist. If a move fails
  while the tool holds something, the tool lets go, so a stuck piece cannot block the arm for the rest of the run.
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

- **The first start takes minutes.** Isaac builds its shaders. Wait until the cards are free of errors before
  sending `run`.
- **You changed the world's props and nothing changed.** Restart the Isaac module:
  `viam module restart --part-id <part id> --id viam-labs:isaac-sim`. Get the part ID with
  `viam machines part list --machine=<machine id>`.
- **Saving the config resets the scene.** The mower and arm go home and moves in flight fail. Do not edit the
  config during a run.
- **`kazam-mower-urdf` cannot be downloaded.** Your organization cannot read the `hackathons` copy. Run
  `scripts/upload_robot.py` with your org id (step 3 of [Run it](#run-it)).
- **The `fragments` entry fails.** It is a `hackathons` fragment that keeps the cloud simulation from idling out.
  Outside that organization, delete the `fragments` entry.
- **A run fails.** That is a real result. Read `summary` and `metrics.timeline`, then replay the layout with
  `{"command": "run", "seed": <seed from metrics>}`.
- **A pick fails.** The run still passes if the mower raises its deck over that piece; `metrics.pickup_failures`
  names it.

## Assets

Every robot mesh is generated by [`scripts/gen_mower.py`](scripts/gen_mower.py) from numbers in that file. It is our
own work, Apache-2.0. The UR20 arm is the `ur20` asset from Isaac's asset library, loaded by `viam-labs:isaac-sim`.
The lawn, sidewalk, children, dog and debris are primitive boxes defined in the world's `props`. There are no
third-party meshes and no mesh files in this repo.

## Develop

| Do | Command, from this directory |
| --- | --- |
| Run the offline tests (a pure-Python stand-in for the simulator, a few seconds) | `uv run --with pytest --with viam-sdk==0.86.0 --with typing-extensions pytest -q tests/` |
| Regenerate `machine-configs/isaac.json` from `src/kazam/scene.py` | `python3 scripts/build_config.py` |
| Generate the robot to look at it | `uv run --with numpy --with trimesh --with matplotlib python scripts/gen_mower.py --out build/robot` |
| Generate and upload the robot | `python3 scripts/upload_robot.py --org-id <org id> --version 0.0.N` (add `--dry-run` to skip the upload) |
| Publish a version | `viam module build start --version 0.0.N --from-source --wait` |
| Hot reload onto one machine | `viam module reload --part-id <part id>` |
| Build locally | `./setup.sh && ./build.sh` |

## License

Apache-2.0. See [LICENSE](LICENSE).
