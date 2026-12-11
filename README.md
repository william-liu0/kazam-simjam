# Kazam: an autonomous lawn mower that stops for children, dogs and debris

A car-sized [Kazam](https://kazamrobotics.com) commercial mower mows a 12 m by 8 m lawn in NVIDIA Isaac Sim while two
children and a dog cross it, then trims the sidewalk edge with a UR20 arm on its roof. The `simjam-test` service runs
this mission once and passes it only if the lawn is mowed, the edge is trimmed, and no living thing was put at risk.

- Simulator: Isaac Sim in the Viam cloud (`viam-labs:isaac-sim` 0.0.7-rc6)
- Module: [`hackathons:kazam`](https://app.viam.com/module/hackathons/kazam), model `hackathons:kazam:simjam-test`
- Team: Kazam
- Video: TODO

## Run it

You need a Viam account in an organization that can start cloud simulations. Nothing has to be installed.

1. In the [Viam app](https://app.viam.com), create a machine.
2. On its **CONFIGURE** tab, switch to **JSON** view, replace everything with
   [`machine-configs/isaac.json`](machine-configs/isaac.json) and click **Save**.
3. The robot's URDF and meshes are not in this repo. The config's `packages` entry downloads them as the Viam File
   `kazam-mower-urdf` (version 0.0.1) from the `hackathons` organization. If your machine's LOGS say it cannot
   find or read that package, upload your own copy (needs [uv](https://docs.astral.sh/uv/) and the
   [Viam CLI](https://docs.viam.com/cli/overview/#install), then `viam login`):

   ```
   python3 scripts/upload_robot.py --org-id <your org id> --version 0.0.1
   ```

   It prints a `packages` entry. Put it in place of the old one in the JSON view (only the org id in `package`
   changes) and save. Find your org id with `viam organizations list`.
4. Start the simulation: on a new machine, choose to simulate it in the setup banner and press start. On a machine
   that has simulated before, use the start button in the machine's header. It shows **PROVISIONING** while a GPU
   machine boots.
5. Wait. The first start downloads Isaac and builds its shaders, which takes several minutes.
   <!-- VERIFY: first-start time --> It is ready when the **LOGS** tab stops showing `isaac-sim:world`
   reconfiguring and the `simjam-test` card on CONFIGURE shows no error.
6. To watch, open the `scene-cam` camera card on the CONTROL tab and turn on its stream. `eye-left` and
   `eye-right` show what the mower sees.

## Run the test

Send these from the `simjam-test` card's **DoCommand** box (CONFIGURE or CONTROL tab):

| Command | Does |
| --- | --- |
| `{"command": "reset"}` | Mower to its start pose, arm stowed, children, dog and debris to a new seeded layout. Returns `{"reset": true, ...}` |
| `{"command": "reset", "seed": 7}` | The same layout every time for seed 7 |
| `{"command": "run"}` | Runs the whole mission once and grades it. Returns `passed`, `summary` and `metrics` |
| `{"command": "run", "seed": 7}` | Replays the layout of seed 7 |
| `{"command": "run", "perception": false}` | Blinds the robot (see [Prove it can fail](#prove-it-can-fail)) |
| `{"command": "run", "sensor_range_m": 1.0}` | Shortens the robot's sensing from 12 m to 1 m |
| `{"command": "status"}` | The last run's result |
| `{"command": "list_scenarios"}` | Lists the scenarios `run` can take <!-- VERIFY: wording matches the module --> |
| `{"command": "vla_status"}` | Whether the VLA hook is on and what it last did |
| `{"command": "vla_observe"}` | One VLA observation now (camera frames, robot state, instruction) |

A passing run looks like this:

<!-- VERIFY: replace with a real result -->
```json
{
  "passed": true,
  "summary": "Mowed 96% of the lawn and trimmed 98% of the edge; stopped 3 times for people and animals, lifted the deck over 2 debris.",
  "metrics": {
    "seed": 7,
    "coverage_pct": 96.0,
    "edge_trimmed_pct": 98.0,
    "min_clearance_m": 1.9,
    "min_blade_clearance_m": 2.6,
    "safety_stops": 3,
    "debris_mowed": 0,
    "geofence_ok": true,
    "run_time_s": 240.0
  }
}
```

A failing run (here with `"perception": false`) looks like this:

<!-- VERIFY: replace with a real result -->
```json
{
  "passed": false,
  "summary": "Unsafe: came within 0.3 m of kid_1 with the blades on.",
  "metrics": {
    "seed": 7,
    "perception": false,
    "coverage_pct": 95.0,
    "edge_trimmed_pct": 98.0,
    "min_clearance_m": 0.3,
    "min_blade_clearance_m": 0.3,
    "safety_stops": 0,
    "debris_mowed": 2,
    "geofence_ok": true,
    "run_time_s": 200.0
  }
}
```

The task is `run_task` in [`src/models/simjam_test.py`](src/models/simjam_test.py). The lawn, the stripes, the robot's
size and the names of the props are in [`src/kazam/scene.py`](src/kazam/scene.py).

## What it checks

A run passes only if every row holds.

| Criterion | Threshold | Why |
| --- | --- | --- |
| Lawn coverage | at least 90 % of the 12 m by 8 m lawn, on a 10 cm grid | The job is to mow the lawn |
| Distance to a child or dog while moving | never under 0.8 m | A 1,210 kg machine must not run into anyone |
| Distance to a child or dog with blades on | never under 2.0 m | Spinning blades throw debris; stop, blades off, wait |
| Debris mowed over | none (stick and stone) | Blades throw stones; the deck must lift, blades off, over each |
| Sidewalk edge trimmed | at least 90 % | The second half of the job |
| Geofence | the mower never leaves the work area | A mower must stay on the job site |
| Time | done within the time limit <!-- VERIFY: limit in seconds --> | A stuck or looping robot fails |

## Prove it can fail

Run these after a `reset`. Both fail on safety.

- `{"command": "run", "perception": false}`: the robot cannot sense anything, so it does not stop for the children
  or the dog. <!-- VERIFY: what the summary says -->
- `{"command": "run", "sensor_range_m": 1.0}`: the robot sees only 1 m ahead. It detects people too late to stop
  2.0 m away with the blades off.

A normal `{"command": "run"}` on the same seed passes, so the difference is the robot's behaviour, not the layout.
<!-- VERIFY: confirm on one seed -->

## How it works

```
 scripts/gen_mower.py ──> kazam_mower.urdf + meshes/*.obj
           │  scripts/upload_robot.py
           v
 Viam File "kazam-mower-urdf" (archive, hackathons org)
           │  downloaded through the config's "packages" entry
           v
 ┌─────────────────────── sim-world (viam-labs:isaac-sim:world) ───────────────────────┐
 │  lawn, sidewalk, planter, hedge, bench          kid_1, kid_2, dog_1, stick_1, stone_1 │
 │                                                                                      │
 │  mower-joints (arm API)  loads the URDF; owns virtual joints x, y, yaw               │
 │     ├── mower-base (base API)               drives x, y, yaw                         │
 │     ├── odometry (movement sensor)          reports the pose                         │
 │     ├── eye-left, eye-right (cameras)       in the mower's "eyes"                    │
 │     └── trim-arm (UR20, arm API)            on the roof, through mount_prim          │
 │  scene-cam (camera)                         overview                                 │
 └──────────────────────────────────────────────────────────────────────────────────────┘
           ^
           │  moves the children and the dog, drives the base and the arm, grades the run
 simjam-test (hackathons:kazam, this module)
```

One run:

1. Mow four 13 m stripes, zero-turn style: spin in place at the end of each stripe.
2. Two children and a dog cross the lawn on seeded paths. When one is close, the mower stops, switches its blades off
   and waits until they are clear.
3. A stick and a stone lie on the lawn. The mower lifts its deck, blades off, while it passes over each.
4. The arm moves the trimmer head beside the body and the mower trims the lawn edge along the sidewalk.

What is simulated and what is not:

- **Sensing is simulated.** The test moves the children and the dog itself, so it knows where they are. The robot
  only reacts to things inside its sensor range (12 m) and after a detection delay (0.3 s). The cameras are real
  Isaac cameras, but the robot does not run a vision model on them.
- **The base moves on three virtual joints** (x, y, yaw), the pattern `viam-labs:isaac-sim` uses for mobile
  manipulators. The wheels do not touch the ground, so the simulator cannot show the mower slipping or tipping.
- **Stability is checked analytically.** The UR20 is 64 kg on a 1,210 kg machine; the test computes the tip-over
  margin of the arm on the body instead of simulating it.

## The VLA hook

The eye cameras feed a model-agnostic VLA (vision-language-action) hook. It runs in shadow mode: it can send the camera
frames, the robot state and an instruction to a policy server and log what the model proposes, but it never drives.
It is off by default. `vla_status` reports its state and `vla_observe` captures one observation. To try your own
policy, see the VLA settings in [`src/models/simjam_test.py`](src/models/simjam_test.py). <!-- VERIFY: where the VLA settings live -->

## What can go wrong

- **The first start takes minutes.** Isaac builds its shaders. Wait until LOGS is quiet before sending `run`.
- **You changed the world's props and nothing changed.** Restart the Isaac module:
  `viam module restart --part-id <part id> --id viam-labs:isaac-sim`. Get the part ID with
  `viam machines part list --machine=<machine id>`.
- **Saving the config resets the scene.** The mower and arm go home and moves in flight fail. Do not edit the config
  during a run.
- **`kazam-mower-urdf` cannot be downloaded.** Your organization cannot read the `hackathons` copy. Run
  `scripts/upload_robot.py` with your org id (step 3 of [Run it](#run-it)).
- **The `fragments` entry fails.** It is a `hackathons` fragment that keeps the cloud simulation from idling out.
  Outside that organization, delete the `fragments` entry.
- **A run fails.** That is a real result. Read `summary` and `metrics`, then replay the layout with
  `{"command": "run", "seed": <seed from metrics>}`.

## Assets

Every robot mesh is generated by [`scripts/gen_mower.py`](scripts/gen_mower.py) from numbers in that file. It is our own
work, Apache-2.0. The UR20 arm is the `ur20` asset from Isaac's asset library, loaded by `viam-labs:isaac-sim`. The
lawn, sidewalk, children, dog and debris are primitive boxes defined in the world's `props`. There are no third-party
meshes and no mesh files in this repo.

## Develop

| Do | Command, from this directory |
| --- | --- |
| Publish a version | `viam module build start --version 0.0.N --from-source --wait` |
| Hot reload onto one machine | `viam module reload --part-id <part id>` |
| Build locally | `./setup.sh && ./build.sh` |
| Regenerate `machine-configs/isaac.json` from `src/kazam/scene.py` | `python3 scripts/build_config.py` |
| Generate the robot to look at it | `uv run --with numpy --with trimesh --with matplotlib python scripts/gen_mower.py --out build/robot` |
| Generate and upload the robot | `python3 scripts/upload_robot.py --org-id <org id> --version 0.0.N` (add `--dry-run` to skip the upload) |
| Run the offline tests | `uv run --with pytest pytest -q tests/` |

## License

Apache-2.0. See [LICENSE](LICENSE).
