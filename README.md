# Kazam: randomized pick-and-place test for a Lite6 in Isaac Sim

A UFactory Lite6 with its gripper stands next to a blue bin. Every `reset` drops a red 31 mm block at a
**random spot and angle** on the floor in front of the arm. `run` locates the block, turns the gripper to match
its angle, picks it up with Viam's motion planner, lifts it over the bin wall and drops it. The run **passes only
if the block ends up inside the bin, below its rim**. If the grasp slips, the block bounces out or a plan fails,
`run` reports `passed: false` and says why.

Because each placement comes from a seed, a failing run can be replayed exactly with `{"command": "reset", "seed": <n>}`.
That makes this cell a small regression test for grasping code: swap in your own `run_task` and see how often
it passes over many random placements.

- Simulator: Isaac Sim in the cloud (Viam simulation sandbox), module `viam-labs:isaac-sim` 0.0.7-rc6
- Module: [`hackathons:kazam`](https://app.viam.com/module/hackathons/kazam), model `hackathons:kazam:simjam-test`
- Team: Kazam
- Video: TODO

## Run it

You need a Viam account in an organization with the simulation sandbox enabled. Nothing has to be installed.

1. In the [Viam app](https://app.viam.com), create a machine.
2. On its **CONFIGURE** tab, switch to **JSON** view, replace everything with
   [`machine-configs/isaac.json`](machine-configs/isaac.json) and click **Save**.
3. Start the simulation: on a new machine, choose to simulate it in the setup banner and press start.
   On a machine that has simulated before, use the start button in the machine's header. It shows
   **PROVISIONING** while a GPU machine boots.
4. Wait about 2 to 5 minutes. The first boot downloads Isaac and builds its shaders. It is ready when the
   **LOGS** tab stops showing `isaac-sim:world` reconfiguring and the `simjam-test` service card on
   CONFIGURE shows no error.
5. Optional: to watch, open the `scene-cam` camera card (CONTROL tab) and turn on its stream, or use the
   **3D SCENE** tab.

## Run the task

Send these to the `simjam-test` service, from its card's **DoCommand** box on the CONFIGURE or CONTROL tab:

| Command | Does | Returns |
| --- | --- | --- |
| `{"command": "reset"}` | Arm home, block to a new random spot and angle | `{"reset": true, "seed": ..., "block_mm": [x, y], "yaw_deg": ...}` |
| `{"command": "reset", "seed": 42}` | The same placement every time for seed 42 | as above |
| `{"command": "run"}` | Pick the block and drop it in the bin, once | `{"passed": true or false, "summary": "...", "metrics": {...}}` |
| `{"command": "status"}` | Nothing | The last `run` result |

A run takes about a minute; the arm moves at 30 degrees per second. `run` resets on its own if you didn't
reset since the last run, so pressing `run` again and again tests a new placement every time.

How `run` decides: after the grab it lifts to 200 mm and checks that the block rose at least 60 mm (otherwise
`"Missed the grasp"`). After the drop it reads the block's pose from the simulator and passes if the block's
centre is inside the bin's 150 x 150 mm footprint and below the 80 mm rim.

`metrics` includes the seed and placement, the gripper angle used, whether the block was grasped, where it
ended up, how far that is from the bin centre, and `run_time_s`.

The task is `run_task` in [`src/models/simjam_test.py`](src/models/simjam_test.py); the placement area, bin
size and approach heights are service attributes with defaults (see `DEFAULTS` at the top of that file).

## Verified runs

Live on the cloud sandbox (Isaac Sim, `viam-labs:isaac-sim` 0.0.7-rc6), December 11, 2026:

| Seed | Block at (mm) | Yaw | Result | Landed from bin centre | Run time |
| --- | --- | --- | --- | --- | --- |
| 864377 | (248, 103) | -28 deg | passed | 9 mm | 15.7 s |
| 457505 | (227, 148) | 14 deg | passed | 8 mm | 13.7 s |
| 260370 | (213, 89) | -22 deg | passed | 9 mm | 15.4 s |

Replay any of them with `{"command": "reset", "seed": <seed>}` and then `{"command": "run"}`.

## What can go wrong

- **`run` says it can't find `pick_block`, or resources show errors right after starting**: Isaac is still
  booting. Wait until the LOGS tab is quiet and try again.
- **Saving the config while a run is in progress** resets the scene: the arm goes home and the move in flight
  fails. Leave the config alone during a run.
- **The simulation stopped on its own**: cloud simulations stop after a while with no movement. Start it again
  from the machine header.
- **A run fails**: that is a real result. Read `summary` and `metrics`, then replay the same placement with
  `{"command": "reset", "seed": <seed from metrics>}` followed by `{"command": "run"}`.

## Assets

No custom meshes. The Lite6 arm and gripper are the `lite6` and `lite6_gripper` assets that ship with
`viam-labs:isaac-sim`; the block and bin are primitive cubes defined in the world's `props`. The cell is adapted
from [`examples/pick/lite6-pick.json`](https://github.com/viam-labs/example-isaac-simulations/tree/main/examples/pick)
in viam-labs/example-isaac-simulations (Apache-2.0).

## Develop

| Do | Command, from this directory |
| --- | --- |
| Publish a version | `viam module build start --version 0.0.N --from-source --wait` |
| Hot reload onto one machine | `viam module reload --part-id <part id>` |
| Build locally | `./setup.sh && ./build.sh` |

## License

Apache-2.0. See [LICENSE](LICENSE).
