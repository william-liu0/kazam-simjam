# Videos

Every video of the Kazam estate mower is in this folder. There are two, each from a different camera, so neither
repeats the other. Both come from the same passing test run on the live Viam machine `kazam` (module 0.1.4, seed 1,
recorded at 2:29 PM on Sim Jam day).

Both show the first estate release: the arm unloads the debris in the woods, and there is no charging pad or trash
collection. If the live machine runs a later release, a run there looks different from these videos.

| # | Video | Camera | Length | What to watch for |
| --- | --- | --- | --- | --- |
| 01 | [01-full-run-chase-cam-with-captions.mp4](01-full-run-chase-cam-with-captions.mp4) | `chase-cam` behind the mower, with the `scene-cam` overview in the corner. A caption names each step; the top left shows the simulator clock, the share of the lawn mowed and the share of the edge trimmed. | 1:34 (about 2.3x) | **Start here.** The emergency stop for the soccer ball and the arm setting it aside, the stops for the two children and the dog, the stick and the stone going onto the roof pads, the edge trim, and the unloading at the woods. |
| 02 | [02-full-run-overview-scene-cam-2x.mp4](02-full-run-overview-scene-cam-2x.mp4) | `scene-cam`: the whole lawn, with the mansion behind it. | 1:46 (2x) | The whole job at once: the four stripes appearing, the grass growing back behind the deck, and the children and the dog crossing the lawn. |

[![01: the full passing run from chase-cam, with captions](posters/01-chase-cam.jpg)](01-full-run-chase-cam-with-captions.mp4)

[![02: the full run from the overview camera, at 2x](posters/02-scene-cam.jpg)](02-full-run-overview-scene-cam-2x.mp4)

What the `simjam-test` service's `status` returned for this run:

> PASS: mowed 99.0%, trimmed 100% of the edge, stopped 3 time(s) for people/animals (min clearance while moving
> 2.03 m), arm collected 2 piece(s) of debris and laid 2 in the woods, 1 emergency stop(s) 3.89 m short of ball_1
> which the arm set aside, tip-over safety factor 2.7.

On GitHub, click a video's name to open it. If it does not play on that page, use **View raw** or the download
button.
