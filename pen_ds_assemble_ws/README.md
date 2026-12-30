# Pen cap assembly with DS coupling: Franka FR3 + HEAL

A copy of `pen_pick_assemble_ws` (state of 2026-12-26, uncommitted changes included) in which the two arms meet at the
hand-over paced by a dynamical-systems coupling. Its DS math comes from `~/iitgn_assm` (Debojit's RC-DS) and is copied to
`pen_ds_assemble/ds_toolbox/` (only an import path changed). Detection, planning, grippers, taught poses and single steps are those of
the old workspace; its README explains them. This workspace has its own package name, config and `data/state.json`.

**On the real robots since 2026-12-27.** First batch at full speed (12:28): 3 of 3 capped, cycles 19.8 and 19.5 s (first one 24.5 s,
from home), 67 s in all. cuRobo and `--turns` have only run with simulated arms. The hand-over (`franka_tcp_world`) and the pick height
(`tip_clearance_m`) were set that day with a slightly loose gripper attachment: **line up again after it has been fixed.**

## Sequence B ("rolling meet")

1. Both arms pick on their own, as before.
2. Each arm has ONE path from the lift to the meeting. The arm that is ahead slows down (temporal coupling).
3. Franka slides in without stopping, unless HEAL's hand is still in the cap tray. HEAL already covers the first 15 mm of
   the push, where nothing can touch yet.
4. A gate opens when Franka stands still and nib and cap are in line. HEAL pushes at the old speeds.
5. HEAL opens, Franka drops the pen, the next pair has been planned during the push.

The coupling (`ds_sync.py`) only sets the pace, between 0 and 100 % of the checked plan. It changes the path in one case: HEAL
follows a measured sideways offset of the pen by up to 2 mm. HEAL's own lag along the push never slows it down, because
that lag is the only sign of contact. Not in line for 5 s, or no joint states from Franka: both arms stop, nothing is released.

The gate compares joint positions with the plan. It does **not** see how the pen or cap really sits in the fingers.

## Run

```bash
cd ~/Saikrishna/pen_ds_assemble_ws && source /opt/ros/humble/setup.bash && source ~/franka_ros2_ws/install/setup.bash && source ~/Debojit_WS/addverb_ws/install/setup.bash && source install/setup.bash && export ROS_DOMAIN_ID=37
```

| Command (`ros2 run pen_ds_assemble pick_assemble ...`) | What it does |
|---|---|
| `fast --cycles 1 --speed 0.5 --pause` | first try: half speed, asks before the push (the push keeps its own speed) |
| `fast --cycles 7` | sequence B |
| `fast --cycles 7 --sync events` | the old stops, for comparison |
| `fast --cycles 7 --turns` | one arm at a time, for comparison |
| `fast --cycles 7 --turns --dry-run` | plan and times only. Its detection rewrites this workspace's `state.json` |

Settings: `fast.sync`, `fast.turns`, `fast.ds.*`, `fast.resist_lag_m` in `config/pick_assemble.yaml`.

## Pause for something new in the work area

`fast --watch` (speed 0.3 at most): the overhead depth camera is compared with the empty scene from before the start. Something new
that is not an arm = both arms slow down along their paths and stand still, also during the push. When it is not seen any more for 3 s
the program asks: **look first**, then Enter = go on. No pictures or no joint angles = pause; the watcher ends = both arms stop.
`pick_assemble watch` tries it without moving.

**Not a safety device.** Up to about 1.5 s pass until the arms stand still (the pen's tip travels up to about 20 cm). Not seen: black or
shiny things without depth, anything closer than 8 cm to an arm (4 cm to hands, pen and cap) or hidden below it, lower than 8 cm, or there
before the start. **When both arms meet, they hide most of the space around the pen from the camera.** The path never turns away from
an obstacle: only cuRobo does that, for boxes in the config. Tested with simulated arms and pictures (`test/test_watch.py`).
Settings: `watch` in the config; the arm shapes come from `curobo_server/make_robots.py`.

## Obstacles seen by the camera

Before every `fast` run the overhead camera looks for things standing in the work area (`obstacles.py`) and gives them to the checks
and to cuRobo as boxes, for that run only; nothing is typed in. The terminal lists them, `obstacles.png` in the detection's folder shows
them (red: top, yellow: on the table). A blocked way goes around with cuRobo, the drop is moved or turned (`fast.drop_ways`); where
nothing works the run is refused before anything moves.

Not seen: lower than 0.43 m (13 cm above the table), black or shiny things without depth, hidden below or within 5 cm of an arm. Something
that hides a part of a tray from the camera can also hide its pens. After the start nothing is looked for again: see `--watch`.

## Two cameras, one look before every pick (`--look`)

```bash
python3 tools/tune_cam2.py            # once, and again whenever cam2 was moved: fits its pose to both arms and to cam1. Moves nothing
python3 tools/tune_cam2.py --add      # with the arms in another pose: more exact
ros2 run pen_ds_assemble pick_assemble look                                  # what both cameras take for an obstacle now
ros2 run pen_ds_assemble pick_assemble fast --cycles 7 --look --stop-before 4
```

After every drop Franka goes 10 cm back, both arms stand still with empty hands, both cameras look once (`look_NN.png` in the
detection's folder), and the next assembly is planned with what stands there (`obstacles.Scene`, `cam2.py`). `--stop-before N` waits for Enter
before assembly N, to place something. Needs the cuRobo server from the start. **Not seen:** what is placed while the arms move, until the
next look; things lower than 0.43 m; black or shiny things. No picture of either camera: both arms stop. This is not a safety
device. Tested with simulated arms and pictures only (`test/test_look.py`).

## Push records

Every push of a `fast` run is saved in `data/pushes/`:
- one CSV per push: HEAL's planned and measured travel, how far it is behind, and its position;
- one line per push in `pushes.csv`: how it ended, travel reached, **where it met resistance**, and the largest lag.

Resistance = HEAL stays at least 1.5 mm further behind its plan than on the free part. HEAL has no force sensor, so light
contact is not seen. Empty = none found.

## Simulation

```bash
/usr/bin/python3 sim/run_sims.py --batches 10 --modes ds turns events
```

It runs the real cycle code with simulated joints, then checks the distance between the arms and simulates each push in MuJoCo.
Assumptions:
- the sideways offset of nib and cap (2.2 mm scatter per axis) is fitted to ONE inspected real batch (6 of 7 capped);
- HEAL's gripper has no model: boxes of assumed size;
- trays, table and lying parts are not checked for collisions (except for paths changed by cuRobo);
- planning during the push takes no time.

Result of 2026-12-26, 10 batches, 67 assemblies planned (same layouts and offsets for every mode):

| | Sequence B | Events (old) | Take turns |
|---|---|---|---|
| Cycle (s) | 19.9 +- 0.8 | 20.8 +- 0.7 | 31.2 +- 1.3 |
| Capped / tried | 47 / 54 | 47 / 54 | 47 / 54 |
| Missed, not noticed | 1 | 1 | 1 |
| Blocked (ends the batch) | 6 | 6 | 6 |
| Batches with arms colliding | 0 / 10 | 0 / 10 | 0 / 10 |
| Closest, robots with held parts (mm) | 36 | 48 | 41 |

## Tests

```bash
cd src/pen_ds_assemble && python3 -m pytest test/ -q
```

## Obstacles: cuRobo

Every path of a `fast` run is checked against the obstacles in the config. Where one is in the way of a free move, [cuRobo](https://github.com/NVlabs/curobo)
v0.9.0 plans around it (`detour.py`). **With no obstacles configured nothing changes: same paths, same cycle time, no GPU needed.**

| Part of the cycle | Who plans it |
|---|---|
| Fingertips above 0.40 m (`free_tip_z_m`), up to `stage` (Franka) / `approach` (HEAL), drop, home | cuRobo, only if blocked |
| Into and out of the trays, slide in, push | always the straight lines; blocked there = that part is left out |
| Speed, marks, meeting of the arms | as before (`trajectory.py`, DS coupling) |

cuRobo only proposes a way. It is used when the exact shapes keep their distance along all of it: 15 mm to obstacles, 8 mm to
table and trays, 20 mm to everywhere the other arm can be meanwhile, joint limits, the arm to itself. Otherwise it is asked again
with other margins (3 times), then the part is left out. No server: only blocked paths are refused.

### Before the first run with an obstacle

1. Enter the obstacles in `curobo.obstacles` (boxes, world = HEAL base). **The camera does not look for obstacles.**
2. Measure `curobo.fixed` (board, three trays). The values are estimates.
3. After a change of grippers, attachments or the taught hand-over: `python3 curobo_server/make_robots.py`.
4. Get the server running on a GPU:

### The server needs a CUDA GPU

cuRobo does not run on a CPU. The robot PC has a GTX 1650 (4 GB, the minimum cuRobo names). The real-time kernel comes without an
NVIDIA driver, so there is one built here, `tools/nvidia_rt/` (compute part only, NVIDIA's own open source of the installed version).
**NVIDIA does not support this on a real-time kernel.** Nothing is installed: it is loaded by hand and gone after a reboot.

All robot programs off and work saved (a driver crash can freeze the PC), then:

```bash
sudo ./tools/nvidia_rt/nvrt.sh load
```
```bash
./tools/nvidia_rt/latency.sh gpu 60
```

It has to say PASS (no wake-up later than 300 us at priority 90). Before a moving arm, repeat it with 1800 s and with cuRobo planning,
run `./tools/nvidia_rt/nvrt.sh status` (kernel problems?), and watch Franka's `control_command_success_rate` in a slow supervised run:
the test measures timers, not the robot's network packets. After an update of the kernel or the NVIDIA packages: `nvrt.sh build` again.

**Results of 2026-12-26.** First 1800 s with cuRobo planning: FAILED, 723 us. Cause: when the GPU has gone to sleep (a few seconds
without work), waking it stops one CPU core for 0.4 to 1.1 ms (5 of 5 tries). So the server now gives it a tiny job every 0.5 s, and is
started on two CPU threads of one core. The same 5 tries afterwards: longest 190 us. 1800 s with cuRobo planning
and normal desktop use: **PASS**, longest 212 us, none of 28.8 million over 300 us (without the simulations of the first run).
Starting and ending the server, `nvrt.sh load` and any other GPU program can still wake the GPU: **only while the arms stand still
and their controllers are off. The server has to be running before the controllers start.**

If it does not pass: another PC with an NVIDIA GPU on the robot network. Copy `curobo_server/` there, install as below, start with
`--host 0.0.0.0` (no password: only on a network of your own) and put its address in `curobo.host`.

Install (here: `third_party/`, not in git):

```bash
git clone --depth 1 --branch v0.9.0 https://github.com/NVlabs/curobo third_party/curobo
```
```bash
uv venv --python 3.11 third_party/curobo_env && VIRTUAL_ENV=$PWD/third_party/curobo_env uv pip install "./third_party/curobo[cu13-torch]"
```

Test, then start:

```bash
third_party/curobo_env/bin/python -s curobo_server/server.py --test
```
```bash
taskset -c 7,15 third_party/curobo_env/bin/python -s curobo_server/server.py
```

Then, still without robots, real cuRobo in the simulated cycle (ROS sourced):

```bash
/usr/bin/python3 sim/run_sims.py --batches 10 --modes ds --obstacles --server --jobs 3
```

`curobo.use: faster` also asks cuRobo for free moves that are not blocked and keeps the answer when it is quicker. Try it in
the simulation first.

### What is tested

**cuRobo has only driven simulated arms, never the robots.** 2026-12-26, GTX 1650, driver from `tools/nvidia_rt/`: `server.py --test`
all 8 paths found, about 30 ms each, 0.8 GB of GPU memory. The server is ready after about 20 s (the very first start about 2 minutes).

Simulation with it, 10 batches, a bar across Franka's way and one across HEAL's: 25 assemblies planned (67 without obstacles: many
parts lie too close to the bars and are left out), 22 tried, 21 capped, 1 blocked; no batch with the arms colliding, none touching an
obstacle (closest 15.1 mm as driven); cycle 20.0 +- 1.1 s (19.8 without obstacles, 3 batches). Where cuRobo refused, HEAL's start
lay inside the space Franka's pen may be in. The CPU stand-in (`curobo_server/standin.py`, tests only; `pick_assemble` refuses it)
gave the same counts.

Limits: obstacles are fixed boxes; HEAL's gripper is a box of assumed size; if pen and cap both move during a run and an
obstacle forces a detour, both arms stop.
