# pen_ds_assemble (ROS 2 package)

See the [workspace README](../../README.md) for setup, running and configuration.

- `pen_ds_assemble/pick_assemble.py` — step runner (`detect`, picks, hand-over, capping, release, `both`, `--cycles`, jogs)
- `pen_ds_assemble/plan.py` — pure-numpy goal planning (unit-tested in `test/test_plan.py`)
- `pen_ds_assemble/vision_io.py`, `end_cue.py` — overhead detection and the cap flat/dome end cue
- `pen_ds_assemble/robots.py` — arm motion (DLS velocity control, stall stop, IK joint-limit check) and grippers
- `config/pick_assemble.yaml` — calibration, sheet plane, grasp heights, taught hand-over, push, speeds
