# Calibration against `robotics-action-group/disassembly`

Run from the repo root, in this order:

| Command | Does | Output |
|---|---|---|
| `uv run python -m calibration.handeye` | wrist camera pose on the flange | `handeye.json` (read by `scenes/generate_tomra.py`) |
| `uv run python -m calibration.check_fk` | sim kinematics vs recorded flange poses | stdout |
| `uv run python -m calibration.fit_base` | robot base relative to floor and machine front | `base_fit.json`, `base_fit.jpg` |
| `uv run python -m calibration.check_placement` | replays demos, fingertip-to-latch distance | stdout |
| `MUJOCO_GL=egl uv run python -m calibration.compare_views` | real image next to sim render | `compare_views.jpg` |

**Do not use `base_fit.json` for distances or heights.** The wrist depth reads too far: it put the base
75 cm above the floor, while a photo fitted to the arm gives 67 cm (the sim uses 68 cm), 1.24 m from the
door face. Only the yaw (-91 deg) from it is used. The same caveat applies to the 7 cm camera offset.
