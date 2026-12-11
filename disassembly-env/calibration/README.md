# Calibration against `robotics-action-group/disassembly`

Run from the repo root, in this order:

| Command | Does | Output |
|---|---|---|
| `uv run python -m calibration.handeye` | wrist camera pose on the flange | `handeye.json` (read by `scenes/generate_tomra.py`) |
| `uv run python -m calibration.check_fk` | sim kinematics vs recorded flange poses | stdout |
| `uv run python -m calibration.fit_base` | robot base relative to floor and machine front | `base_fit.json`, `base_fit.jpg` |
| `uv run python -m calibration.check_placement` | replays demos, fingertip-to-latch distance | stdout |
| `MUJOCO_GL=egl uv run python -m calibration.compare_views` | real image next to sim render | `compare_views.jpg` |

`base_fit.json` is not read automatically: its values are entered by hand in
`scenes/generate_tomra.py` and `tasks/latch_door/scene.py`.
