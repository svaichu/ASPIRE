# disassembly-env

MuJoCo scenes for robotic disassembly.

## TOMRA Pfand (reverse vending) machine — `scenes/`

Simplified model of a TOMRA machine: cabinet, front service door, side-mounted pivot latch, pull-out printer module and collection bin.
**All dimensions are placeholders** — edit the block at the top of `scenes/generate_tomra.py` and re-run it.

```
pip install mujoco
python scenes/generate_tomra.py        # regenerates scenes/tomra_pfand_machine.xml
python scenes/test_tomra.py            # headless check: lock, door, handle pull, module removal
python -m mujoco.viewer --mjcf scenes/tomra_pfand_machine.xml
```

Frame: +x = machine front, +y = user's right, +z = up.

| Joint | Type | Range | Actuator ctrl |
|---|---|---|---|
| `lock_turn` | hinge (y, side-mounted) | 0–90° (0 = locked) | rad |
| `door_hinge` | hinge (z), hinged on left | −115–0° (outward) | rad |
| `printer_slide` | slide (x) | 0–0.28 m | m |
| `bin_slide` | slide (x) | 0–0.30 m | m |
| `latch_slide` | slide (z), sensor-module latch | 0–0.06 m (pull down to release) | m |

The pivot latch sits on the door's right side bezel (as on the real machine). Its hook butts against a catch on the cabinet,
so the door cannot open while the handle is at 0°. Rotate the handle to ~90° (`lock_turn`), then pull the handle itself
to swing the door open — `scripts` in `scenes/test_tomra.py` demonstrate this by applying a force to the handle body.

### Measured vs. placeholder dimensions

| Item | Value | Status |
|---|---|---|
| Machine height | 1.91 m | measured |
| Latch pivot height | 1.24 m | measured |
| Latch handle length | 0.09 m | measured |
| Levelling screws | 0.18 m long (cabinet bottom 0.18 m above floor) | measured |
| Sensor module board | ~0.42 x 0.55 m, hex opening ~0.23 x 0.24 m (outer), hole 0.29 m below board top | measured from ruler photos (approx.) |
| Cabinet depth/width, door size, inlet height (1.47 m), module depth/mass | see `generate_tomra.py` | placeholder |

### Sensor module (removable block)

`sensor_module` is a free body (6-DoF) that hangs on the inside of the door, its hexagonal opening aligned with the door's
bottle inlet. It is held **mechanically** (no weld), as in the video:

| Feature | Where | Effect |
|---|---|---|
| Two L-shaped top hooks | module top edge | module hangs on the door's hanger rail (`module_rail`) |
| Retaining lips (`module_lip_*`) | door, behind the hook tabs | stop the top from moving into the machine until the module is lifted ~3 cm |
| End stops (`module_rail_stop_*`) | rail ends | stop it sliding sideways |
| Bottom latch (`module_latch`, joint `latch_slide`, actuator `latch_act`) | under the module's bottom edge | blocks it from being pulled out; **ctrl 0.06 m pulls it down to release** |

Removal sequence (see `tomra_sim.remove_module`): open the door -> release the latch -> lift the module ~3 cm -> pull it straight
out (-x of the door frame). Without releasing the latch the module stays put. Not modelled yet: the connector cables at the
top of the board, and whatever tool/screw is used to actuate the latch in the video.

```python
import tomra_sim as T
m, d = T.load(); T.open_door(m, d)
T.remove_module(m, d)            # or release=False to see the latch hold
```

`python scenes/test_tomra.py` checks lock, door, handle pull, module removal (with and without the latch) and the pull-outs.
`view_scene.ipynb` shows the sequence and has sliders for all five actuators (`door, lock, printer, bin, latch`).

## UR20 robot + OnRobot 2FG7 gripper
The arm is a **Universal Robots UR20** (`robots/universal_robots_ur20/`). MuJoCo Menagerie has no UR20, so it is built
from UR's official ROS 2 description (kinematics, inertias, limits, meshes) and follows the Menagerie UR layout.
An **OnRobot 2FG7** parallel gripper (`robots/onrobot_2fg7/`, built from the vendor STEP in `CAD Files/`) is mounted on
the tool flange; all tasks use it.

- **Mounting:** the arm stands on a 68 cm pedestal, 1.25 m in front of the machine's closed door face (`ROBOT_DIST` and `PED_H` in `scenes/generate_tomra.py`).
- **Scene file:** the scene attaches `robots/universal_robots_ur20/ur20_2fg7.xml` with prefix `arm_`. `generate_tomra.py` writes that file: the UR20 with the gripper attached.
- **Switching arms:** `ROBOT = "ur10e"` in `generate_tomra.py` switches back to the vendored Menagerie UR10e. Task code only uses the `arm_` prefix.
- **Actuators:**
  - ctrl[5:11]: arm joints (position servos, with gravity compensation)
  - ctrl[11]: gripper (`arm_2fg7_fingers`), finger opening in m, 0.035–0.073
- **Keyframes** start in the UR `home` pose with the gripper closed.
- **Gripper sites:** `arm_2fg7_tcp`, `arm_2fg7_fingertip`.

## RL task: push the door latch — `tasks/latch_door/`
Gymnasium envs where the UR20 + 2FG7 pushes the door latch to unlocked (`TomraLatchPush-v0`), and also grasps the handle and swings the door open (`TomraLatchDoorOpen-v0`). Both use an
Isaac Lab-style MDP config (observations / events / rewards / terminations in `tasks/latch_door/env_cfg.py`).
See [`tasks/latch_door/README.md`](tasks/latch_door/README.md); quick check: `uv run python -m tasks.latch_door.scripted_check [--task door]`.
