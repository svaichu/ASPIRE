# Pfand machine disassembly (TOMRA reverse vending machine)

New ASPIRE task family: a UR20 with an OnRobot 2FG7 gripper disassembles a TOMRA
"Pfand" (bottle-deposit) machine.

| Stage | Goal | Physical success predicate | Status |
|---|---|---|---|
| 1. Unlock latch | Turn the pivot latch on the door's right bezel from locked to open | latch rotated ≥ 80° (sim joint `lock_turn`) and the door no longer held by the catch | demos + sim |
| 2. Open door | Swing the front service door outward | door angle ≥ ~30° (sim joint `door_hinge` ≤ −0.5 rad), sensor module still hanging on the door | demos + sim |
| 3. Remove sensor module | Release bottom latch, lift ~3 cm off the hanger rail, pull out | module clear of the door frame (sim: module x < −0.08 m in door frame) | **future**: sim only, no demos |

## Inputs

### Demonstrations: `robotics-action-group/disassembly` (Hugging Face)

Not one LeRobot dataset but six recording sessions, each a self-contained LeRobot v3
folder (`meta/info.json`, `data/chunk-*/file-*.parquet` with PNG RGB and float32 TIFF
depth embedded, `session.json`, `capture_metadata.jsonl`).

| Session | Task string | Episodes | Frames (1 fps) | Gripper width |
|---|---|---|---|---|
| `gripper_opening_…0606` | Gripper | 1 | 19 | n/a (gripper test, arm at home) |
| `latch_opening_…3015` | Latch opening | 1 | 26 | 71 mm (mostly return to home) |
| `latch_opening_…9559` | Latch opening | 1 | 116 | 33 mm (closed) |
| `latch_door_opening_…2449` | Latch and Door opening | 1 | 125 | 33 mm (closed) |
| `latch_door_opening_…4137` | Latch and Door opening | 1 | 178 | 36 mm (closed) |
| `latch_door_opening_…4360` | Latch and Door opening | 2 | 293 + 372 | 71 mm (open) |

What the data is, and what it is not:

- **Robot:** UR20, controller `192.168.56.101`, `tcp_offset` all zero, so
  `observation.tcp_pose` is the **tool flange** in the **robot base frame**, not the
  finger tip (the gripper label gives 16+99+45 = 160 mm from flange to tool tip).
  Pose is `[x, y, z, rx, ry, rz]` with a UR rotation vector.
- **Camera:** one wrist-mounted RGB-D camera, 1280×720, depth in metres (scale 0.001).
  Images are rotated 90° relative to upright. No fixed scene camera.
- **Control:** manual, waypoint-scripted (`movej` / `movel` URScript recorded in
  `observation.telemetry_json → motion.urscript`). There is **no `action` column**.
  `scripts/convert_to_lerobot.py` in `disassembly-env` derives one as the next state.
- **Gripper:** `grip_detected` is never true and the width is constant within a
  session. The demonstrations **push** the latch and the door with the fingers held at
  a fixed width. They do not grasp. The 4360 session uses open fingers (71 mm), probably
  as a fork or hook around the handle.
- **Force:** `state.tcp_force` is recorded. Contact peaks are about 30–60 N at the latch
  and 100–130 N while moving the door (raw magnitudes, including a sensor bias of roughly
  10 N), a useful bound for the sim's contact model and
  the agent's force-guard.
- **Home:** every episode starts (or ends) at joints `[90, −120, 150, 0, 90, 0]°`, flange
  at `(0.199, −0.254, 0.404)` m. This equals `HOME_QPOS` in the sim task.
- **Latch contact:** the flange is near `(−0.49, −1.12, 0.63)` m in the base frame at the
  latch push, and the door work ends near `(−0.07, −0.87, 0.67)` (closed-finger runs) or
  `(0.14, −0.62, 0.73)` (open-finger runs).

### Simulation: `~/disassembly-env` (MuJoCo + mjlab)

- `scenes/generate_tomra.py` → `scenes/tomra_pfand_machine.xml`: cabinet, door
  (`door_hinge`), side pivot latch (`lock_turn`), printer and bin pull-outs, free
  `sensor_module` hanging on the door with a bottom latch (`latch_slide`). Machine
  height, latch height (1.24 m), handle length (9 cm) and foot height are measured.
  Cabinet width and depth, door size and module mass are placeholders.
- `robots/`: UR20 built from UR's ROS 2 description, OnRobot 2FG7 from vendor STEP.
- `tasks/latch_door/`: mjlab RL envs `Tomra-Latch-Push` and `Tomra-Latch-Door-Open`
  (PPO), a scripted IK check, and a smoke test. `scenes/test_tomra.py` passes: locked
  door holds, unlocked door opens to ~91° under a 60 N handle pull, and the module only
  comes out with its latch released.

## Calibrated copy of the sim: [`disassembly-env/`](../disassembly-env/)

A copy of `~/disassembly-env` (commit `4e3edbf`) with these changes. The original is untouched.

| Item | Was | Now | How it was obtained |
|---|---|---|---|
| Wrist camera `arm_wrist` | none | 7.0 cm off the flange axis, rolled 90°, intrinsics from the capture log (offset uncertain, see below) | `calibration/handeye.py`: SIFT + depth between arm poses |
| Tool length | 156 mm | 160 mm | gripper label |
| Robot distance to door face | 1.25 m | 1.24 m | photo of the lab at home pose, camera fitted to the arm |
| Base height above floor | 0.68 m | 0.68 m (photo: 0.67 m) | same |
| Base lateral offset / yaw | 0 m / not turned | −0.104 m / −91.1° | latch position; yaw from the demos' depth, confirmed by the axis marker on the table |

The same photo gives a lever of 9.2 cm (measured: 9 cm), set 9 cm behind the door face
(sim: 10 cm), with the pivot measured at 124.5 cm (sim: 124 cm). The latch geometry in the
sim is therefore about right. The wrist depth reads too far and was not used for distances.

Checks:

- Sim UR20 forward kinematics reproduce the recorded flange poses: 3.7 mm median, 0.2°.
- `calibration/compare_views.py` renders the sim next to the real images.
- `scenes/test_tomra.py` passes.
- **`tasks.latch_door.scripted_check` fails (0/4 unlocked).** Its side approach was
  designed for the old robot position. It has not been fixed.

## Still wrong in the model

1. **Latch contact.** Replaying the demos, the sim fingertip comes within 8 cm of the latch
   pivot (it was 16 cm) but does not touch the latch. The real fingertip pushes its upper end.
2. **Interaction mode.** The demos come at the machine from the front and never grasp.
   The sim tasks push from the side and reward grasping the T-grip.
3. **Camera.** Depth consistency prefers a depth scale of 0.87 and an 11.5 cm offset,
   against 7 cm with the depth taken as is. Treat the pose as good to a few cm.
4. **Door front.** Screen, posters and openings do not match the real door.
5. **Contact forces** are untuned. Zero `tcp_force` against a free-space frame first.
6. **Placeholders.** Cabinet width and depth, module mass.

## How it maps onto ASPIRE

ASPIRE has three relevant pieces; none of them knows this robot yet.

| ASPIRE piece | Existing example | What disassembly needs |
|---|---|---|
| Simulator adapter (`src/cap_harness/<sim>/`: adapter, codec, registry) exposing observations and CaP primitives over the harness API | `robosuite/` (MuJoCo-based) | a `disassembly` adapter wrapping the TOMRA MuJoCo scene with UR20 + 2FG7, wrist camera, task registry for `latch_unlock`, `door_open`, `module_remove` with seeded resets |
| Motion / perception providers | `pyroki`, `curobo` (kinematics, planning), `sam3` (segmentation) | a UR20 robot model for pyroki/cuRobo (URDF exists upstream), and SAM3 prompts for "latch handle", "door edge", "sensor module" |
| Skill-discovery loop | `.claude/skills/iterative-debugging`, `evosearch` | task contexts and success evaluators for the three stages. Dev and validation seeds vary the base pose, latch friction and door damping (the mjlab DR ranges already exist). |
| Real-robot System 2 (optional, later) | `yam_real/` + `AGENTS.md` | a UR20 real adapter over RTDE/URScript plus the 2FG7 Modbus driver, following the same contract as the recorder in the demos |

The demos are mostly useful as **ground truth for calibration** and as **reference
strategies** for the task context (approach from the side, push the latch with the
closed fingers, push or pull the door edge with a fixed-width gripper). At 1 fps and
5–6 episodes they are too sparse for imitation learning on their own.

## Next steps

1. **Close the last gap to the latch**, then replay the demos until the sim
   latch unlocks and the door opens as on the real machine.
2. **Rework the latch and door tasks** to the demonstrated straight-on push, and verify
   with a scripted policy before any RL or agent run.
3. **Tune contact** against the recorded forces and fix placeholder dimensions from depth.
4. **ASPIRE adapter.** Add `src/cap_harness/disassembly/` modelled on `robosuite/`,
   register it in `configs/environments.json`, add a UR20 to the pyroki/cuRobo
   providers, and write `TASK_CONTEXT.md` per stage from the demo strategy.
5. **Run iterative-debugging** on `latch_unlock`, then `latch_unlock → door_open`, with
   development and held-out seed partitions over the domain-randomisation ranges.
6. **Stage 3 (sensor module).** Needs new demonstrations and modelling of the connector cables.
7. **Real robot (optional).** A UR20 System 2 adapter with a force guard.

## Other work in the original environment

`~/disassembly-env/training_journal/` records PPO latch-push runs from 2026-12-11, and a
training run was still active in that directory. Those runs use the old robot placement
and latch geometry, so their policies should not be expected to work on the real machine.

## Open questions

- Camera: model number, and is its depth aligned to the colour image?
- Which gripper width is the preferred door strategy: closed (33 mm) or open (71 mm)?
- Is the target simulation only, or also System 2 on the real UR20?
