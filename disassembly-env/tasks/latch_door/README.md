# Task: push the door latch (TOMRA machine, UR20 + OnRobot 2FG7) — mjlab

The UR20, with an OnRobot 2FG7 gripper, pushes the pivot latch (`lock_turn`, on the door's right bezel) from 0°
(locked) to ≥ 80° (unlocked). `Tomra-Latch-Door-Open` then grasps the handle and swings the door open.
Everything is an [mjlab](https://github.com/mujocolab/mjlab) manager-based env (GPU-parallel worlds, RSL-RL PPO).

```bash
uv sync
uv run python -m tasks.latch_door.scripted_check                 # scripted IK policy (mjlab DifferentialIKActionCfg) vs random
uv run python -m tasks.latch_door.smoke_test --task Tomra-Latch-Door-Open
uv run python train.py Tomra-Latch-Push --env.scene.num-envs 4096
uv run python play.py  Tomra-Latch-Push --checkpoint-file logs/rsl_rl/tomra_latch_push/<run>/model_X.pt
```
`train.py` / `play.py` are mjlab's own CLIs with these tasks registered first. Runs log to
wandb only (project `disassembly`, set in `rl_cfg.py`); run `wandb login` or set `WANDB_API_KEY` first.

## Layout

| File | What |
|---|---|
| `scene.py` | Cuts `scenes/tomra_pfand_machine.xml` (never modified) into 3 entities: `machine` (fixed), `module` (free), `robot` (pedestal + UR20 + 2FG7, fixed). Also the IK `ready_qpos` helper (not used by the env). |
| `env_cfg.py` | `make_latch_push_env_cfg()` / `make_latch_door_env_cfg()`: scene, sensors, actions, observations, events, rewards, terminations. |
| `mdp/` | Task-specific terms (observations on sites, staged rewards, `sim_unstable`); the rest comes from `mjlab.envs.mdp`. |
| `rl_cfg.py` | RSL-RL PPO config. |
| `scripted_check.py` | Scripted policy: approach the push point, then push along the latch's arc. |
| `smoke_test.py` | Builds the task and steps it with zero / random actions. |

## What comes from mjlab

Entities/actuators (`EntityCfg`, `BuiltinPositionActuatorCfg`), `JointPositionActionCfg`, `DifferentialIKActionCfg`
(scripted check), `ContactSensorCfg`, domain randomisation (`dr.joint_friction/damping`), reset events,
`illegal_contact` termination, `action_rate_l2` / `joint_vel_l2`, task registry, RSL-RL runner.

## Design notes

* Reward shape follows robosuite `Door` and Isaac Lab's cabinet task: coarse + fine reach (`1-tanh(d/std)`), align
  (scaled by proximity) + contact, latch progress + persistent unlock bonus, action-rate/velocity/contact penalties,
  and impact penalties (peak finger force over substeps, latch speed). No success termination.
* Door-open variant adds the gripper as a second action term and the grasp / door-progress rewards (counted only once
  the latch is unlocked).
* The robot pedestal is at `SceneParams.robot_base_pos` (front-right of the machine, clear of the door swing): from the
  XML placement the UR20 reaches the latch only fully stretched. Base pose noise is a reset event.
* Door/lock actuators are removed from the `machine` entity; the robot has to do the work.
* The arm resets to `HOME_QPOS` (about 1.3 m from the latch). Actions are relative joint targets (`q + 0.1 * a` rad).

## Status

Verified on CPU (no GPU here): both tasks build and step, scripted push unlocks the latch in ~0.55 s, PPO runs end to end.
Not yet verified: a real GPU training run, learning curves, the door-open task with a scripted/learned policy.
