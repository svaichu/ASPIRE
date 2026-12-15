# TOMRA disassembly with ASPIRE (v3)

## Run through ASPIRE

The `disassembly` benchmark runs an agent program in the standard Code-as-Policy
executor. Use the external v3 simulator (tested at `02c4f69`) and an EGL-capable
Linux host. From the ASPIRE root, run

```bash
scripts/bootstrap_disassembly.sh
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1
export CAP_HARNESS_DISASSEMBLY_ROOT="$HOME/disassembly-env"
.venv-disassembly/bin/cap-harness run --benchmark disassembly \
  --suite wrench_pick --task-id 0 --seed 1 \
  --program examples/disassembly/program.py \
  --camera-width 320 --camera-height 192 --output-root outputs
```

The bootstrap installs the extra in isolation because the shared uv configuration
forces MuJoCo 3.3.0 for other benchmarks. Use the installed entry point directly.
If `CAP_HARNESS_VENV_ROOT` is set, use the environment under that directory.
The only task ID is 0. Select `latch_unlock` or `door_open` to stop earlier.
Each suite starts closed and locked, with a 3,000-tick default budget.

Check both `program_ok` and `task_success` in the printed run directory's
`outcome.json`. The exit status reports program execution. A program that
only observes the scene can exit successfully without completing the task.
The recorder writes `episode/steps.jsonl`, provider and tool traces, and
`media/videos/{front,arm_wrist}.mp4`. Use `--no-videos` to skip encoding.
The separate protocol field is unused. The adapter's host evaluator checks
the ordered physical conditions every 50 ms, including withdrawal, release,
holder clearance and retained support.

The [public example](../examples/disassembly/program.py) uses fixed nominal
world waypoints and public joint feedback. It computes TCP poses from the
22.5 mm fingertip offset. It has no access to native scene state. The saved scene uses fixed pickup coordinates. The local `ur20` provider solves framed
TCP poses in `ur20_base` or `world` with bounded least squares on the compiled
model. It checks discrete joint samples against the current simulator
geometry for the free-space approach. Contact strokes use guarded `step`
calls. For seeded latch strokes, the simulation-only extension
`disassembly.plan_contact_step(target, opening=.25)` tests a 50 ms command
on a copy of the current MuJoCo state. It tries smaller increments, a hold
and bounded reversals if needed. During contact or after adjusting the
target it also tests holding that target for another tick. A candidate
must pass the ordinary guards and stay at or below 75 N per finger contact.
If no candidate passes, the policy abandons the stroke and previews a
withdrawal to clear the latch camera. It tests up to five nearby directions
if a withdrawal waypoint is blocked. If all are blocked it stops immediately.
Otherwise it obtains a fresh depth measurement and applies the same angle
and progress checks as after a completed stroke. Each live step still enforces the
80 N and 3 mm limits and forbidden-body checks at every physics substep.
Successful steps report the largest individual finger contact force in
`diagnostics["peak_finger_force_n"]`. This preview depends on simulator
state and does not establish equivalent performance on hardware.
The program requires no external model servers. PyRoki and cuRobo do not
have a registered UR20 model here.

The recorded nominal seed 1 run with the local planner completed in 1,434
control ticks (71.7 simulated seconds). Both `program_ok` and `task_success`
were true. Each camera recorded 1,435 frames including reset. The fixed
cameras can be occluded, so use the host verdict to check completion.

### Seeded cabinet and wrench placement with depth guidance

Append `--init-mode seeded --seed 3` to the run command above, replacing
`--seed 1`. The default `saved` mode retains the original scene. In seeded
mode the holder and seated wrench move together by independent, uniform
offsets of up to 20 mm along each pedestal axis. The cabinet assembly
moves independently by up to 10 mm along each horizontal axis and rotates
uniformly within ±15° around its vertical axis. Use `--yaw-limit-deg 7.5`
to sample from −7.5° to +7.5° instead. The accepted half-range is 0–15°.
Zero keeps translation randomization while fixing yaw. Saved mode is
unchanged. The hinge, catch, door stop and attached module move with the cabinet. The arm and camera
calibration remain fixed. The adapter accepts the same mode through
`DisassemblyAdapter(init_mode="seeded", yaw_limit_deg=15)`.

Seeded scenes use single-sample rendering so silhouette pixels in the
depth buffer do not blend the gripper and latch. The front camera sits
inside the enclosure to avoid a wall blocking the view. These settings
apply to the seeded benchmark only. The five recorded views are
`front`, `arm_wrist`, `fixture`, `latch` and `sweep`.

Before approaching, the policy locates the latch pivot in the fixed side
camera (`latch`). It estimates the initial yaw from the overhead door edge,
then isolates the knob in cabinet coordinates. It fits the knob face in metric depth to estimate cabinet
yaw and uses the principal axis of the rectangular face to estimate lever
rotation. It transforms both the fingertip targets and tool orientation.
After the first push it withdraws for another side view. For positive
yaw it starts the first stroke 4 mm farther inward and uses a longer arc.
The observed rotation selects the lower contact point, 31, 34 or 38 mm
from the pivot. The program rejects angles outside the calibrated lift
range of 25° to less than 80°. It also stops on an unexpected shift of the
pivot or face orientation.

For −0.085 < yaw ≤ −0.02 rad the first lift uses a 34 mm offset and
a 417 mm cabinet-frame Y target to avoid pulling the door early.
Near zero yaw (−0.02 < yaw ≤ 0 rad) the first lift uses a 38 mm offset
and a 408 mm cabinet-frame Y target. After the lift and withdrawal, the
overhead edge measurement updates the latch frame by rotating the pivot
around the hinge. Changes smaller than 0.008 rad are ignored. A swing
outside [−0.065, 0.008] rad stops the program. The side camera must still
confirm the predicted pivot and orientation.

Below 80°, one adjusted lift is available after at least 3° of progress.
If a preview blocked the previous stroke, the policy also permits one
reposition when the observed angle remains in [38°, 50°) and changes by
less than 1°. A failed action or
contact guard stops execution immediately. This is intermittent visual
feedback. The policy does not regulate force within a stroke.
The host independently checks joint
rotation and withdrawal. Cabinet height and latch-to-hinge distance are fixed.

For yaw above 0.085 rad the policy hooks the bezel 280 mm below the
pivot and delays the wrist turn until insertion. This avoids an unreachable
approach observed near +15°. During the pull the policy requests four depth frames from the fixed
overhead `sweep` camera at 46-tick intervals. It fits a line to the top edge
of the panel, subtracts cabinet yaw and adjusts the next pull angle by up
to 0.005 rad. Missing or ambiguous edges and tracking errors over 0.055 rad
stop the program. After release and a one-second hold it requires another
measurement of at most −0.50 rad before proceeding. This feedback is
intermittent. Contact guards still monitor every physics substep.

After releasing the door the policy requests a fresh `fixture` RGB-D
observation. This additional downward camera is fixed 502 mm above the
nominal drive collar. The policy selects the collar by depth, checks its
apparent size and span, and converts the pixel centroid to a world XY
offset with the camera intrinsics and known mounting orientation. It shifts
the approach, grasp, lift and retreat together. It rejects missing or
ambiguous detections instead of defaulting to a blind grasp. Use the
320 × 192 resolution above. The policy requires a collar diameter of at
least six pixels. It does not estimate orientation or track the tool during
the lift.

### Evaluation

#### Frozen policy validation at ±15° (commit `8dbff89`)

The [100 trial records](../examples/disassembly/validation-100.jsonl)
cover previously unseen seeds 6001–6100 in order. All used the same policy
SHA-256, MuJoCo 3.11, NVIDIA L4 EGL and on-demand rendering. Development
batches starting at 4001 and 5001 were stopped during camera and lift
tuning and excluded before starting this batch. Every final seed counts.
The 98% observed completion rate exceeds the 95% simulation demo target.
It does not establish a lower bound on future success or validate hardware.

| Yaw | Trials | Unlock | Open | Pickup |
|---|---:|---:|---:|---:|
| −15° to <−10° | 19 | 19 | 19 | 18 |
| −10° to <−5° | 14 | 14 | 14 | 14 |
| −5° to <0° | 18 | 18 | 18 | 18 |
| 0° to <5° | 17 | 17 | 17 | 17 |
| 5° to <10° | 15 | 15 | 15 | 15 |
| 10° to 15° | 17 | 17 | 16 | 16 |
| **Total** | **100** | **100** | **99** | **98** |

All eight trials with a blocked stroke and withdrawal completed the task.
At −14.41° seed 6013 hit a contact guard during pickup. At +14.66°
seed 6023 lost contact or stalled while opening the door. Neither was
retried. Pickup requires both program completion and host success.

Run from the repository root in Bash. The evaluator returns a nonzero
exit status if any trial fails and writes all results to the file.

```bash
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 .venv-disassembly/bin/python \
  examples/disassembly/evaluate.py --on-demand {6001..6100} > validation-100.jsonl
```

#### Full-camera verification

The [full-render replays](../examples/disassembly/full-render-replays.jsonl)
use the same policy as the 100-scene evaluation. Seed 3040 is a development
case at −2.03° yaw and seed 6011 replays a validation case at +1.12°.
Both completed the task. All five streams decoded at 320 × 192 and 20 fps
with one frame for reset plus one per control tick. Seed 3040 produced
1,749 frames per camera and seed 6011 produced 1,738. The step counts
and printed visual measurements matched their on-demand counterparts
exactly. The replays are excluded from the validation denominator.

To record either run, use the command at the top of this page with
`--init-mode seeded` and replace `--seed 1` with `--seed 3040` or
`--seed 6011`.

#### Historical vision-guided withdrawal at ±15° (commit `37839ef`)

The [50 fresh trials](../examples/disassembly/recovery-50.jsonl) recorded
45 sustained unlocks, 43 open doors and 43 completed wrench pickups (86%).
Five runs rejected the observed latch pose, one detected insufficient
lift progress and one failed inverse kinematics. No live contact guard
tripped. Withdrawal triggered on seeds 3035 and 3046. Neither completed.
Different seeds prevent attributing the change from 33/50 to recovery.

In [separate replays](../examples/disassembly/recovery-replays.jsonl),
seed 2003 recovered from a blocked lift at 74°, reached 88° on retry,
then stalled opening the door. Seed 1004 stopped after unchanged readings.
Reproduce the fresh batch with on-demand rendering using Bash.

```bash
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 .venv-disassembly/bin/python \
  examples/disassembly/evaluate.py --on-demand {3001..3050} > recovery-50.jsonl
```

#### Historical contact preview checks at ±15° (commit `c3ce7f6`)

The [eight on-demand runs](../examples/disassembly/contact-8.jsonl) include
five previous guard failures (1003, 1004, 1006, 1008, 1016) and three
new seeds (2001–2003). Seed 1006 completed the full task. Two runs stopped
before a predicted contact, two failed the latch pose check, one failed
to unlock, one stalled during door opening and one hit a later contact
guard. No live contact guard tripped during latch manipulation. This
targeted sample cannot estimate the overall success rate.

#### Historical adaptive latch evaluation at ±15° (commit `54ff3fe`)

The [50 trial records](../examples/disassembly/adaptive-50.jsonl) cover
previously unused seeds 1001–1050, with one frozen policy and on-demand
rendering. Each row includes the policy SHA-256 and the first control ticks
at which the host witnessed sustained unlock and open-door release.
The final result requires both program completion and host success.

| Cabinet yaw | Trials | Unlocked | Door open | Wrench retained |
|---|---:|---:|---:|---:|
| −15° to <−10° | 6 | 6 | 6 | 6 |
| −10° to <−5° | 9 | 9 | 9 | 9 |
| −5° to <0° | 5 | 2 | 2 | 2 |
| 0° to <5° | 13 | 6 | 6 | 6 |
| 5° to <10° | 10 | 6 | 6 | 6 |
| 10° to 15° | 7 | 4 | 4 | 4 |
| **Total** | **50** | **33** | **33** | **33** |

All 17 failures were contact guard stops during latch manipulation.
None of these trials reached the optional retry. Guard stops are terminal.
The yaw groups are small and uneven. Earlier evaluations used different
scenes and cannot establish the effect of this change by comparison.

Reproduce the run from the repository root using Bash. The evaluator
returns a nonzero exit code if any trial fails.

```bash
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 .venv-disassembly/bin/python \
  examples/disassembly/evaluate.py --on-demand {1001..1050} > adaptive-50.jsonl
```

#### Historical ±15° fixed-stroke trials (commit `3c521dd`)

The wider range changes scene generation and perception. In five
on-demand development trials at the ±15° setting, seeds 115 and 5
completed the chain at −14.98° and −13.38°. Seeds 517 and 6 reached the
latch but did not unlock it at +14.99° and +14.62°. Seed 2 stopped on a
contact guard at +3.00°. These are selected checks of the expanded range.

#### Historical ±1° baseline

The following results used commit `fe65abc` with its original cameras
and controller. Use that revision to reproduce them. The current
`--yaw-limit-deg 1` restores the placement range only.

Seeds 1–5 were used for tuning. All five passed the full chain after
shortening the first stroke and extending the second lift. The side camera
measured 82.35°–84.64° after withdrawal. Contact limits were unchanged.

Run the frozen policy on seeds 101–110 with

```bash
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 .venv-disassembly/bin/python \
  examples/disassembly/evaluate.py --on-demand {101..110} > held-out.jsonl
```

The evaluator reports a JSON record per seed with the program digest,
host verdict, measurements and any program error. It exits nonzero if
any trial fails. With `--on-demand`, explicit perception requests receive
fresh frames while step results reuse the latest camera images with their
original timestamps. Physics, robot state and success checks always update.
Omit the flag for fresh frames at every tick. The evaluator runs the public
example without video recording. Use the standard CLI for a recorded trial.

The [frozen evaluation](../examples/disassembly/held-out.jsonl) passed 6 of
10 scenes using on-demand rendering. Seeds 101, 104, 105 and 108–110
passed. Seed 102 stopped on unexpected door motion with the latch near
60°. Seeds 106 and 107 hit contact guards during unlocking. On seed 103
the latch reached 80.47° but the door stalled near −0.044 rad. The
tracking check stopped the program before pickup. These failure cases
suggest that reaching 80° alone does not guarantee catch clearance.
Reserve new seeds for evaluating any changes tuned against these cases.

## Reference controller history, 2026-12-14

**The nominal reference chain now reaches wrench pickup.** See the [continuous run](#continuous-wrench-pickup) below. The default
[`two_push` controller](../examples/disassembly/latch_reference.py) passed the
nominal latch check twice. The external simulator was at `28070bf`.

### Reproduce the result

From the ASPIRE root, this session used the external simulator's existing
Python environment with ASPIRE source on the import path. For a clean install,
see [adapter setup](#using-the-initial-adapter-directly) below.

```bash
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 PYTHONPATH=src ~/disassembly-env/.venv/bin/python -u examples/disassembly/latch_reference.py --strategy two_push --video latch.mp4
```

Omit `--video latch.mp4` to skip encoding. The previous recording was at
`/mnt/data/latch.mp4`, outside the repository. Regenerate it if unavailable.
Rendering can take several minutes. Wait for the final `latch_contact` JSON.
The first report's position and orientation errors describe the IK solution.
An `approach_reached` report alone says nothing about latch rotation.

Both completed runs used the same deterministic reset. Each passed with
`stop=null`, `unlocked_verified_after_withdrawal=true`, and 81.38° minimum
and final angles. The margin above 80° is only 1.38°. Different seed numbers
currently produce the same nominal scene. The check measures rotation and
withdrawal. Actual catch clearance still needs confirmation during door motion.

### What made the latch turn

The lever is recessed behind the door face. With horizontal finger separation,
the inner finger struck the panel and bezel. Rolling the tool to separate the
fingers vertically and moving the fingertip farther outside the door cleared
the edge. A continuous arc still crowded the housing against the lever.
The fixed arc reached 55° before one contact exceeded 80 N. Wrist rotation
reached about 64° in a sweep. Changing which end of the lever receives the
push solved the clearance problem without changing the guards.

All offsets below are **world-frame millimetres relative to the initial
`lock_handle` origin**, applied to `arm_2fg7_fingertip`. The public robot state
reports the TCP in the UR20 base frame. Transform both the frame and tool
offset before reusing these waypoints through the public API.

1. Hold the gripper at 0.25. Point tool +Z along world −X and tool +X upward.
   Approach (+100, +50, +40), then advance to (+15, +50, +40).
2. Use only the first 18 of 65 arc samples after the 45 approach samples.
   The switch occurred near 39° in the sweep. The code switches by waypoint
   count, so changing sampling also changes the physical switch point.
3. Retract to (+100, +50, +35), descend to (+100, +43, −80), then move
   under the opposite end at (+39, +43, −80). Lift toward (+39, +43, +40).
   Use 70 samples per segment and stop pushing at 80°.
4. Command 120 mm of withdrawal along world +X. Require at least 80 mm
   measured displacement and 20 consecutive 50 ms hold ticks at or above 80°.

### Door experiment, 2026-12-15

Run the continuous diagnostic against disassembly-env `02c4f69` with a
separate environment. ASPIRE's uv override selects 3.3.0, which lacks
`MjSpec.delete`. Install outside the project to match the simulator lock.

```bash
uv venv /tmp/door
(cd /tmp && uv pip install --python /tmp/door/bin/python mujoco==3.11.0 scipy numpy pyyaml pillow)
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 PYTHONPATH=src /tmp/door/bin/python examples/disassembly/latch_reference.py --door
```

The diagnostic resets once under `door_open` and continues after the latch
hold. Append `--video door.mp4` for a tracking view. The first side approach
was unreachable. At 45° the gripper housing hit the lever during insertion.
The revised path hooks the rear of the door bezel 170 mm below the handle
with 1.05 rad tool yaw and 12 mm of nominal overlap at the edge. It sweeps
the tip and tool orientation around the hinge through −0.6 rad, then retreats.

A continuous seed 1 recording passed with the latch at 81.38° after
withdrawal and the door at −0.58675 rad after release. The test runner
reused the first RGB-D frames to reduce rendering cost. Physics, guards,
joint readings and the tracking video updated live. The checked-in script
renders fresh RGB-D frames throughout.

The door check requires 20 consecutive 50 ms ticks with no robot contact,
hinge angle at or below −0.5 rad, latch angle at or above 80°, and an active
PCB mount weld. The weld flag checks constraint activation only.
The reference uses privileged geometry and a fixed nominal path. It has no
visual feedback for randomized starts. Keep sensor removal deferred.

### Continuous wrench pickup

Using the isolated environment above, run from the ASPIRE root with

```bash
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 PYTHONPATH=src /tmp/door/bin/python examples/disassembly/latch_reference.py --wrench --video wrench.mp4
```

This resets once with `wrench_pick`. The door must pass its release check
before pickup starts. A top-down grasp of the collar slipped or exceeded the
contact guard. The nominal side approach points tool +Z along world −X and
closes along world Y. Advance from 101 mm in front of the wrench to 9 mm
past its axis, 41 mm below the top. Close from 0.85 to 0.285, lift 120 mm,
then retreat 60 mm along +X. The collar settles onto the fingers during lift.

The reference checks the following at 20 Hz during retreat and a one-second hold.

- Only finger bodies touch the wrench. Both fingers must contribute during
  the hold, although a single tick can have contact on one side.
- Lift stays at least 100 mm and the wrench clears the holder. Clearance uses
  the v3 collision envelope (169 mm from origin and 31 mm holder height).
- Wrench origin displacement relative to the fingertip stays within 5 mm
  of its post-lift value. Final horizontal retreat must reach 50 mm.
- Throughout pickup the door and latch remain past their thresholds, the PCB
  weld remains active and the ideal grasp remains disabled.

Two nominal seed 1 runs (with and without video) each measured 113.72 mm lift, 60.46 mm retreat and 0.71 mm
maximum relative drift (rounded up). The development runner reused initial
RGB-D frames while stepping live physics. This host-side reference uses
simulator geometry. The diagnostic uses the saved scene.
The public program above runs separately from this diagnostic. Sensor
removal remains deferred.

## Goal and scope

Use the UR20 and OnRobot 2FG7 in `~/disassembly-env` to complete, in order:

1. Unlock the door latch.
2. Open the door while keeping the latch unlocked.
3. Pick the socket wrench from its holder while preserving the open door.
4. **Future:** remove the sensor module, only after the first three stages work reliably.

Start the controller and task design from scratch on **v3**. Do not use
`tasks/latch_door/scripted_check.py` as the baseline or extend its approach policy.
The existing model and calibration remain inputs; controller behavior must be established
from fresh v3 measurements and contact evidence.

This plan targets simulation. Real UR20 execution is a separate integration.

## Source of truth

The simulator is the separate repository `~/disassembly-env`, inspected at commit
`28070bf`. ASPIRE keeps no simulator copy. Use these files explicitly:

- `scenes/tomra_pfand_machine_v3.xml`: full scene.
- `scenes/generate_tomra_v3.py` and `scenes/v3_parts.json`: scene generation and inputs.
- `robots/universal_robots_ur20/ur20_2fg7_v3.xml`: robot assembly.
- `scenes/pcb_release.py`: future module release mechanism.

V3 inherits calibrated robot placement and wrist camera from v2 and adds CAD fingers,
PCB module and harness, door stopper, door nut, and a socket wrench in a holder on the
pedestal. Record the simulator commit and scene identity in every run.

**Version trap:** `scenes/test_tomra.py` loads the original scene through
`tomra_sim.py`; `calibration/check_placement.py` loads v2; the old scripted check
selects the original task by default. Their default results do not validate v3.

## Stage contracts

These are proposed acceptance criteria for the new implementation. Validate dimensions,
clearances and holding intervals against the actual v3 geometry before freezing them.

| Stage | Approach to develop | Completion evidence | Preserve |
|---|---|---|---|
| `latch_unlock` | Approach from the front with fixed-width fingers; contact the lever and push along its physical unlocking arc | `lock_turn` reaches at least 80 degrees and remains unlocked after the fingers withdraw | Cabinet, door and attached module remain stable |
| `door_open` | Reposition to the door edge or handle and push, pull or hook with a fixed-width gripper; select the feasible contact from v3 geometry | `door_hinge` reaches at most −0.5 rad (about 30 degrees open) and remains open after disengagement | Latch unlocked; module attached; no damaging collision |
| `wrench_pick` | Approach the socket wrench in its holder, grasp an accessible section, extract along a collision-free direction, and lift clear | Wrench is clear of the holder, supported by the gripper, and follows a short lift/retreat without slipping | Door remains open; module attached |
| `module_remove` (future) | Develop only after the first three stages pass their gates | Define after validating nut, pivot, lift and harness mechanics | All prerequisites |

A closed gripper or successful motion return alone does not prove a wrench grasp.
Use relative wrench/gripper motion, holder clearance and retained support over a
holding interval. Evaluate sustained latch and door states after contact is removed.
The host evaluator may inspect native state; generated ASPIRE programs must receive
only the public observations and action results.

## Fresh controller development

1. **Inspect v3.** Render the full scene and useful close views; identify latch axis,
   contact surface, door sweep, wrench orientation, holder constraints, finger geometry,
   collision geometry and reachable approach poses. Verify flange, TCP and fingertip
   transforms. Check actuator ordering and gripper width semantics explicitly.
2. **Build a new deterministic reference controller.** Use the native MuJoCo v3 scene
   initially, with seeded resets, bounded robot motion, collision checks and recorded
   observations. Move only robot joints and gripper; do not drive object joints, teleport
   objects or apply object forces to claim robot task success. Direct object actuation
   is useful only for separately labelled mechanism diagnostics.
3. **Solve the latch.** Measure the contact gap at the intended push point, including
   actual finger surfaces. Correct calibration or geometry only when the evidence
   supports it. Establish contact, push progressively, withdraw and verify unlock.
4. **Solve the door.** Start from verified unlock, establish a suitable contact, open,
   disengage and verify that the door stays open. Check the stopper's behavior.
5. **Solve wrench pickup.** Establish a stable grasp, clear the holder, lift and retreat.
   Verify support and the earlier stage predicates.
6. **Chain all three.** Run from the original reset without resetting between stages.
   A stage-specific reset can help development but does not establish chain success.

Record RGB/depth views, robot commands, contact/force evidence, termination reasons
and evaluator outcomes. Use GPU acceleration where supported; first-time Warp kernel
compilation can delay startup. A native MuJoCo reference controller need not depend
on mjlab or PPO.

## How to use ASPIRE for this

ASPIRE refines executable skills through repeated simulation attempts, feedback and
revision. The initial work is to make v3 available through its existing harness contracts.
An initial native adapter now exists in `src/cap_harness/disassembly/`. It supports
full-v3 loading, deterministic nominal resets, typed robot state, front/wrist RGB-D,
and 20 Hz joint/gripper stepping with guarded trajectory execution. There is currently **no runnable disassembly CLI target**.
Changing a task name in a Robosuite command is insufficient.

### 1. Connect v3 to the harness

Complete `src/cap_harness/disassembly/`, following the contract structure in
`src/cap_harness/robosuite/` (adapter, action codec and task registry). Use a configurable
external repository path, `CAP_HARNESS_DISASSEMBLY_ROOT`, defaulting to
`~/disassembly-env`. The initial adapter reads this setting.

The adapter needs:

- Explicit v3 loading, reproducible resets, physics stepping and lifecycle cleanup.
- UR20 joint control and calibrated 2FG7 width control, including holding intermediate widths.
- Frame-explicit robot state, TCP poses, wrist RGB-D observations and camera calibration.
- Collision geometry and robot planning context matching the v3 assembly.
- Typed motion outcomes, cancellation, step budgets and recording.
- Host-only evaluators for `latch_unlock`, `door_open`, `wrench_pick` and the complete chain.
- Stage presets for development plus a complete-chain reset for acceptance runs.

Register the runtime in `configs/environments.json` and the relevant runtime/CLI
factories. Add the UR20 and gripper geometry to the PyRoki/cuRobo provider model
registries and verify joint order, base frame, TCP and collision consistency. Keep
fixed cabinet/holder obstacles distinct from articulated door/latch geometry and
update planning geometry as the door moves. Use SAM3 for visual object localization
when needed; simulator object poses belong in diagnostic/evaluator code.

See [environment architecture](environments.md), [API reference](api-reference.md),
and [Robosuite integration example](robosuite.md).

### 2. Establish a reference run

Port the fresh controller through the public harness API. Require the same physical
success evidence as the native reference run. This checks that control timing,
frames, gripper behavior and observations survive the integration.

### 3. Develop ASPIRE skills

Create a `TASK_CONTEXT.md` for each of the first three stages describing the object,
approach constraints, success condition and recovery opportunities. Then use the
[iterative-debugging skill](../.codex/skills/iterative-debugging/SKILL.md) to refine
`latch_unlock`, followed by `latch_unlock → door_open`, and finally the three-stage chain.
Use [evosearch](../.codex/skills/evosearch/SKILL.md) later if broader strategy search is useful.

Choose fixed development and held-out seed partitions before refinement. Vary base
pose, latch friction and door damping within validated physical ranges; add wrench
and holder variation only after reliable nominal pickup. Freeze skills before
held-out evaluation. Report per-stage success, full-chain success, failures, seeds,
scene/adapter/provider versions and artifact paths. Do not infer chain reliability
from separately successful stages.

Suggested agent prompt once the adapter is implemented:

> Read docs/disassembly.md and the iterative-debugging skill. Use the disassembly
> v3 runtime to refine latch_unlock, then door_open, then wrench_pick. First verify
> the reference controller and stage evaluators through the public harness API.
> Preserve completed stage predicates, record every attempt, and evaluate the frozen
> three-stage skill chain on held-out seeds. Keep sensor-module removal deferred.

Exact launch commands should be added when runtime registration exists and has been
validated. Existing Robosuite commands in its runbook illustrate the harness workflow.

## Evidence collected on 2026-12-14

These are diagnostic results, not acceptance of the new controllers:

- With the v3 XML selected explicitly, the locked door resisted opening (−1.1 degrees).
  Direct actuator opening reached −99.9 degrees; a 60 N handle-body pull after unlock
  reached −95.9 degrees. These establish mechanism behavior, not robot completion.
- Recorded-joint replay against v3 gave a minimum fingertip-site to handle-body-origin
  distance of 8.3–9.0 cm in the contact demonstrations. This is not a surface clearance
  measurement or a proof of contact failure. No robot static overlaps deeper than
  2 mm were reported by that replay check.
- The old v3 scripted policy completed with 0/4 unlocks; its sampled TCP-to-push-point
  distances remained about 14 cm near the end. It is excluded from the new baseline.
- The old module-removal helper left the v3 module held even with the old latch
  released. V3 has a different release mechanism; this helper does not validate it.
- The mjlab v3 entity split is documented as dropping the module's cross-entity weld.
  Verify attachment preservation before using that split for the door task. Prefer
  the full v3 scene for the initial reference controller.

## Immediate implementation order

The nominal chain runs through ASPIRE. Remaining work includes skill refinement and held-out chain evaluation. Sensor-module removal stays deferred
until the first three stages meet the agreed reliability gate.

## Using the initial adapter directly

Install ASPIRE with its `disassembly` extra in a supported Python environment
(Python 3.10–3.12), and configure EGL for headless rendering:

```bash
scripts/bootstrap_disassembly.sh
export MUJOCO_GL=egl
export CAP_HARNESS_DISASSEMBLY_ROOT="$HOME/disassembly-env"
```

```python
from cap_harness.disassembly import DisassemblyAdapter
from cap_harness.contracts import ArmCommand, RobotAction

adapter = DisassemblyAdapter()
try:
    observation = adapter.reset("latch_unlock", seed=1)
    joints = observation.robot_state.joint_positions["primary"]
    result = adapter.step(RobotAction({
        "primary": ArmCommand("joint_position", joints,
                              embodiment="disassembly")
    }))
finally:
    adapter.close()
```

Each step advances 50 ms. Gripper commands are normalized: 0 requests 35 mm,
1 requests 73 mm; an omitted command preserves the previous target. All three task
identities start closed and locked. Only seeded mode varies the cabinet and fixture placement. Use `adapter.check_success()` on the host for the current result. Inspection actuators are removed, the ideal wrench grasp
is disabled, and the full-scene PCB attachment constraints are retained. Trajectory execution now validates joint names, timing, start state, joint limits,
and a maximum target increment of 0.05 rad per tick. It monitors cancellation before
each physics substep, limits servo tracking error to 0.15 rad, checks forbidden
contacts, and reports convergence, timeout and horizon outcomes. Intended finger
contacts are restricted by task and limited to 80 N per contact and 3 mm penetration.
These are initial simulation guard settings, not calibrated physical safety limits.
Contact monitoring is reactive; a swept-volume planner remains to be integrated.
Numerical closed-finger overlaps below 1 micrometre are tolerated only between the
two finger bodies. A longer closed-finger hold produced a larger overlap and was
correctly stopped; the reference approach uses 25% opening (44.5 mm commanded).
The native planner, host evaluator and recorder are integrated into `cap-harness run`.

Run the native motion integration checks with:

```bash
CAP_TEST_DISASSEMBLY=1 MUJOCO_GL=egl .venv-disassembly/bin/python tests/test_disassembly_motion.py
```

`examples/disassembly/latch_reference.py` is a fresh host-side approach diagnostic.
It solves a v3 fingertip standoff pose, executes a guarded interpolated joint path,
and attempts a passive latch push followed by withdrawal and a one-second hold check.
Its privileged geometry access is for reference-controller development, not an agent
policy. Run it with the same environment settings as the motion checks. It returns
success only after measured withdrawal of at least 8 cm and sustained unlock.

The default `two_push` strategy presses the upper lever partway, retracts to
clear the housing, then lifts the opposite end from below. The second stroke
uses an offset of 39 mm toward the robot and 43 mm outside the door edge
relative to the initial pivot. The gripper stays at 25% opening. The controller
uses simulator geometry and latch angle directly. The earlier `fixed_arc`,
`feedback` and `angled` experiments remain available for comparison.

To record the close-up at 20 fps, install ffmpeg with libx264 and run

```bash
MUJOCO_GL=egl .venv-disassembly/bin/python examples/disassembly/latch_reference.py --video latch.mp4
```

The MP4 destination is overwritten. The final JSON reports the minimum angle
over 20 hold ticks and the final angle in degrees. Exit code 1 indicates a
failed attempt. Use `--door` to continue through opening or `--wrench` for all three stages.

Two completed nominal v3 runs (seed 1, with and without video) each held
81.38° for one second after at least 8 cm of withdrawal. A separate attempt
terminated before reporting a result. Randomized starts remain untested.
