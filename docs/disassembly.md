# TOMRA disassembly with ASPIRE: v3 plan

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

Fresh v3 inspection and robot reference controller → latch unlock → door opening →
wrench pickup → harness adapter and UR20 providers → reference run through ASPIRE →
skill refinement and held-out chain evaluation. Sensor-module removal stays deferred
until the first three stages meet the agreed reliability gate.

## Using the initial adapter directly

Install ASPIRE with its `disassembly` extra in a supported Python environment
(Python 3.10–3.12), and configure EGL for headless rendering:

```bash
uv venv --python 3.12 .venv-disassembly
uv pip install --python .venv-disassembly/bin/python -e '.[disassembly]'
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
identities currently reset to the same closed, locked nominal scene, without domain
randomization. The seed is recorded for future randomization. No task success is
claimed by this interface. Inspection actuators are removed, the ideal wrench grasp
is disabled, and the full-scene PCB attachment constraints are retained. Trajectory execution now validates joint names, timing, start state, joint limits,
and a maximum target increment of 0.05 rad per tick. It monitors cancellation before
each physics substep, limits servo tracking error to 0.15 rad, checks forbidden
contacts, and reports convergence, timeout and horizon outcomes. Intended finger
contacts are restricted by task and limited to 80 N per contact and 3 mm penetration.
These are initial simulation guard settings, not calibrated physical safety limits.
Contact monitoring is reactive; a swept-volume planner remains to be integrated.
Numerical closed-finger overlaps below 1 micrometre are tolerated only between the
two finger bodies. A longer closed-finger hold produced a larger overlap and was
correctly stopped; the reference approach first opens the gripper halfway.
Provider models, host stage evaluators, recording and CLI registration remain
implementation work before agent skill runs.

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

Fresh v3 development reached the standoff reliably in nominal diagnostic attempts.
A straight approach hit the door with a finger; rolling the gripper 90 degrees and
moving 3 cm farther outside the edge cleared that obstruction. One push rotated the
passive latch to 0.966 rad (55.3 degrees) before a contact guard stopped it. This is
partial progress: the 80-degree unlock and post-withdrawal condition remain unverified.
The diagnostic exposes `--strategy fixed_arc` (the default and best measured partial
result), `--strategy feedback`, and `--strategy angled`. The feedback experiment
reached about 30 degrees before the housing contacted the latch; the angled approach
stopped on finger-to-door contact. These strategies remain development experiments,
not accepted task policies. Door opening and wrench pickup have not yet been developed.
Diagnostic logs are under `outputs/disassembly-reference/`.
