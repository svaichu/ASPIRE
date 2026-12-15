"""Native MuJoCo foundation for TOMRA v3; no object actuation or ideal grasp."""
from __future__ import annotations

from copy import copy
from dataclasses import replace
import os
from pathlib import Path
from threading import Event

import numpy as np

from cap_harness.contracts import (
    ArmCommand,
    CameraObservation,
    ExecutionResult,
    Observation,
    RobotAction,
    RobotState,
    StepResult,
    TaskContext,
    Trajectory,
)
from cap_harness.errors import ApiError, ErrorCode
from cap_harness.geometry import matrix_to_pose

from .registry import DisassemblyTaskRegistry

JOINT_NAMES = tuple(f"arm_{name}_joint" for name in (
    "shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"))


class DisassemblyAdapter:
    """One 20 Hz tick per step. Gripper 0=35 mm, 1=73 mm opening.

    Provides reset, RGB-D, joint stepping and guarded trajectory execution.
    The local planner uses this episode’s compiled UR20 model.
    """
    BASE_FRAME = "ur20_base"
    embodiment = "disassembly"
    arms = ("primary",)
    gripper_holds_intermediate = True

    def __init__(self, *, root=None, registry=None, camera_width=320,
                 camera_height=180, horizon=3000, run_observer=None, init_mode="saved",
                 yaw_limit_deg=15.):
        if init_mode not in ("saved", "seeded"):
            raise ValueError("Expected saved or seeded init_mode")
        if not 0 <= yaw_limit_deg <= 15:
            raise ValueError("yaw_limit_deg must be between 0 and 15")
        self.yaw_limit_deg = float(yaw_limit_deg)
        self.init_mode = init_mode
        self._run_observer = run_observer
        self.root = Path(root or os.environ.get(
            "CAP_HARNESS_DISASSEMBLY_ROOT", "~/disassembly-env")).expanduser().resolve()
        self.registry = registry or DisassemblyTaskRegistry()
        if camera_width <= 0 or camera_height <= 0 or horizon <= 0:
            raise ValueError("camera dimensions and horizon must be positive")
        self.width, self.height, self.horizon = camera_width, camera_height, horizon
        self.model = self.data = self._renderer = None
        self.control_period_s = 0.05
        self._peak_finger_force_n = 0.0
        self._steps = 0
        self._terminal = False
        self._cancel = Event()

    @property
    def current_time_s(self):
        self._require_reset()
        return float(self.data.time)

    def _require_reset(self):
        if self.data is None:
            raise RuntimeError("reset() must be called first")

    def reset(self, task_ref, seed):
        import mujoco
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        metadata = self.registry.resolve(task_ref)
        self.close()
        path = self.root / "scenes/tomra_pfand_machine_v3.xml"
        spec = mujoco.MjSpec.from_file(str(path))
        if self.init_mode == "seeded":
            # Translate the fixture and free tool equally in the pedestal XY plane.
            rng = np.random.default_rng(seed)
            offset = rng.uniform(-.020, .020, 2)
            cabinet_xy = rng.uniform(-.010, .010, 2)
            yaw = np.deg2rad(rng.uniform(-self.yaw_limit_deg, self.yaw_limit_deg))
            c, s = np.cos(yaw), np.sin(yaw)
            rotation = np.array([[c, -s], [s, c]])
            # These are separate world children in v3. Keep the catch, hinge,
            # interior and door stop aligned without moving the robot or room.
            for name in ("cabinet", "printer_module", "bin", "interior_fixed", "door",
                         "sensor_module", "door_stop", "machine_rear_frame"):
                body = spec.body(name)
                body.pos[:2] = rotation @ body.pos[:2] + cabinet_xy
                if name == "door_stop":  # v3 specifies this mount in degrees
                    body.alt.euler[2] += np.rad2deg(yaw)
                else:
                    body.quat[:] = [np.cos(yaw/2), 0., 0., np.sin(yaw/2)]
            spec.body("tool_holder").pos[:2] += offset
            spec.worldbody.add_camera(name="fixture", pos=[1.525, .321, 1.38], fovy=28)
            # Fixed side view along -Y with world +Z up.
            spec.worldbody.add_camera(name="latch", pos=[.247, .813, 1.24],
                                      quat=[0, 0, 2**-.5, 2**-.5], fovy=36)
            spec.worldbody.add_camera(name="sweep", pos=[.50, 0., 2.55], fovy=68)
            metadata = replace(metadata, camera_names=(*metadata.camera_names, "fixture", "latch", "sweep"))
        # Remove inspection servos entirely: a zero target would still hold
        # the latch/door. Preserve full-scene module constraints and CAD bodies.
        for actuator in list(spec.actuators):
            if actuator.name in {"door_act", "lock_act", "printer_act", "bin_act", "latch_act"}:
                spec.delete(actuator)
        # Keyframe ctrl lengths change when inspection actuators are removed.
        for key in spec.keys:
            key.ctrl = np.asarray(key.ctrl)[5:]
        self.model = spec.compile()
        # Single-sample depth avoids mixed foreground and background at silhouettes.
        if self.init_mode == "seeded":
            self.model.vis.quality.offsamples = 0
            # The stock front camera is outside the v3 enclosure. Aim from
            # inside the wall at the workspace centre (0.68, 0, 1.0).
            front = self.model.camera("front")
            front.pos[:] = [1.85, .9, 1.9]
            front.quat[:] = [.38518363, .21628267, .43924048, .78225519]
            front.fovy[0] = 72
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("closed_locked").id)
        if self.init_mode == "seeded":
            # The keyframe stores the original world pose for the free PCB.
            module = self.model.joint("module_free").qposadr[0]
            self.data.joint("module_free").qpos[:] = self.model.qpos0[module:module+7]
            self.data.joint("socket_tool_freejoint").qpos[:2] += offset
        self.data.eq_active[self.model.equality("wrench_ideal_grasp").id] = 0
        self._qadr = np.array([self.model.joint(n).qposadr[0] for n in JOINT_NAMES])
        self._vadr = np.array([self.model.joint(n).dofadr[0] for n in JOINT_NAMES])
        joint_ids = [self.model.joint(n).id for n in JOINT_NAMES]
        self._act = []
        for jid in joint_ids:
            ids = np.flatnonzero((self.model.actuator_trnid[:, 0] == jid) &
                                (self.model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT))
            if len(ids) != 1:
                raise ValueError("expected one joint actuator per UR20 joint")
            self._act.append(int(ids[0]))
        self._grip = self.model.actuator("arm_2fg7_fingers").id
        ratio = self.control_period_s / self.model.opt.timestep
        self._substeps = round(ratio)
        if not np.isclose(ratio, self._substeps):
            raise ValueError("physics timestep must divide control period")
        self._steps, self._terminal = 0, False
        self._cancel.clear()
        self.metadata = metadata
        self._context = TaskContext(metadata.suite_name, 0, metadata.task_name,
                                    metadata.language, "disassembly",
                                    {"scene_version": "v3", "seed": seed, "init_mode": self.init_mode,
                                     "yaw_limit_deg": self.yaw_limit_deg if self.init_mode == "seeded" else 0.})
        self.data.ctrl[self._act] = self.data.qpos[self._qadr]
        mujoco.mj_forward(self.model, self.data)
        from .evaluator import StageEvaluator
        self.evaluator = StageEvaluator(self.model, self.data, metadata.task_name)
        observation = self.get_observation()
        if self._run_observer is not None:
            self._run_observer.on_reset(observation, metadata.to_manifest_record())
        return observation

    def check_success(self):
        return self.evaluator.success

    def _base_from_world(self):
        b = self.data.body("arm_base")
        result = np.eye(4)
        result[:3, :3] = b.xmat.reshape(3, 3).T
        result[:3, 3] = -result[:3, :3] @ b.xpos
        return result

    def get_robot_state(self):
        self._require_reset()
        site = self.data.site("arm_2fg7_tcp")
        transform = np.eye(4)
        transform[:3, :3] = site.xmat.reshape(3, 3)
        transform[:3, 3] = site.xpos
        # Vendor model uses gear=2 and a 35 mm zero-travel opening.
        width = 0.035 + 2 * self.data.joint("arm_2fg7_finger_left_joint").qpos[0]
        return RobotState(self.data.qpos[self._qadr], self.data.qvel[self._vadr],
                          matrix_to_pose(self._base_from_world() @ transform, frame=self.BASE_FRAME),
                          float(np.clip((width - .035) / .038, 0, 1)), self.BASE_FRAME,
                          joint_names=JOINT_NAMES, timestamp_s=self.current_time_s,
                          embodiment=self.embodiment)

    def get_planning_context(self):
        from cap_harness.contracts import RobotPlanningContext
        return RobotPlanningContext(
            embodiment=self.embodiment, model="ur20_2fg7",
            joint_names={"primary": JOINT_NAMES},
            base_transforms={"primary": np.eye(4)},
            end_effector_links={"primary": "arm_2fg7_tcp"},
        )

    def get_task_context(self):
        self._require_reset()
        return self._context

    def get_observation(self):
        import mujoco
        self._require_reset()
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        cameras = {}
        for name in self.metadata.camera_names:
            self._renderer.disable_depth_rendering()
            self._renderer.update_scene(self.data, camera=name)
            rgb = self._renderer.render().copy()
            self._renderer.enable_depth_rendering()
            depth = self._renderer.render().copy()
            cid = self.model.camera(name).id
            focal = .5 * self.height / np.tan(np.deg2rad(self.model.cam_fovy[cid]) / 2)
            intrinsics = np.array([[focal, 0, self.width / 2],
                                   [0, focal, self.height / 2], [0, 0, 1]])
            transform = np.eye(4)
            transform[:3, :3] = self.data.cam_xmat[cid].reshape(3, 3) @ np.diag([1, -1, -1])
            transform[:3, 3] = self.data.cam_xpos[cid]
            cameras[name] = CameraObservation(rgb, depth, intrinsics, f"camera/{name}",
                matrix_to_pose(self._base_from_world() @ transform, frame=self.BASE_FRAME),
                self.current_time_s)
        return Observation(cameras, self.get_robot_state(), self._context, self.current_time_s)

    def step(self, action):
        if self._run_observer is not None:
            self._run_observer.before_step(action)
        result = self._step(action)
        if result.ok:
            self.evaluator.update()
        elif result.terminated:
            self.evaluator.success = False
        if self._run_observer is not None:
            self._run_observer.after_step(action, result)
        return result

    def register_contact_planner(self, tools):
        tools.register(self.plan_contact_step, name="disassembly.plan_contact_step",
                       layer="extension", capability="planning", public=True)

    def plan_contact_step(self, target, opening=.25):
        """Return a guarded joint target for one simulated tick, or None if blocked."""
        import mujoco
        self._require_reset()
        if self._terminal or self._cancel.is_set():
            return None
        goal = ArmCommand("joint_position", target, gripper_position=opening,
                          embodiment=self.embodiment)
        start = self.data.ctrl[self._act]
        # Only _advance runs on the copy. No observers, renderer or evaluator updates.
        trial = copy(self)
        trial.data = mujoco.MjData(self.model)
        for scale in (1., .75, .5, .25, 0., -.25, -.5, -1., -2.):
            mujoco.mj_copyData(trial.data, self.model, self.data)
            trial._terminal = False
            candidate = replace(goal, target=start + scale * (goal.target - start))
            action = RobotAction({"primary": candidate})
            if trial._advance(action, preview=True) is not None or trial._peak_finger_force_n > 75:
                continue
            # Leave room to brake if momentum would overload a stationary target.
            if trial._peak_finger_force_n or scale != 1.:
                if trial._advance(action, preview=True) is not None or trial._peak_finger_force_n > 75:
                    continue
            return candidate.target.tolist()
        return None

    def _step(self, action):
        failure = self._advance(action)
        if failure is not None:
            return failure
        self._steps += 1
        self._terminal = self._steps >= self.horizon
        return StepResult(True, observation=self.get_observation(), truncated=self._terminal,
                          diagnostics={"peak_finger_force_n": self._peak_finger_force_n})

    def _advance(self, action, *, preview=False):
        """Advance guarded physics, returning a failure only if a check trips."""
        import mujoco
        self._require_reset()
        if self._terminal:
            return StepResult(False, error=ApiError(ErrorCode.TERMINATED, "episode has ended"))
        if set(action.arms) != {"primary"}:
            raise ValueError("action must contain only the primary arm")
        command = action.arms["primary"]
        if command.embodiment != self.embodiment:
            raise ValueError("expected disassembly command")
        limits = self.model.jnt_range[[self.model.joint(n).id for n in JOINT_NAMES]]
        if np.any(command.target < limits[:, 0]) or np.any(command.target > limits[:, 1]):
            raise ValueError("joint target outside robot limits")
        # Bound both target increments and servo tracking error before advancing.
        if np.max(np.abs(command.target - self.data.ctrl[self._act])) > .05 + 1e-9:
            return StepResult(False, error=ApiError(ErrorCode.SAFETY_INTERLOCK,
                "joint target increment exceeds 0.05 rad"))
        if np.max(np.abs(command.target - self.data.qpos[self._qadr])) > .15:
            return StepResult(False, error=ApiError(ErrorCode.SAFETY_INTERLOCK,
                "joint target is more than 0.15 rad from measured joints"))
        self.data.ctrl[self._act] = command.target
        if command.gripper_position is not None:
            self.data.ctrl[self._grip] = .035 + .038 * command.gripper_position
        self._peak_finger_force_n = 0.0
        for _ in range(self._substeps):
            if self._cancel.is_set():
                self.data.ctrl[self._act] = self.data.qpos[self._qadr]
                return StepResult(False, error=ApiError(ErrorCode.CANCELLED, "motion cancelled"))
            previous_time = self.data.time
            mujoco.mj_step(self.model, self.data)
            if self.data.time <= previous_time:
                self._terminal = True
                return StepResult(False, terminated=True, error=ApiError(
                    ErrorCode.CONTROLLER_FAILED, "physics reset during execution"))
            if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
                self._terminal = True
                return StepResult(False, terminated=True,
                    error=ApiError(ErrorCode.CONTROLLER_FAILED, "non-finite simulation state"))
            collision = self._forbidden_contact()
            if collision is not None:
                self.data.ctrl[self._act] = self.data.qpos[self._qadr]
                self._terminal = True
                return StepResult(False, observation=None if preview else self.get_observation(), terminated=True,
                    error=ApiError(ErrorCode.SAFETY_INTERLOCK, "forbidden robot contact",
                                   details={"bodies": collision, **self._contact_details}))
        return None

    def _forbidden_contact(self):
        """Monitor physical contacts; only finger contacts with task surfaces are allowed.

        This is reactive monitoring, not a swept-volume collision planner.
        Adjacent robot links are handled by the model's contact exclusions.
        """
        self._contact_details = {}
        allowed = {"latch_unlock": {"lock_handle"},
                   "door_open": {"lock_handle", "door"},
                   "wrench_pick": {"lock_handle", "door", "ks_tools_10mm_extension"}}
        fingers = {"arm_2fg7_finger_left", "arm_2fg7_finger_right"}
        import mujoco
        for index, contact in enumerate(self.data.contact[:self.data.ncon]):
            if contact.dist > -1e-7:
                continue
            bodies = [self.model.body(self.model.geom_bodyid[g]).name
                      for g in (contact.geom1, contact.geom2)]
            if set(bodies) == fingers and contact.dist > -1e-6:
                continue
            robot = [b.startswith("arm_") for b in bodies]
            if not any(robot):
                continue
            if any(bodies[i] in fingers and bodies[1-i] in allowed[self.metadata.task_name]
                   for i in (0, 1)):
                force = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, index, force)
                magnitude = float(np.linalg.norm(force[:3]))
                self._peak_finger_force_n = max(self._peak_finger_force_n, magnitude)
                if contact.dist < -.003 or magnitude > 80:
                    self._contact_details = {"penetration_m": float(-contact.dist),
                        "contact_force_n": magnitude}
                    return bodies
                continue
            return bodies
        return None

    def cancel(self):
        """Thread-safe request; checked before every physics substep."""
        self._cancel.set()

    def clear_cancellation(self):
        self._cancel.clear()

    def execute_trajectory(self, trajectory):
        """Execute timed waypoints, then allow at most 100 ticks to settle."""
        if not isinstance(trajectory, Trajectory):
            raise ValueError("expected a single-arm Trajectory")
        if trajectory.embodiment != self.embodiment or trajectory.arm != "primary":
            raise ValueError("expected disassembly primary-arm trajectory")
        if tuple(trajectory.joint_names) != JOINT_NAMES:
            raise ValueError("trajectory joint names do not match UR20")
        if not np.isclose(trajectory.dt_s, self.control_period_s, rtol=0, atol=1e-9):
            raise ValueError("trajectory period must be 0.05 s")
        state = self.get_robot_state()
        expected = trajectory.expected_start
        if (expected.arms != self.arms or expected.base_frame != self.BASE_FRAME or
            tuple(expected.joint_names["primary"]) != JOINT_NAMES):
            raise ValueError("expected_start does not describe this robot")
        def failure(code, message, steps=0, observation=None, terminated=False, truncated=False):
            return ExecutionResult(False, steps, final_observation=observation,
                terminated=terminated, truncated=truncated, error=ApiError(code, message))
        if (np.max(np.abs(state.joint_positions["primary"] - expected.joint_positions["primary"])) > .02
            or abs(state.gripper_positions["primary"] - expected.gripper_positions["primary"]) > .02):
            return failure(ErrorCode.STALE_PLAN, "robot moved since trajectory planning")
        points = trajectory.joint_positions
        chain = np.vstack([self.data.ctrl[self._act], points])
        if np.max(np.abs(np.diff(chain, axis=0))) > .05 + 1e-9:
            return failure(ErrorCode.SAFETY_INTERLOCK, "trajectory exceeds 1 rad/s target rate")
        ids = [self.model.joint(n).id for n in JOINT_NAMES]
        limits = self.model.jnt_range[ids]
        if np.any(points < limits[:, 0]) or np.any(points > limits[:, 1]):
            raise ValueError("trajectory contains out-of-range joints")
        final = None
        for tick in range(len(points) + 100):
            index = min(tick, len(points)-1)
            grip = None if trajectory.gripper_positions is None else float(trajectory.gripper_positions[index])
            result = self.step(RobotAction({"primary": ArmCommand("joint_position", points[index],
                gripper_position=grip, embodiment=self.embodiment)}))
            final = result.observation or final
            if not result.ok:
                return ExecutionResult(False, tick, final_observation=final,
                    terminated=result.terminated, truncated=result.truncated, error=result.error)
            if result.truncated:
                return failure(ErrorCode.TRUNCATED, "episode horizon reached", tick+1, final, truncated=True)
            error = float(np.max(np.abs(final.robot_state.joint_positions["primary"] - points[-1])))
            velocity = float(np.max(np.abs(final.robot_state.joint_velocities["primary"])))
            grip_error = 0 if grip is None else abs(final.robot_state.gripper_positions["primary"] - grip)
            if tick >= len(points)-1 and error <= .01 and velocity <= .03 and grip_error <= .02:
                return ExecutionResult(True, tick+1, final_observation=final,
                                       final_errors={"primary": error})
        return failure(ErrorCode.TIMEOUT, "trajectory did not settle", len(points)+100, final)

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
        self._renderer = self.data = self.model = None
