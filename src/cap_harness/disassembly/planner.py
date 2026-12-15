"""Local UR20 IK on the exact robot compiled for this episode."""
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from cap_harness.contracts import IKResult, PlanResult, Trajectory
from cap_harness.errors import ApiError, ErrorCode
from cap_harness.geometry import pose_to_matrix

from .adapter import JOINT_NAMES


class UR20Planner:
    def __init__(self, adapter):
        self.adapter = adapter
        self.model = adapter.model
        self.scratch = mujoco.MjData(self.model)
        self.scratch.qpos[:] = adapter.data.qpos
        self.addresses = adapter._qadr
        self.limits = self.model.jnt_range[[self.model.joint(n).id for n in JOINT_NAMES]]
        self.world_from_base = np.linalg.inv(adapter._base_from_world())

    def solve_ik(self, target_pose, robot_state, *, arm="primary"):
        def failure(code, message):
            return IKResult(False, arm=arm, embodiment="disassembly", error=ApiError(code, message))

        if arm != "primary" or tuple(robot_state.joint_names[arm]) != JOINT_NAMES:
            return failure(ErrorCode.INVALID_REQUEST, "Expected primary UR20 joint order")
        target = pose_to_matrix(target_pose)
        if target_pose.frame == robot_state.base_frame:
            target = self.world_from_base @ target
        elif target_pose.frame != "world":
            return failure(ErrorCode.INVALID_REQUEST, "Expected world or ur20_base TCP pose")
        seed = robot_state.joint_positions[arm]
        if np.any(seed < self.limits[:, 0]) or np.any(seed > self.limits[:, 1]):
            return failure(ErrorCode.INVALID_REQUEST, "Seed outside UR20 joint limits")

        def residual(q):
            self.scratch.qpos[self.addresses] = q
            mujoco.mj_kinematics(self.model, self.scratch)
            site = self.scratch.site("arm_2fg7_tcp")
            delta = target[:3, :3] @ site.xmat.reshape(3, 3).T
            return np.r_[site.xpos - target[:3, 3], .2 * Rotation.from_matrix(delta).as_rotvec()]

        result = least_squares(residual, seed, bounds=self.limits.T, max_nfev=500)
        if np.linalg.norm(result.fun[:3]) > .002 or np.linalg.norm(result.fun[3:]) > .002:
            return failure(ErrorCode.IK_UNREACHABLE, "No solution within 2 mm and 0.01 rad")
        return IKResult(True, result.x, arm=arm, embodiment="disassembly")

    def plan_to_joints(self, robot_state, target_joints, *, arm="primary",
                       gripper_position=None, scene=None, context=None,
                       time_dilation_factor=None, interpolation_dt_s=None,
                       maximum_trajectory_dt_s=None):
        """Check discrete free-space waypoints against a fresh v3 scene snapshot.

        Contact strokes use guarded step commands. Static checks here cannot
        predict passive object motion or replace guards during execution.
        """
        def failure(code, message):
            return PlanResult(False, error=ApiError(code, message))

        if (arm != "primary" or tuple(robot_state.joint_names[arm]) != JOINT_NAMES or
                (context is not None and context.model != "ur20_2fg7")):
            return failure(ErrorCode.INVALID_REQUEST, "Expected primary UR20 joint order")
        dt = self.adapter.control_period_s
        if ((interpolation_dt_s is not None and not np.isclose(interpolation_dt_s, dt))
                or (maximum_trajectory_dt_s is not None and maximum_trajectory_dt_s < dt)):
            return failure(ErrorCode.INVALID_REQUEST, "UR20 requires a 50 ms controller period")
        start = robot_state.joint_positions[arm]
        goal = np.asarray(target_joints)
        if (goal.shape != start.shape or not np.isfinite(goal).all() or
                np.any(goal < self.limits[:, 0]) or np.any(goal > self.limits[:, 1])):
            return failure(ErrorCode.INVALID_REQUEST, "Invalid UR20 target or joint limit violation")
        increment = .025 * (time_dilation_factor or 1.)
        count = max(2, int(np.ceil(np.max(np.abs(goal-start)) / increment))+1)
        if count > self.adapter.horizon:
            return failure(ErrorCode.PLANNING_FAILED, "Path exceeds episode horizon")
        points = np.linspace(start, goal, count)
        data = self.scratch
        data.qpos[:] = self.adapter.data.qpos
        robot = {i for i in range(self.model.nbody) if self.model.body(i).name.startswith("arm_")}
        for point in points:
            data.qpos[self.addresses] = point
            mujoco.mj_fwdPosition(self.model, data)
            for contact in data.contact:
                if contact.dist < -1e-7 and any(b in robot for b in self.model.geom_bodyid[contact.geom]):
                    return failure(ErrorCode.PLANNING_FAILED, "Robot collision on sampled joint path")
        grip = None if gripper_position is None else np.full(count, gripper_position)
        return PlanResult(True, Trajectory(points, dt, JOINT_NAMES, "ur20", True, robot_state,
                                          gripper_positions=grip, embodiment="disassembly"))
