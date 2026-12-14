"""Fresh host-side v3 latch contact experiment with explicit withdrawal verification.

Run with MUJOCO_GL=egl and ASPIRE installed. Uses privileged scene geometry
only as a reference-controller diagnostic; not an ASPIRE generated policy.
"""
import argparse
import json
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from cap_harness.contracts import ArmCommand, RobotAction, Trajectory
from cap_harness.disassembly import DisassemblyAdapter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", choices=("fixed_arc", "feedback", "angled"), default="fixed_arc")
    args = parser.parse_args()
    adapter = DisassemblyAdapter(camera_width=160, camera_height=90)
    try:
        state = adapter.reset("latch_unlock", 1).robot_state
        q = state.joint_positions["primary"].copy()
        for _ in range(10):
            result = adapter.step(RobotAction({"primary": ArmCommand(
                "joint_position", q, gripper_position=.25, embodiment="disassembly")}))
            if not result.ok:
                raise RuntimeError(str(result.error))
        state = adapter.get_robot_state()
        model, live = adapter.model, adapter.data
        scratch = mujoco.MjData(model)
        scratch.qpos[:] = live.qpos
        adr = adapter._qadr
        site_id = model.site("arm_2fg7_fingertip").id
        # Stand off in front of the upper end of the latch. Tool +z faces
        # the cabinet; fingers separate vertically to clear the door edge.
        pivot = live.body("lock_handle").xpos.copy()
        target = pivot + [.10, .05, .04]
        rotation = np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])
        if args.strategy == "angled":
            rotation = np.array([[-2**-.5, 0., -2**-.5], [0., 1., 0.], [2**-.5, 0., -2**-.5]])
        def residual(joints):
            scratch.qpos[adr] = joints
            mujoco.mj_kinematics(model, scratch)
            current = scratch.site_xmat[site_id].reshape(3, 3)
            return np.r_[scratch.site_xpos[site_id] - target,
                         .2 * Rotation.from_matrix(rotation @ current.T).as_rotvec()]
        initial = state.joint_positions["primary"]
        limits = model.jnt_range[[model.joint(n).id for n in state.joint_names["primary"]]]
        solution = least_squares(residual, initial, bounds=(limits[:, 0], limits[:, 1]),
                                 max_nfev=500)
        error = residual(solution.x)
        report = {"stage": "latch_approach", "strategy": args.strategy, "position_error_m": float(np.linalg.norm(error[:3])),
                  "rotation_error_rad": float(np.linalg.norm(error[3:])/.2),
                  "target_world_m": target.tolist(), "unlocked": False}
        if np.linalg.norm(error[:3]) > .005 or np.linalg.norm(error[3:]) > .01:
            report["status"] = "ik_failed"
            print(json.dumps(report, indent=2))
            return 1
        # Conservative interpolation is monitored at every physics substep.
        count = max(2, int(np.max(np.abs(solution.x - initial))/.025)+1)
        path = np.linspace(initial, solution.x, count)
        trajectory = Trajectory(path, .05, state.joint_names["primary"],
                                "v3-reference-ik", False, state,
                                gripper_positions=np.full(count, .25), embodiment="disassembly")
        execution = adapter.execute_trajectory(trajectory)
        report.update(status="approach_reached" if execution.ok else "approach_stopped",
                      steps=execution.steps_executed,
                      error=None if execution.error is None else str(execution.error),
                      details={} if execution.error is None else dict(execution.error.details),
                      latch_angle_rad=float(live.joint("lock_turn").qpos[0]))
        print(json.dumps(report, indent=2), flush=True)
        if not execution.ok:
            return 1
        # Fresh contact strategy: approach the upper lever face from the front,
        # then follow its unlocking arc. Object joints remain passive.
        scratch.qpos[:] = live.qpos
        current_q = adapter.get_robot_state().joint_positions["primary"].copy()
        targets = [pivot + [offset, .05, .04] for offset in np.linspace(.10, .015, 45)]
        if args.strategy == "feedback":
            targets += [None] * 180
        else:
            targets += [pivot + [.015-.045*np.sin(angle), .05, .04*np.cos(angle)]
                        for angle in np.linspace(0, np.pi/2, 160 if args.strategy == "angled" else 65)]
        stopped = None
        for target in targets:
            if target is None:
                tip = live.site("arm_2fg7_fingertip").xpos.copy()
                target = pivot + Rotation.from_rotvec([0, -.08, 0]).apply(tip-pivot)
                target[1] = pivot[1] + .05
            solved = least_squares(residual, current_q, bounds=(limits[:, 0], limits[:, 1]),
                                   max_nfev=60)
            if np.linalg.norm(residual(solved.x)[:3]) > .005:
                stopped = "contact_ik_failed"
                break
            command = current_q + np.clip(solved.x-current_q, -.02, .02)
            result = adapter.step(RobotAction({"primary": ArmCommand(
                "joint_position", command, gripper_position=.25, embodiment="disassembly")}))
            if not result.ok:
                stopped = {"error": str(result.error), "details": dict(result.error.details),
                           "target_world_m": target.tolist()}
                break
            current_q = adapter.get_robot_state().joint_positions["primary"].copy()
            if live.joint("lock_turn").qpos[0] >= np.deg2rad(80):
                break
        angle = float(live.joint("lock_turn").qpos[0])
        withdrew = False
        if stopped is None and angle >= np.deg2rad(80):
            retreat_start = live.site("arm_2fg7_fingertip").xpos.copy()
            for offset in np.linspace(0, .12, 40):
                target = retreat_start + [offset, 0, 0]
                solved = least_squares(residual, current_q, bounds=(limits[:, 0], limits[:, 1]),
                                       max_nfev=60)
                result = adapter.step(RobotAction({"primary": ArmCommand(
                    "joint_position", current_q + np.clip(solved.x-current_q, -.02, .02),
                    gripper_position=.25, embodiment="disassembly")}))
                if not result.ok:
                    stopped = str(result.error)
                    break
                current_q = adapter.get_robot_state().joint_positions["primary"].copy()
            if stopped is None:
                withdrew = bool(live.site("arm_2fg7_fingertip").xpos[0] - retreat_start[0] >= .08)
                for _ in range(20):
                    result = adapter.step(RobotAction({"primary": ArmCommand(
                        "joint_position", current_q, gripper_position=.25, embodiment="disassembly")}))
                    if not result.ok or live.joint("lock_turn").qpos[0] < np.deg2rad(80):
                        withdrew = False
                        break
        print(json.dumps({"stage": "latch_contact", "latch_angle_rad": angle,
                          "threshold_reached": bool(angle >= np.deg2rad(80)),
                          "stop": stopped, "unlocked_verified_after_withdrawal": withdrew}, indent=2), flush=True)
        return 0 if withdrew else 1
    finally:
        adapter.close()


if __name__ == "__main__":
    raise SystemExit(main())
