"""Host-side v3 reference for latch unlock, door opening and wrench pickup.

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



class RecordedAdapter(DisassemblyAdapter):
    """Capture a side view at the control frequency, including the approach."""

    def __init__(self, video):
        super().__init__(camera_width=160, camera_height=90)
        self.follow_wrench = False
        self.video = video
        self.writer = self.view = None

    def get_observation(self):
        observation = super().get_observation()
        if self.video:
            import subprocess
            if self.view is None:
                self.view = mujoco.Renderer(self.model, height=360, width=640)
                self.camera = mujoco.MjvCamera()
                self.camera.lookat[:] = self.data.body("lock_handle").xpos
                self.camera.azimuth = -105
                self.camera.elevation = -12
                self.camera.distance = .42
                self.writer = subprocess.Popen([
                    "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo",
                    "-pix_fmt", "rgb24", "-s", "640x360", "-r", "20", "-i", "-",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", self.video
                ], stdin=subprocess.PIPE)
            if self.follow_wrench:
                self.camera.lookat[:] = self.data.body("ks_tools_10mm_extension").xpos + [0, 0, -.07]
                self.camera.distance = .53
                self.camera.azimuth = -65
            elif self.metadata.task_name in ("door_open", "wrench_pick"):
                self.camera.lookat[:] = self.data.body("lock_handle").xpos + [0, 0, -.075]
                self.camera.distance = .95
                self.camera.azimuth = -125 + np.rad2deg(self.data.joint("door_hinge").qpos[0])
            self.view.update_scene(self.data, camera=self.camera)
            self.writer.stdin.write(self.view.render().tobytes())
        return observation

    def close(self):
        if self.view is not None:
            self.view.close()
            self.view = None
            self.writer.stdin.close()
            if self.writer.wait():
                raise RuntimeError("Video encoding failed")
        super().close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", choices=("two_push", "fixed_arc", "feedback", "angled"), default="two_push")
    parser.add_argument("--video", help="Output MP4 path (requires ffmpeg)")
    parser.add_argument("--door", action="store_true", help="Continue to a guarded door pull")
    parser.add_argument("--wrench", action="store_true", help="Unlock, open, then pick the wrench")
    args = parser.parse_args()
    adapter = RecordedAdapter(args.video)
    try:
        task = "door_open" if args.door else "latch_unlock"
        adapter.reset("wrench_pick" if args.wrench else task, 1)
        status = unlock(adapter, args.strategy)
        if status or not (args.door or args.wrench):
            return status
        status = pull_door(adapter)
        if status or not args.wrench:
            return status
        adapter.follow_wrench = True
        return pick_wrench(adapter)
    finally:
        adapter.close()


def unlock(adapter, strategy):
    state = adapter.get_robot_state()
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
    if strategy == "angled":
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
    report = {"stage": "latch_approach", "strategy": strategy, "position_error_m": float(np.linalg.norm(error[:3])),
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
    if strategy == "feedback":
        targets += [None] * 180
    else:
        targets += [pivot + [.015-.045*np.sin(angle), .05, .04*np.cos(angle)]
                    for angle in np.linspace(0, np.pi/2, 160 if strategy == "angled" else 65)]
    if strategy == "two_push":
        # Stop before the housing crowds the lever. Retract, approach
        # below the opposite end and lift it to finish the rotation.
        targets = targets[:63]
        corners = [targets[-1] - pivot, [.10, .05, .035], [.10, .043, -.08],
                   [.039, .043, -.08], [.039, .043, .04]]
        for start, end in zip(corners, corners[1:]):
            targets.extend(pivot + np.linspace(start, end, 70))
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
    hold = []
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
                hold.append(float(np.rad2deg(live.joint("lock_turn").qpos[0])))
                if not result.ok or result.truncated or live.joint("lock_turn").qpos[0] < np.deg2rad(80):
                    withdrew = False
                    break
    print(json.dumps({"stage": "latch_contact", "latch_angle_rad": angle,
                      "hold_min_deg": min(hold, default=None),
                      "final_deg": float(np.rad2deg(live.joint("lock_turn").qpos[0])),
                      "threshold_reached": bool(angle >= np.deg2rad(80)),
                      "stop": stopped, "unlocked_verified_after_withdrawal": withdrew}, indent=2), flush=True)
    return 0 if withdrew else 1


def pull_door(adapter):
    model, live = adapter.model, adapter.data
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = live.qpos
    state = adapter.get_robot_state()
    limits = model.jnt_range[[model.joint(n).id for n in state.joint_names["primary"]]]
    tip = "arm_2fg7_fingertip"
    pivot = live.body("lock_handle").xpos.copy()
    hinge = live.body("door").xpos.copy()
    initial = np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])
    start = live.site(tip).xpos.copy() - pivot

    def residual(q):
        scratch.qpos[adapter._qadr] = q
        mujoco.mj_kinematics(model, scratch)
        site = scratch.site(tip)
        return np.r_[site.xpos - target,
                     .2 * Rotation.from_matrix(rotation @ site.xmat.reshape(3, 3).T).as_rotvec()]

    # Hook the rear of the bezel 170 mm below the handle. Keep the
    # housing outside the edge while the fingers overlap it by 12 mm.
    # Each waypoint is (handle-relative xyz, tool yaw, hinge sweep).
    corners = [(*start, 0, 0), (.15, .18, 0, 0, 0),
               (-.06, .105, -.17, 1.05, 0), (-.06, -.012, -.17, 1.05, 0),
               (-.06, -.012, -.17, 1.05, -.6), (.03, .16, 0, 1.05, -.6)]
    weld = model.equality("pcb_mount_weld").id
    stages = ("clear_edge", "turn", "hook", "pull", "release")
    for i, (a, b) in enumerate(zip(corners, corners[1:])):
        for x, y, z, yaw, angle in np.linspace(a, b, 230 if i == 3 else 75):
            sweep = Rotation.from_euler("z", angle)
            target = hinge + sweep.apply(pivot - hinge + [x, y, z])
            rotation = Rotation.from_euler("z", yaw + angle).as_matrix() @ initial
            q = adapter.get_robot_state().joint_positions["primary"]
            solved = least_squares(residual, q, bounds=limits.T, max_nfev=60)
            if np.linalg.norm(residual(solved.x)[:3]) > .005:
                print("IK failed", stages[i], target)
                return 1
            result = adapter.step(RobotAction({"primary": ArmCommand(
                "joint_position", q + np.clip(solved.x-q, -.02, .02),
                gripper_position=.25, embodiment="disassembly")}))
            if not result.ok or result.truncated:
                print(json.dumps({"stage": stages[i], "target": target.tolist(),
                                  "door_rad": float(live.joint("door_hinge").qpos[0]),
                                  "stop": str(result.error) if result.error else "horizon",
                                  "details": dict(result.error.details) if result.error else {}}))
                return 1
            if not live.eq_active[weld] or live.joint("lock_turn").qpos[0] < np.deg2rad(80):
                print("Lost module attachment or latch unlock during", stages[i])
                return 1

    # Require a full second open without robot contact.
    hold_q = adapter.get_robot_state().joint_positions["primary"].copy()
    for _ in range(20):
        result = adapter.step(RobotAction({"primary": ArmCommand(
            "joint_position", hold_q, gripper_position=.25, embodiment="disassembly")}))
        touching = any(model.body(model.geom_bodyid[g]).name.startswith("arm_")
                       for c in live.contact for g in (c.geom1, c.geom2))
        if (not result.ok or result.truncated or touching or not live.eq_active[weld]
                or live.joint("door_hinge").qpos[0] > -.5
                or live.joint("lock_turn").qpos[0] < np.deg2rad(80)):
            print("Door hold failed", live.joint("door_hinge").qpos)
            return 1
    print(json.dumps({"stage": "door_open", "door_rad": float(live.joint("door_hinge").qpos[0]),
                      "hold_ticks": 20}))
    return 0


def pick_wrench(adapter):
    """Capture the shaft under the drive collar and verify passive support."""
    model, live = adapter.model, adapter.data
    scratch = mujoco.MjData(model)
    wrench = live.body("ks_tools_10mm_extension")
    origin = wrench.xpos.copy()
    tip = live.site("arm_2fg7_fingertip")
    state = adapter.get_robot_state()
    q = state.joint_positions["primary"].copy()
    limits = model.jnt_range[[model.joint(n).id for n in state.joint_names["primary"]]]
    rotation = Rotation.from_euler("z", np.pi).as_matrix() @ np.array(
        [[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    fingers = {model.body("arm_2fg7_finger_" + side).id for side in ("left", "right")}
    weld = model.equality("pcb_mount_weld").id
    ideal = model.equality("wrench_ideal_grasp").id
    # V3 collision geometry extends 168 mm below the wrench origin.
    holder_top = live.body("tool_holder").xpos[2] + .031

    def residual(joints):
        scratch.qpos[adapter._qadr] = joints
        mujoco.mj_kinematics(model, scratch)
        site = scratch.site("arm_2fg7_fingertip")
        return np.r_[site.xpos - target,
                     .2 * Rotation.from_matrix(rotation @ site.xmat.reshape(3, 3).T).as_rotvec()]

    def fail(reason, **details):
        print(json.dumps(dict(stage=stage, tick=tick, stop=reason, **details)))
        return 1

    # Approach along -X with jaws closing along Y. Let the collar settle
    # onto the fingers during lift before measuring slip on retreat.
    phases = [
        ("travel", .101, -.041, .85, 150),
        ("approach", -.009, -.041, .85, 78),
        ("close", -.009, -.041, .285, 28),
        ("lift", -.009, .079, .285, 90),
        ("retreat", .051, .079, .285, 45),
        ("hold", .051, .079, .285, 20),
    ]
    max_slip = 0.
    supported_by = set()
    for stage, x, z, opening, count in phases:
        initial_q = q.copy()
        start = tip.xpos.copy()
        initial_opening = (live.ctrl[adapter._grip] - .035) / .038
        goal = origin + [x, 0, z]
        if stage == "retreat":
            lifted = wrench.xpos.copy()
            offset = lifted - start
        for tick, u in enumerate(np.linspace(0, 1, count)):
            if stage != "travel" or tick == 0:
                target = goal if stage == "travel" else start*(1-u) + goal*u
                solved = least_squares(residual, q, bounds=limits.T)
                if np.linalg.norm(solved.fun) > .002:
                    return fail("ik_failed")
            q = initial_q*(1-u) + solved.x*u if stage == "travel" else solved.x
            result = adapter.step(RobotAction({"primary": ArmCommand(
                "joint_position", q, gripper_position=float(initial_opening*(1-u) + opening*u),
                embodiment="disassembly")}))
            if not result.ok or result.truncated:
                return fail(str(result.error) if result.error else "horizon",
                            details=dict(result.error.details) if result.error else {})
            if (live.eq_active[ideal] or not live.eq_active[weld]
                    or live.joint("door_hinge").qpos[0] > -.5
                    or live.joint("lock_turn").qpos[0] < np.deg2rad(80)):
                return fail("scene_constraints_changed")
            if stage in ("retreat", "hold"):
                contacts = set()
                for contact in live.contact:
                    bodies = model.geom_bodyid[contact.geom]
                    if wrench.id in bodies:
                        contacts.update(bodies)
                contacts.discard(wrench.id)
                if not contacts or not contacts <= fingers:
                    return fail("unsupported_or_external_contact")
                if stage == "hold":
                    supported_by.update(contacts)
                max_slip = max(max_slip, float(np.linalg.norm(wrench.xpos - tip.xpos - offset)))
                if max_slip > .005:
                    return fail("slip", max_slip_m=max_slip)
                if wrench.xpos[2] - origin[2] < .10 or wrench.xpos[2] - .169 <= holder_top:
                    return fail("insufficient_clearance")
    retreat = float(wrench.xpos[0] - lifted[0])
    if retreat < .05 or supported_by != fingers:
        return fail("retention_failed")
    print(json.dumps(dict(stage="wrench_pick", lift_m=float(wrench.xpos[2] - origin[2]),
                          retreat_m=retreat, max_slip_m=max_slip, hold_ticks=20)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
