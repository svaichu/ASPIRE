"""Native v3 integration checks; require MuJoCo, EGL, and the external scene."""
import os
import unittest

import numpy as np

from cap_harness.contracts import Trajectory
from cap_harness.disassembly import DisassemblyAdapter
from cap_harness.errors import ErrorCode


@unittest.skipUnless(os.environ.get("CAP_TEST_DISASSEMBLY") == "1",
                     "set CAP_TEST_DISASSEMBLY=1 with v3 and EGL available")
class DisassemblyMotionTests(unittest.TestCase):
    def setUp(self):
        self.adapter = DisassemblyAdapter(camera_width=80, camera_height=60)
        self.addCleanup(self.adapter.close)
        self.state = self.adapter.reset("latch_unlock", 1).robot_state
        self.q = self.state.joint_positions["primary"].copy()

    def test_contact_preview_isolated_and_guarded(self):
        from unittest.mock import patch

        from cap_harness.contracts import ArmCommand, RobotAction

        adapter = self.adapter
        data = adapter.data
        before = data.time, data.qpos.copy(), data.qvel.copy(), data.ctrl.copy()
        goal = self.q + .01
        with patch.object(DisassemblyAdapter, "_forbidden_contact", return_value=("a", "b")):
            adapter._contact_details = {}
            assert adapter.plan_contact_step(goal) is None
        def simulated_force(trial):
            if trial.data.ctrl[trial._act[0]] > self.q[0] + .008:
                trial._peak_finger_force_n = 76.

        with patch.object(DisassemblyAdapter, "_forbidden_contact", simulated_force):
            np.testing.assert_allclose(adapter.plan_contact_step(goal), self.q + .0075)
        planned = adapter.plan_contact_step(goal)
        np.testing.assert_allclose(planned, goal)
        assert adapter._steps == 0
        assert not adapter._terminal
        for original, current in zip(before, (data.time, data.qpos, data.qvel, data.ctrl)):
            np.testing.assert_array_equal(current, original)
        action = ArmCommand("joint_position", planned, gripper_position=.25,
                            embodiment="disassembly")
        result = adapter.step(RobotAction({"primary": action}))
        assert result.ok
        assert result.diagnostics["peak_finger_force_n"] == 0.
        adapter.cancel()
        assert adapter.plan_contact_step(goal) is None

    def trajectory(self, points):
        return Trajectory(np.asarray(points), .05, self.state.joint_names["primary"],
                          "integration-test", False, self.state, embodiment="disassembly")

    def test_seeded_fixture_and_latch_depth_localization(self):
        import ast
        from pathlib import Path

        from cap_harness.api import CapApi
        from cap_harness.registry import ToolRegistry
        from cap_harness.runtime import ProgramExecutor

        # Execute the example's perception function in the public program
        # runtime without commanding the robot or exposing the evaluator.
        path = Path(__file__).resolve().parents[1] / "examples/disassembly/program.py"
        tree = ast.parse(path.read_text())
        functions = [ast.unparse(node) for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in {"measure_fixture_offset", "measure_latch", "measure_door"}]
        source = "\n".join(["import math", *functions,
                            "views = get_observation().cameras",
                            'result = (measure_fixture_offset(views["fixture"]), '
                            'measure_latch(views["latch"], measure_door(views["sweep"], 0.)))'])
        adapter = DisassemblyAdapter(init_mode="seeded", camera_width=320, camera_height=192)
        self.addCleanup(adapter.close)
        positions = []
        for seed in (115, 517, 115, 1, 3):
            observation = adapter.reset("wrench_pick", seed)
            assert adapter.model.vis.quality.offsamples == 0
            assert np.std(observation.cameras["front"].rgb) > 10
            holder = adapter.data.body("tool_holder").xpos[:2].copy()
            wrench = adapter.data.body("ks_tools_10mm_extension").xpos[:2]
            np.testing.assert_allclose(wrench, holder, atol=1e-8)
            cabinet = adapter.data.body("cabinet").xpos[:2].copy()
            rotation = adapter.data.body("cabinet").xmat.reshape(3, 3)[:2, :2]
            heading = np.arctan2(rotation[1, 0], rotation[0, 0])
            self.assertLessEqual(abs(heading), np.deg2rad(15))
            positions.append(np.r_[holder, cabinet, heading])
            np.testing.assert_allclose(adapter.data.body("door").xpos[:2],
                                       cabinet + rotation @ [.327, -.371], atol=1e-8)
            np.testing.assert_allclose(adapter.data.body("sensor_module").xpos[:2],
                                       cabinet + rotation @ [.323, -.061], atol=1e-8)
            tools = CapApi(adapter).register_tools(ToolRegistry())
            result = ProgramExecutor(tools).execute_program(source)
            self.assertTrue(result.ok, result.error)
            fixture_xy, latch = result.result
            np.testing.assert_allclose(fixture_xy, holder - [1.525, .321], atol=.0005)
            pivot = adapter.data.body("lock_handle").xpos[:2]
            np.testing.assert_allclose(latch[:2], pivot - [.247, .371], atol=.0005)
            self.assertAlmostEqual(latch[3], heading, delta=.0001)
            self.assertLess(latch[2], 1.)
        self.assertLess(positions[0][-1], np.deg2rad(-14.9))
        self.assertGreater(positions[1][-1], np.deg2rad(14.9))
        np.testing.assert_array_equal(positions[0], positions[2])
        self.assertGreater(np.linalg.norm(positions[0] - positions[1]), .01)

    def test_sweep_camera_measures_hinge_relative_to_cabinet(self):
        import ast
        from pathlib import Path

        import mujoco

        from cap_harness.api import CapApi
        from cap_harness.registry import ToolRegistry
        from cap_harness.runtime import ProgramExecutor

        path = Path(__file__).resolve().parents[1] / "examples/disassembly/program.py"
        tree = ast.parse(path.read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == "measure_door")
        adapter = DisassemblyAdapter(init_mode="seeded", camera_width=320, camera_height=192)
        self.addCleanup(adapter.close)
        adapter.reset("door_open", 115)
        matrix = adapter.data.body("cabinet").xmat
        heading = float(np.arctan2(matrix[3], matrix[0]))
        source = "\n".join(["import math", ast.unparse(function),
                            f'result = measure_door(get_observation("sweep").cameras["sweep"], {heading})'])
        executor = ProgramExecutor(CapApi(adapter).register_tools(ToolRegistry()))
        # Synthetic poses only for calibrating the estimator, never for a task run.
        for angle in (-.12, -.28, -.55):
            adapter.data.joint("door_hinge").qpos[0] = angle
            mujoco.mj_forward(adapter.model, adapter.data)
            result = executor.execute_program(source)
            self.assertTrue(result.ok, result.error)
            self.assertAlmostEqual(result.result, angle, delta=.004)
        occluded = executor.execute_program(source.replace('"sweep"', '"fixture"'))
        self.assertFalse(occluded.ok)

    def test_ur20_composed_planning_is_nonmutating(self):
        from cap_harness.api import CapApi
        from cap_harness.contracts import MotionStrategy, Pose
        from cap_harness.disassembly.planner import UR20Planner

        planner = UR20Planner(self.adapter)
        api = CapApi(self.adapter, ik_providers={"ur20": planner},
                     trajectory_planning_providers={"ur20": planner},
                     default_motion_strategy=MotionStrategy(ik_solver="ur20",
                                                            trajectory_planner="ur20"))
        pose = self.state.end_effector_poses["primary"]
        before = self.adapter.data.qpos.copy()
        plan = api.plan_motion(pose)
        self.assertTrue(plan.ok, plan.error)
        self.assertEqual(plan.trajectory.planner, "ur20")
        self.assertEqual(plan.trajectory.dt_s, .05)
        np.testing.assert_allclose(plan.trajectory.joint_positions[-1], self.q, atol=1e-6)
        bad = api.solve_ik(Pose(pose.position, pose.quaternion_wxyz, "unregistered"))
        self.assertEqual(bad.error.code, ErrorCode.INVALID_REQUEST)
        self.assertFalse(api.plan_motion(np.full(6, 99.)).ok)
        np.testing.assert_array_equal(self.adapter.data.qpos, before)

    def test_motion_and_stale_start(self):
        from cap_harness.contracts import ArmCommand, RobotAction
        opened = self.adapter.step(RobotAction({"primary": ArmCommand(
            "joint_position", self.q, gripper_position=.5, embodiment="disassembly")}))
        self.assertTrue(opened.ok, opened.error)
        self.state = self.adapter.get_robot_state()
        self.q = self.state.joint_positions["primary"].copy()
        points = self.q + np.linspace(0, .03, 16)[:, None] * np.array([1, 0, 0, 0, 0, 0])
        result = self.adapter.execute_trajectory(self.trajectory(points))
        self.assertTrue(result.ok, result.error)
        self.assertLessEqual(result.final_errors["primary"], .01)
        stale = self.adapter.execute_trajectory(self.trajectory([self.q]))
        self.assertEqual(stale.error.code, ErrorCode.STALE_PLAN)

    def test_preflight_and_cancellation_do_not_advance(self):
        before = self.adapter.current_time_s
        result = self.adapter.execute_trajectory(self.trajectory([self.q + .2]))
        self.assertEqual(result.error.code, ErrorCode.SAFETY_INTERLOCK)
        self.assertEqual(before, self.adapter.current_time_s)
        self.adapter.cancel()
        result = self.adapter.execute_trajectory(self.trajectory([self.q]))
        self.assertEqual(result.error.code, ErrorCode.CANCELLED)
        self.assertEqual(before, self.adapter.current_time_s)

    def test_forbidden_contact_is_reported(self):
        # Inject a host-side contact record to test classification without
        # deliberately driving the robot into the cabinet.
        m, d = self.adapter.model, self.adapter.data
        finger = m.geom("arm_2fg7_housing").id
        cabinet = m.geom("lock_catch").id
        contact = d.contact[0]
        contact.geom1, contact.geom2, contact.dist = finger, cabinet, -.001
        self.assertIsNotNone(self.adapter._forbidden_contact())


if __name__ == "__main__":
    unittest.main()
