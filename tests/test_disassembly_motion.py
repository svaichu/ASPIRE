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

    def trajectory(self, points):
        return Trajectory(np.asarray(points), .05, self.state.joint_names["primary"],
                          "integration-test", False, self.state, embodiment="disassembly")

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
