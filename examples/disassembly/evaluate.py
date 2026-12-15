"""Reproduce a seeded evaluation of the public policy, one JSON record per seed."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from cap_harness.api import CapApi
from cap_harness.contracts import MotionStrategy, Observation
from cap_harness.disassembly import DisassemblyAdapter
from cap_harness.disassembly.planner import UR20Planner
from cap_harness.registry import DISASSEMBLY_PUBLIC_TOOL_NAMES, ToolRegistry
from cap_harness.runtime import ProgramExecutor


class EvaluationAdapter(DisassemblyAdapter):
    """Remember milestones even if a later stage invalidates them."""

    def reset(self, task_ref, seed):
        self.unlock_step = self.open_step = None
        return super().reset(task_ref, seed)

    def step(self, action):
        result = super().step(action)
        if result.ok:
            if self.unlock_step is None and self.evaluator.unlock_ticks >= 20:
                self.unlock_step = self._steps
            if self.open_step is None and self.evaluator.open_ticks >= 20:
                self.open_step = self._steps
        return result


class OnDemandAdapter(EvaluationAdapter):
    """Only for program.py, which consumes images exclusively via get_observation.

    Keep camera timestamps intact on intermediate step results. All explicit
    observation requests, joint states, physics and guard checks remain live.
    """
    stepping = False

    def step(self, action):
        self.stepping = True
        try:
            return super().step(action)
        finally:
            self.stepping = False

    def get_observation(self):
        if self.stepping:
            return Observation(self.frames, self.get_robot_state(),
                               self.get_task_context(), self.current_time_s)
        observation = super().get_observation()
        self.frames = observation.cameras
        return observation


def evaluate(seed, source, on_demand, yaw_limit_deg=15.):
    adapter_type = OnDemandAdapter if on_demand else EvaluationAdapter
    adapter = adapter_type(init_mode="seeded", yaw_limit_deg=yaw_limit_deg, camera_width=320, camera_height=192)
    try:
        adapter.reset("wrench_pick", seed)
        planner = UR20Planner(adapter)
        api = CapApi(adapter, ik_providers={"ur20": planner},
                     trajectory_planning_providers={"ur20": planner},
                     default_motion_strategy=MotionStrategy(ik_solver="ur20", trajectory_planner="ur20"),
                     default_camera="front")
        tools = api.register_tools(ToolRegistry(public_extension_allowlist=DISASSEMBLY_PUBLIC_TOOL_NAMES))
        adapter.register_contact_planner(tools)
        execution = ProgramExecutor(tools).execute_program(source)
        data = adapter.data
        orientation = data.body("cabinet").xmat
        return dict(seed=seed, on_demand=on_demand, yaw_limit_deg=yaw_limit_deg,
                    policy_sha256=hashlib.sha256(source.encode()).hexdigest(),
                    unlock_step=adapter.unlock_step, open_step=adapter.open_step,
                    program_ok=execution.ok, task_success=bool(adapter.check_success()),
                    steps=adapter._steps, yaw_deg=math.degrees(math.atan2(orientation[3], orientation[0])),
                    latch_deg=math.degrees(data.joint("lock_turn").qpos[0]),
                    door_rad=float(data.joint("door_hinge").qpos[0]),
                    lift_m=float(adapter.evaluator.wrench.xpos[2] - adapter.evaluator.origin[2]),
                    error=str(execution.error) if execution.error else None,
                    measurements=execution.stdout.splitlines())
    finally:
        adapter.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds", nargs="+", type=int)
    parser.add_argument("--on-demand", action="store_true", help="Render only at reset and explicit observations")
    parser.add_argument("--yaw-limit-deg", type=float, default=15., help="Cabinet yaw half-range (0–15)")
    args = parser.parse_args()
    source = Path(__file__).with_name("program.py").read_text()
    passed = True
    for seed in args.seeds:
        record = evaluate(seed, source, args.on_demand, args.yaw_limit_deg)
        print(json.dumps(record, allow_nan=False), flush=True)
        passed &= record["program_ok"] and record["task_success"]
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
