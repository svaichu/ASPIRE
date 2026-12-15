"""Disassembly CLI, host witnesses, and opt-in native provider checks."""
from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.cli import build_parser
from cap_harness.disassembly.evaluator import StageEvaluator
from cap_harness.disassembly.registry import DisassemblyTaskRegistry


@pytest.mark.parametrize("suite", ["latch_unlock", "door_open", "wrench_pick"])
def test_run_disassembly(suite):
    args = build_parser().parse_args([
        "run", "--benchmark", "disassembly", "--suite", suite, "--task-id", "0",
        "--program", "examples/disassembly/program.py", "--init-mode", "seeded", "--yaw-limit-deg", "7.5",
    ])
    task = DisassemblyTaskRegistry().resolve(args.suite, args.task_id)
    assert task.task_name == suite
    assert task.horizon >= 1433
    assert args.program.is_file()
    assert args.yaw_limit_deg == 7.5


@pytest.fixture
def scene():
    names = ["world", "arm_2fg7_finger_left", "arm_2fg7_finger_right",
             "ks_tools_10mm_extension", "tool_holder"]
    bodies = {n: SimpleNamespace(id=i, name=n, xpos=np.zeros(3)) for i, n in enumerate(names)}
    model = SimpleNamespace(
        nbody=len(names), geom_bodyid=np.arange(len(names)),
        body=lambda key: bodies[names[key] if isinstance(key, int) else key],
        equality=lambda name: SimpleNamespace(id=int(name == "wrench_ideal_grasp")),
    )
    joints = {"lock_turn": SimpleNamespace(qpos=[0.]), "door_hinge": SimpleNamespace(qpos=[0.])}
    tip = SimpleNamespace(xpos=np.zeros(3))
    data = SimpleNamespace(body=bodies.get, site=lambda name: tip, joint=joints.get,
                           eq_active=[True, False], contact=[])
    bodies[names[3]].xpos[2] = .198
    return model, data


def advance(evaluator, count):
    for _ in range(count):
        evaluator.update()


def test_witness_requires_order_clearance_retreat_and_support(scene):
    model, data = scene
    evaluator = StageEvaluator(model, data, "wrench_pick")
    tip = data.site("arm_2fg7_fingertip").xpos
    data.joint("lock_turn").qpos[0] = 1.45
    evaluator.update()
    tip[0] += .10
    advance(evaluator, 20)
    data.joint("door_hinge").qpos[0] = -.6
    advance(evaluator, 20)
    assert not evaluator.success
    data.contact = [SimpleNamespace(geom=[1, 3]), SimpleNamespace(geom=[2, 3])]
    wrench = data.body("ks_tools_10mm_extension").xpos
    wrench[2] += .11
    advance(evaluator, 20)
    assert not evaluator.success
    tip[0] += .06
    wrench[0] += .06
    advance(evaluator, 19)
    assert not evaluator.success
    evaluator.update()
    assert evaluator.success
    data.contact = []
    evaluator.update()
    assert not evaluator.success


def test_unlock_requires_withdrawal_and_continuous_hold(scene):
    model, data = scene
    evaluator = StageEvaluator(model, data, "latch_unlock")
    data.joint("lock_turn").qpos[0] = 1.45
    advance(evaluator, 40)
    assert not evaluator.success
    data.site("arm_2fg7_fingertip").xpos[0] += .1
    advance(evaluator, 19)
    assert not evaluator.success
    evaluator.update()
    assert evaluator.success
    data.eq_active[0] = False
    evaluator.update()
    assert not evaluator.success


@pytest.mark.parametrize("limit", [-1, 15.1, float("nan"), float("inf")])
def test_invalid_yaw_limits(limit):
    from cap_harness.disassembly import DisassemblyAdapter

    with pytest.raises(ValueError, match="yaw_limit_deg"):
        DisassemblyAdapter(init_mode="seeded", yaw_limit_deg=limit)
