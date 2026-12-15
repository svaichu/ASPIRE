"""Exercise the example's latch decisions without a simulator or native state."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def controller():
    source = Path(__file__).resolve().parents[1] / "examples/disassembly/program.py"
    functions = [node for node in ast.parse(source.read_text()).body
                 if isinstance(node, ast.FunctionDef) and node.name in
                 {"latch_frame", "unlock", "withdraw", "lift_settings", "blend", "cabinet_point"}]
    import math
    state = SimpleNamespace(joint_positions={"primary": [0.] * 6})
    points = []
    namespace = dict(
        math=math,
        get_observation=lambda name: SimpleNamespace(cameras={name: None}),
        measure_door=lambda camera, heading: 0.,
        get_robot_state=lambda: state,
        solve=lambda tip, q, heading: q,
        plan_motion=lambda q: SimpleNamespace(ok=True, trajectory=q),
        execute_trajectory=lambda path: SimpleNamespace(ok=True),
        command=lambda q: q,
        follow=lambda point, q, *pose: points.append(point) or q,
    )
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace)
    return namespace, points


def test_measured_angle_changes_lift(controller):
    policy, points = controller
    offsets = []
    for angle in (29, 35, 43):
        points.clear()
        readings = iter((angle, 84))
        policy["read_progress"] = lambda *args: next(readings)
        policy["unlock"](0, 0, .2, True)
        offsets.append(min(x for x, y, z in points if z == 1.16))
    assert offsets[0] < offsets[1] < offsets[2]


@pytest.mark.parametrize("angles", [(35, 36), (35, 65, 74), (20,)])
def test_stop_on_stall_exhausted_retry_or_missing_engagement(controller, angles):
    policy, _ = controller
    readings = iter(angles)
    policy["read_progress"] = lambda *args: next(readings)
    with pytest.raises(ValueError, match=r"Latch|Lever"):
        policy["unlock"](0, 0, -.15, True)


def test_retry_after_progress(controller):
    policy, _ = controller
    readings = iter((35, 70, 84))
    policy["read_progress"] = lambda *args: next(readings)
    policy["unlock"](0, 0, -.15, True)
    assert list(readings) == []


def test_no_retry_on_guard_stop(controller):
    policy, _ = controller
    calls = []

    def stop(*args):
        calls.append(args)
        raise ValueError("safety_interlock")

    policy["follow"] = stop
    with pytest.raises(ValueError, match="safety_interlock"):
        policy["unlock"](0, 0, .2, True)
    assert len(calls) == 1


@pytest.mark.parametrize("blocked_tick, readings", [(110, [35, 85]), (350, [35, 65, 85])])
def test_blocked_preview_withdraws_before_remeasurement(controller, blocked_tick, readings):
    policy, points = controller
    observations = []

    def follow(point, q, *pose):
        points.append(point)
        return None if len(points) in (blocked_tick, blocked_tick + 1) else q

    def measure(*args):
        observations.append(points[-1])
        return readings[len(observations)-1]

    policy.update(follow=follow, read_progress=measure)
    policy["unlock"](0, 0, .2, True)
    assert len(observations) == len(readings)
    assert observations[-2][:2] == pytest.approx([.41, .425])


def test_no_unchecked_motion_when_withdrawal_is_blocked(controller):
    policy, points = controller

    def follow(point, q, *pose):
        points.append(point)
        return None if len(points) >= 110 else q

    policy["follow"] = follow
    with pytest.raises(ValueError, match="No safe latch withdrawal"):
        policy["unlock"](0, 0, .2, True)
    assert len(points) == 116


def test_frame_correction_preserves_hinge(controller):
    policy, _ = controller
    initial = (.02, -.01, -.05)
    policy["measure_door"] = lambda *args: -.04
    updated = policy["latch_frame"](*initial)
    assert updated[2] == pytest.approx(-.09)
    hinge = [.327, -.371, 1.24]
    transform = policy["cabinet_point"]
    assert transform(hinge, *initial) == pytest.approx(transform(hinge, *updated))
    policy["measure_door"] = lambda *args: -.12
    with pytest.raises(ValueError, match="door swing"):
        policy["latch_frame"](*initial)


def test_blocked_insertion_repositions_once(controller):
    policy, points = controller
    readings = iter([42., 42., 85.])

    def follow(point, q, *pose):
        points.append(point)
        return None if len(points) == 350 else q

    policy.update(follow=follow, read_progress=lambda *args: next(readings))
    policy["unlock"](0, 0, .2, True)
    assert list(readings) == []
    assert any(x == pytest.approx(.286) and z == 1.16 for x, y, z in points)


@pytest.mark.parametrize("heading, expected", [(-.05, (.281, .417)), (-.01, (.285, .408))])
def test_near_zero_lift_clearance(controller, heading, expected):
    policy, points = controller
    readings = iter([35., 85.])
    policy["read_progress"] = lambda *args: next(readings)
    policy["unlock"](0, 0, heading, True)
    assert min((x, y) for x, y, z in points if z == 1.16) == pytest.approx(expected)
