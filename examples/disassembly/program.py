"""Nominal v3 policy for cap-harness run. All positions below are world metres."""
import math


def blend(a, b, u):
    return [x*(1-u) + y*u for x, y in zip(a, b)]


def command(q, opening=.25):
    outcome = step(RobotAction({"primary": ArmCommand(
        "joint_position", q, gripper_position=opening, embodiment="disassembly")}))
    if not outcome.ok or outcome.truncated:
        raise ValueError(str(outcome.error) if outcome.error else "horizon")
    return outcome.observation.robot_state.joint_positions["primary"]


def solve(tip, seed, yaw=0, wrench=False):
    # Convert the fingertip waypoint to the vendor TCP 22.5 mm behind it.
    x, y, z = tip
    if wrench:
        quat = [.5, .5, -.5, -.5]
    else:
        c = math.cos(yaw/2) / math.sqrt(2)
        s = math.sin(yaw/2) / math.sqrt(2)
        quat = [c, s, -c, s]
    pose = Pose([x+.0225*math.cos(yaw), y+.0225*math.sin(yaw), z], quat, "world")
    ik = solve_ik(pose, seed)
    if not ik.ok:
        raise ValueError(str(ik.error))
    return ik.joint_positions


def follow(tip, q, yaw=0):
    goal = solve(tip, q, yaw)
    return command([a + min(.02, max(-.02, b-a)) for a, b in zip(q, goal)])


def unlock():
    q = get_robot_state().joint_positions["primary"]
    for i in range(10):
        command(q)
    state = get_robot_state()
    q = state.joint_positions["primary"]
    goal = solve([.347, .421, 1.28], q)
    plan = plan_motion(goal)
    if not plan.ok:
        raise ValueError(str(plan.error))
    execution = execute_trajectory(plan.trajectory)
    if not execution.ok:
        raise ValueError(str(execution.error))
    q = get_robot_state().joint_positions["primary"]
    for i in range(45):
        q = follow([.347-.085*i/44, .421, 1.28], q)
    for i in range(18):
        angle = math.pi*i/128
        tip = [.262-.045*math.sin(angle), .421, 1.24+.04*math.cos(angle)]
        q = follow(tip, q)
    for end in [[.347, .421, 1.275], [.347, .414, 1.16],
                [.286, .414, 1.16], [.286, .414, 1.28]]:
        # The nominal latch reaches the unlock stop partway through the lift.
        for i in range(60 if end[2] == 1.28 else 70):
            q = follow(blend(tip, end, i/69), q)
        tip = end
    for i in range(40):
        q = follow([.28989+.12*i/39, .42005, 1.24866], q)
    for i in range(20):
        command(q)


def open_door():
    q = get_robot_state().joint_positions["primary"]
    # Handle-relative offsets, tool yaw and sweep about the cabinet hinge.
    corners = [[.15855, .04886, .00381, 0, 0], [.15, .18, 0, 0, 0],
               [-.06, .105, -.17, 1.05, 0], [-.06, -.012, -.17, 1.05, 0],
               [-.06, -.012, -.17, 1.05, -.6], [.03, .16, 0, 1.05, -.6]]
    for index in range(5):
        count = 230 if index == 3 else 75
        for i in range(count):
            x, y, z, yaw, angle = blend(corners[index], corners[index+1], i/(count-1))
            c, s = math.cos(angle), math.sin(angle)
            tip = [.327+c*(x-.08)-s*(y+.742), -.371+s*(x-.08)+c*(y+.742), 1.24+z]
            q = follow(tip, q, yaw+angle)
    for i in range(20):
        command(q)


def measure_fixture_offset(camera):
    # Fixed downward camera, centred on the nominal fixture. Its image axes
    # point along world +X and -Y. Isolate the drive collar by height.
    depth = camera.depth_m
    k = camera.intrinsics
    rows, cols = ((depth > .495) & (depth < .510)).nonzero()
    metres_per_pixel = .502 / k[0, 0]
    diameter = .018 / metres_per_pixel
    area = math.pi * (diameter/2)**2
    if diameter < 6 or not .65*area <= len(rows) <= 1.35*area:
        raise ValueError("Wrench collar missing, occluded or too small")
    if max(max(rows)-min(rows), max(cols)-min(cols)) > 1.3*diameter:
        raise ValueError("Ambiguous collar depth mask")
    dx = (sum(float(v) for v in cols)/len(cols)+.5-k[0, 2])*metres_per_pixel
    dy = (k[1, 2]-sum(float(v) for v in rows)/len(rows)-.5)*metres_per_pixel
    if max(abs(dx), abs(dy)) > .022:
        raise ValueError("Wrench outside calibrated pickup region")
    return float(dx), float(dy)


def pick():
    q = get_robot_state().joint_positions["primary"]
    dx, dy = 0., 0.
    if get_task_context().metadata["init_mode"] == "seeded":
        dx, dy = measure_fixture_offset(get_observation("fixture").cameras["fixture"])
        print("Measured fixture offset (m)", dx, dy)
    start = [1.626+dx, .321+dy, .837]
    goal = solve(start, q, wrench=True)
    for i in range(150):
        command(blend(q, goal, i/149), .25+.6*i/149)
    q = goal
    opening = .85
    for x, z, width, count in [(1.516, .837, .85, 78), (1.516, .837, .285, 28),
                               (1.516, .957, .285, 90), (1.576, .957, .285, 45),
                               (1.576, .957, .285, 20)]:
        end = [x+dx, .321+dy, z]
        for i in range(count):
            u = i/(count-1)
            q = solve(blend(start, end, u), q, wrench=True)
            command(q, opening*(1-u)+width*u)
        start = end
        opening = width


task = get_task_context().task_name
unlock()
if task in ("door_open", "wrench_pick"):
    open_door()
if task == "wrench_pick":
    pick()
