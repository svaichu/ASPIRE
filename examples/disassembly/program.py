"""Saved and seeded v3 policy for cap-harness run. All positions below are world metres."""
import math


def blend(a, b, u):
    return [x*(1-u) + y*u for x, y in zip(a, b)]


def command(q, opening=.25):
    outcome = step(RobotAction({"primary": ArmCommand(
        "joint_position", q, gripper_position=opening, embodiment="disassembly")}))
    if not outcome.ok or outcome.truncated:
        raise ValueError(str(outcome.error) if outcome.error else "horizon")
    return outcome.observation.robot_state.joint_positions["primary"]


def cabinet_point(tip, dx, dy, heading):
    # Rotate around the latch pivot, then apply its measured displacement.
    x, y, z = tip
    c, s = math.cos(heading), math.sin(heading)
    return [.247+dx+c*(x-.247)-s*(y-.371), .371+dy+s*(x-.247)+c*(y-.371), z]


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


def follow(tip, q, dx, dy, heading, yaw=0, preview=False):
    goal = solve(cabinet_point(tip, dx, dy, heading), q, heading+yaw)
    target = [a + min(.02, max(-.02, b-a)) for a, b in zip(q, goal)]
    if preview:
        target = disassembly.plan_contact_step(target)
        if target is None:
            return None
    return command(target)


def measure_latch(camera, approximate_yaw):
    # Back-project the side view and select the outermost face along the
    # cabinet normal. The closest pixel alone can be on a tilted side wall.
    depth = camera.depth_m
    k = camera.intrinsics
    rows, cols = ((depth > .30) & (depth < .55)).nonzero()
    if len(rows) < 20:
        raise ValueError("Latch outside calibrated depth range")
    distance = depth[rows, cols]
    x = (k[0, 2]-cols-.5)*distance/k[0, 0]
    y = .400-distance
    z = (k[1, 2]-rows-.5)*distance/k[1, 1]
    # Restrict the search to the cabinet-relative latch window. The
    # withdrawn gripper can still be visible at the side of the image.
    c, s = math.cos(approximate_yaw), math.sin(approximate_yaw)
    normal = (y+.413)*c-(x+.247)*s
    along = (x+.247)*c+(y+.413)*s
    window = (abs(along-.247) < .055) & (abs(z) < .04) & (abs(normal-.413) < .020)
    if not any(window):
        raise ValueError("Latch not found in cabinet window")
    face = window & (normal > max(normal[window])-.0015)
    x, y, z = x[face], y[face], z[face]
    if len(x) < 20:
        raise ValueError("Latch face missing or occluded")
    # Fit the plane, then rectify perspective before measuring the lever.
    # Exclude bevel and side pixels from the plane fit.
    core = (abs(x-float(sum(x)/len(x))) < .012) & (abs(z) < .012)
    plane_x, plane_y = x[core], y[core]
    if len(plane_x) < 12:
        raise ValueError("Insufficient latch face samples")
    centred = plane_x-float(sum(plane_x)/len(plane_x))
    if float(centred @ centred) < 1e-6:
        raise ValueError("Degenerate latch face")
    slope = float(centred @ (plane_y-float(sum(plane_y)/len(plane_y)))) / float(centred @ centred)
    heading = math.atan(slope)
    c, s = math.cos(heading), math.sin(heading)
    horizontal = x*c+y*s
    u = float((max(horizontal)+min(horizontal))/2)
    v = float(sum(y*c-x*s)/len(y))
    dx = u*c-v*s+.042*s
    dy = u*s+v*c+.042*(1-c)
    if (abs(heading) > .27 or abs(heading-approximate_yaw) > .025
            or abs(dx) > .12 or abs(dy) > .09 or abs(max(z)+min(z)) > .003):
        raise ValueError("Unexpected latch pose")
    # Opposite sides are symmetric in the rectified plane. Recover the
    # long axis from the depth mask, correcting for perspective sampling.
    weights = distance[face]**3
    horizontal = horizontal-u
    xx = float(weights @ (horizontal*horizontal))
    zz = float(weights @ (z*z))
    xz = float(weights @ (horizontal*z))
    angle = .5*math.atan2(2*abs(xz), zz-xx)
    projected = (.4-float(sum(y)/len(y)))
    area = len(x)*projected**3/(k[0, 0]*k[1, 1]*(.4*c-v))
    if not .0022 <= area <= .00265:
        raise ValueError("Unexpected latch face area")
    return dx, dy, math.degrees(angle), heading


def latch_frame(dx, dy, heading):
    # Rotate the latch pivot about the measured door hinge. Keep the original
    # frame for sub-centimetre drift within the overhead edge fit's noise.
    change = measure_door(get_observation("sweep").cameras["sweep"], heading)
    if abs(change) < .008:
        return dx, dy, heading
    if not -.065 <= change <= .008:
        raise ValueError("Unexpected door swing during unlock")
    c, s = math.cos(change), math.sin(change)
    pivot = [.327-.08*c-.742*s, -.371-.08*s+.742*c, 1.24]
    x, y, z = cabinet_point(pivot, dx, dy, heading)
    print("Latch frame correction (rad)", change)
    return x-.247, y-.371, heading+change


def read_progress(dx, dy, heading):
    x, y, angle, yaw = measure_latch(get_observation("latch").cameras["latch"], heading)
    print("Measured latch angle (deg)", angle)
    if math.hypot(x-dx, y-dy) > .005 or abs(heading-yaw) > .01:
        raise ValueError("Unexpected door motion during unlock")
    return angle


def lift_settings(angle, inward, attempt):
    # Move the pickup point outward as the lower end swings away from
    # vertical. Use a bounded second stroke only after observed progress.
    if angle < 25 or angle >= 80:
        raise ValueError("Lever outside calibrated lift range")
    if attempt:
        return .286, .408, 63
    if angle < 32:
        x = .278
    elif angle < 38:
        x = .281
    else:
        x = .285
    return x, .408 if inward else .414, 62


def withdraw(tip, q, dx, dy, heading):
    # Unload the lever before requesting a fresh, unobstructed side view.
    print("Blocked latch stroke, withdrawing for depth measurement")
    clear = [.41, .425, tip[2]]
    for i in range(1, 81):
        point = blend(tip, clear, i/80)
        moved = follow(point, q, dx, dy, heading, 0, True)
        if moved is None:
            for x, y, z in [(.004, .004, 0.), (.006, 0., -.004), (.006, 0., .004),
                            (0., .008, 0.), (-.003, .004, -.004)]:
                alternate = [point[0]+x, point[1]+y, point[2]+z]
                moved = follow(alternate, q, dx, dy, heading, 0, True)
                if moved is not None:
                    break
        if moved is None:
            raise ValueError("No safe latch withdrawal")
        q = moved
    return q, clear


def unlock(dx, dy, heading, seeded):
    # On positive yaw the loaded fingers deflect away from the knob.
    # Start 4 mm farther inward and follow the upper end for longer.
    inward = seeded and heading > 0
    upper_y = .417 if inward else .421
    q = get_robot_state().joint_positions["primary"]
    for i in range(10):
        command(q)
    state = get_robot_state()
    q = state.joint_positions["primary"]
    goal = solve(cabinet_point([.347, upper_y, 1.28], dx, dy, heading), q, heading)
    plan = plan_motion(goal)
    if seeded and not plan.ok:
        # A rotated door can intersect the direct joint interpolation.
        # Move to a checked standoff first and replan from measured joints.
        standoff = solve(cabinet_point([.47, upper_y, 1.28], dx, dy, heading), q, heading)
        approach = plan_motion(standoff)
        if not approach.ok:
            raise ValueError(str(approach.error))
        moved = execute_trajectory(approach.trajectory)
        if not moved.ok:
            raise ValueError(str(moved.error))
        plan = plan_motion(goal)
    if not plan.ok:
        raise ValueError(str(plan.error))
    execution = execute_trajectory(plan.trajectory)
    if not execution.ok:
        raise ValueError(str(execution.error))
    q = get_robot_state().joint_positions["primary"]
    # Smaller advances on the first push reduce sensitivity to contact
    # timing when the cabinet moves. Preserve the saved-scene trajectory.
    samples = 2 if seeded else 1
    arc_count = 31 if inward else 22
    push = [[.347-.085*i/(45*samples-1), upper_y, 1.28] for i in range(45*samples)]
    for i in range(arc_count if seeded else 18):
        angle = math.pi*i/(128*samples)
        push.append([.262-.045*math.sin(angle), upper_y, 1.24+.04*math.cos(angle)])
    clear = [.347, upper_y, 1.275]
    push.extend([blend(push[-1], clear, i/69) for i in range(70)])
    for i, tip in enumerate(push):
        moved = follow(tip, q, dx, dy, heading, 0, seeded and i >= 55)
        if moved is None:
            q, tip = withdraw(tip, q, dx, dy, heading)
            break
        q = moved
    angle = read_progress(dx, dy, heading) if seeded else 0.
    for attempt in range(2 if seeded else 1):
        if seeded:
            lift_x, lift_y, ticks = lift_settings(angle, inward, attempt)
            if -.085 < heading <= -.02 and not attempt:
                lift_x, lift_y = .281, .417
            if -.02 < heading <= 0 and not attempt:
                lift_x, lift_y = .285, .408
        else:
            lift_x, lift_y, ticks = .286, .414, 60
        stroke = []
        for end, count in [([.347, lift_y, 1.16], 70), ([lift_x, lift_y, 1.16], 70),
                           ([lift_x, lift_y, 1.28], ticks)]:
            stroke.extend([blend(tip, end, i/69) for i in range(count)])
            tip = end
        stroke.extend([[.28989+.12*i/39, .42005, 1.24866] for i in range(40)])
        blocked = False
        for tip in stroke:
            moved = follow(tip, q, dx, dy, heading, 0, seeded)
            if moved is None:
                blocked = True
                q, tip = withdraw(tip, q, dx, dy, heading)
                break
            q = moved
        for i in range(20):
            command(q)
        if not seeded:
            return
        dx, dy, heading = latch_frame(dx, dy, heading)
        measured = read_progress(dx, dy, heading)
        if measured >= 80:
            return
        # A blocked insertion can leave the lever unchanged. Only retry
        # from a visibly engaged pose with a different pickup point.
        reposition = blocked and 38 <= measured < 50 and abs(measured-angle) < 1.
        if (measured < angle+3 and not reposition) or attempt:
            raise ValueError("Latch did not reach unlock after lift")
        angle = measured


def measure_door(camera, heading):
    # The hinge-side strip of the upper door edge is 672 mm below the
    # overhead camera. Exclude both bezels and fit its projected line.
    depth = camera.depth_m
    mid = int(camera.intrinsics[1, 2])
    half = int(mid*.31)
    mid += int(mid*.27)
    rows, cols = (abs(depth[mid-half:mid+half]-.672) < .001).nonzero()
    if len(rows) < 2*half or max(rows)-min(rows) < 1.8*half:
        raise ValueError("Door edge not visible")
    x = cols-float(sum(cols)/len(cols))
    y = rows-float(sum(rows)/len(rows))
    slope = float(x @ y)/float(y @ y)
    residual = x-y*slope
    if math.sqrt(float(residual @ residual)/len(rows)) > .035*mid:
        raise ValueError("Ambiguous door edge")
    return math.atan(slope)-heading


def open_door(dx, dy, heading, seeded):
    q = get_robot_state().joint_positions["primary"]
    # Handle-relative offsets, tool yaw and sweep about the cabinet hinge.
    corners = [[.15855, .04886, .00381, 0, 0], [.15, .18, 0, 0, 0],
               [-.06, .105, -.17, 1.05, 0], [-.06, -.012, -.17, 1.05, 0],
               [-.06, -.012, -.17, 1.05, -.6], [.03, .16, 0, 1.05, -.6]]
    if heading > .085:
        # Delay the wrist turn until insertion and hook lower on the bezel.
        # This keeps the wrist closer to the base at large positive yaw.
        corners[2:] = [[-.06, .075, -.28, .60, 0], [-.06, -.012, -.28, .86, 0],
                       [-.06, -.012, -.28, .86, -.6], [.03, .16, 0, .86, -.6]]
    sweep = 0.
    for index in range(5):
        count = 230 if index == 3 else 75
        for i in range(count):
            x, y, z, yaw, angle = blend(corners[index], corners[index+1], i/(count-1))
            if seeded and index == 3:
                if i and i % 46 == 0:
                    actual = measure_door(get_observation("sweep").cameras["sweep"], heading)
                    if abs(actual-sweep) > .055:
                        raise ValueError("Door lost contact or stalled")
                    # Maintain a small angular lead over the moving panel.
                    sweep += max(-.005, min(.005, actual-.015-sweep))
                sweep = max(-.62, sweep-.6/230)
                angle = sweep
            elif seeded and index == 4:
                angle = sweep
            c, s = math.cos(angle), math.sin(angle)
            tip = [.327+c*(x-.08)-s*(y+.742), -.371+s*(x-.08)+c*(y+.742), 1.24+z]
            q = follow(tip, q, dx, dy, heading, yaw+angle)
    for i in range(20):
        command(q)
    if seeded:
        released = measure_door(get_observation("sweep").cameras["sweep"], heading)
        print("Released door angle (rad)", released)
        if released > -.50:
            raise ValueError("Open door not confirmed after release")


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
seeded = get_task_context().metadata["init_mode"] == "seeded"
dx, dy, heading = 0., 0., 0.
if seeded:
    views = get_observation().cameras
    dx, dy, angle, heading = measure_latch(views["latch"], measure_door(views["sweep"], 0.))
    if angle > 5:
        raise ValueError("Expected a closed latch")
    print("Latch displacement (m) and cabinet yaw (rad)", dx, dy, heading)
unlock(dx, dy, heading, seeded)
if task in ("door_open", "wrench_pick"):
    open_door(dx, dy, heading, seeded)
if task == "wrench_pick":
    pick()
