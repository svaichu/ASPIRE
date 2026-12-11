"""TOMRA scene -> three mjlab entities (machine, sensor module, robot) + the IK 'ready' pose.

The scene XML in scenes/ is never modified. It is read with MjSpec and cut into entities:

  machine  fixed base  cabinet, printer, bin, door (+ lock_turn / latch_slide). World floor/wall/lights/cameras are
                       dropped (mjlab's terrain and viewer own those). The door/lock actuators are removed: the robot
                       has to do the work. Sites `latch_push` / `latch_grasp` are added on the latch handle.
  module   free base   the sensor module hanging on the door.
  robot    fixed base  pedestal + UR20 + OnRobot 2FG7 (arm names are un-prefixed: `shoulder_pan_joint`, `2fg7_tcp`, ...).
                       Its pose in the env comes from `RobotCfg.base_pos` (init_state.pos), not from the XML.

Each env is a separate MuJoCo world, so no per-env pedestal editing is needed: the base pose noise is a reset event.
"""
from __future__ import annotations

import functools
import math
import pathlib
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import mujoco
import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
SCENE_XML = REPO / "scenes" / "tomra_pfand_machine.xml"
ARM_XML = REPO / "robots" / "universal_robots_ur20" / "ur20_2fg7.xml"

UR_JOINTS = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
FINGER_JOINTS = ("2fg7_finger_left_joint", "2fg7_finger_right_joint")
TCP_SITE = "2fg7_tcp"
FINGER_BODIES = ("2fg7_finger_left", "2fg7_finger_right")
FINGER_PADS = ("2fg7_finger_left_pad", "2fg7_finger_right_pad")
# every link of the arm + gripper housing, i.e. everything that must not touch the machine (fingers excluded)
ARM_BODIES = ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link", "2fg7_base")
GRIPPER_OPEN_Q = 0.019                  # finger joint range: 0 (closed, width 0.035 m) .. 0.019 (open, width 0.073 m)

# machine actuators that would otherwise do the robot's job
_PASSIVE_ACTUATORS = ("door_act", "lock_act")
_NON_MACHINE_BODIES = ("sensor_module", "robot_pedestal")


@dataclass
class SceneParams:
    """Placement / geometry shared by the entity specs, the IK and the MDP terms."""
    # From the scene's placement (1.25 m in front of the door) the UR20 reaches the latch only fully stretched, so the
    # task moves the pedestal to the machine's front-right, clear of the door's swing (see README).
    robot_base_pos: tuple[float, float, float] = (1.587, -0.104, 0.34)   # pedestal centre, as in the scene XML
    robot_yaw_deg: float = -91.07                                           # UR base frame yaw (see scenes/generate_tomra.py)
    # point on the latch handle to push: +x face of the upper end of the T-grip (handle body frame)
    push_point: tuple[float, float, float] = (0.0175, 0.022, 0.035)
    # where to grasp the handle to pull the door (door-open variant): centre of the T-grip, handle body frame
    grasp_point: tuple[float, float, float] = (0.0, 0.03, 0.0)
    # The 2FG7 housing is 120 x 101 mm, so a straight-on (-x) approach collides with the door bezel: the gripper comes
    # in from the side (+y, tool axis -y) with the fingers opening along world x and pushes with the side of a finger.
    approach_axis: tuple[float, float, float] = (0.0, -1.0, 0.0)    # desired TCP z axis (world)
    finger_axis: tuple[float, float, float] = (1.0, 0.0, 0.0)       # desired TCP x axis = finger opening direction
    ready_offset: tuple[float, float, float] = (0.08, 0.015, 0.03)  # reset pose: TCP offset from the push point (world)


PARAMS = SceneParams()


# ---------------------------------------------------------------- entity specs
def _scene_xml_without(*body_names: str) -> str:
    """Scene XML text without the world floor/wall/lights/cameras, the arm model and the given top-level bodies."""
    root = ET.parse(SCENE_XML).getroot()
    world = root.find("worldbody")
    for child in list(world):
        if child.tag in ("light", "camera") or (child.tag == "geom" and child.get("name") in ("floor", "lab_wall")):
            world.remove(child)
        elif child.tag == "body" and child.get("name") in body_names:
            world.remove(child)
    asset = root.find("asset")
    for el in list(asset):
        if el.tag == "model":                       # the arm lives in the robot entity
            asset.remove(el)
    for tag in ("visual", "keyframe", "sensor"):    # mjlab provides visuals; keyframes are replaced by init_state
        el = root.find(tag)
        if el is not None:
            root.remove(el)
    return ET.tostring(root, encoding="unicode")


def machine_spec(p: SceneParams = PARAMS) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_string(_scene_xml_without(*_NON_MACHINE_BODIES))
    for name in _PASSIVE_ACTUATORS:
        spec.delete(spec.actuator(name))
    handle = spec.body("lock_handle")
    handle.add_site(name="latch_push", pos=p.push_point, size=[0.006, 0, 0], rgba=[0, 1, 0, 1])
    handle.add_site(name="latch_grasp", pos=p.grasp_point, size=[0.006, 0, 0], rgba=[0, 0, 1, 1])
    return spec


def module_spec() -> mujoco.MjSpec:
    """The sensor module as its own entity: only its body is kept (its freejoint makes it a floating-base entity)."""
    root = ET.parse(SCENE_XML).getroot()
    module = next(b for b in root.find("worldbody").findall("body") if b.get("name") == "sensor_module")
    new = ET.Element("mujoco")
    ET.SubElement(new, "compiler", angle="degree", autolimits="true")
    default = root.find("default")
    new.append(default)
    asset = ET.SubElement(new, "asset")
    for el in root.find("asset"):
        if el.tag == "material" and el.get("texture") is None:
            asset.append(el)
    world = ET.SubElement(new, "worldbody")
    module.set("pos", "0 0 0")                      # placed through init_state.pos instead
    world.append(module)
    return mujoco.MjSpec.from_string(ET.tostring(new, encoding="unicode"))


MODULE_POS = (0.3230, -0.0910, 1.4700)              # sensor_module pos in the scene XML


def robot_spec() -> mujoco.MjSpec:
    """Pedestal + UR20 + 2FG7. Root body = pedestal; its world pose is set by init_state.pos."""
    spec = mujoco.MjSpec()
    ped = spec.worldbody.add_body(name="robot_pedestal")
    ped.add_geom(name="pedestal", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.25, 0.25, PARAMS.robot_base_pos[2]], rgba=[0.38, 0.39, 0.41, 1])
    yaw = math.radians(PARAMS.robot_yaw_deg)
    frame = ped.add_frame(pos=[0, 0, PARAMS.robot_base_pos[2]], quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    arm = mujoco.MjSpec.from_file(str(ARM_XML))
    for k in list(arm.keys):
        arm.delete(k)
    for a in list(arm.actuators):                   # replaced by mjlab actuators (see env_cfg)
        arm.delete(a)
    spec.attach(child=arm, prefix="", frame=frame)
    return spec


# ---------------------------------------------------------------- IK / ready pose (plain MuJoCo, CPU, cached)
def _full_model(p: SceneParams) -> mujoco.MjModel:
    """Original scene with the pedestal moved to p.robot_base_pos (used only for IK + collision check)."""
    spec = mujoco.MjSpec.from_file(str(SCENE_XML))
    spec.body("robot_pedestal").pos = p.robot_base_pos
    handle = spec.body("lock_handle")
    handle.add_site(name="latch_push", pos=p.push_point, size=[0.006, 0, 0])
    return spec.compile()


def solve_ik(m, d, site, qadr, dadr, target_pos, z_axis, jnt_range, iters=500, damping=0.05, tol=1e-3, x_axis=None):
    """Damped least squares on site position + site z-axis direction (+ site x-axis direction if given).
    Modifies d in place; returns (q, converged)."""
    z_axis = np.asarray(z_axis, float) / np.linalg.norm(z_axis)
    x_axis = None if x_axis is None else np.asarray(x_axis, float) / np.linalg.norm(x_axis)
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(iters):
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        R = d.site_xmat[site].reshape(3, 3)
        e_p = target_pos - d.site_xpos[site]
        e_r = np.cross(R[:, 2], z_axis) + (0 if x_axis is None else np.cross(R[:, 0], x_axis))
        if np.linalg.norm(e_p) < tol and np.linalg.norm(e_r) < 1e-2:
            return d.qpos[qadr].copy(), True
        mujoco.mj_jacSite(m, d, jp, jr, site)
        J = np.r_[jp[:, dadr], 0.5 * jr[:, dadr]]
        dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), np.r_[e_p, 0.5 * e_r])
        d.qpos[qadr] = np.clip(d.qpos[qadr] + np.clip(dq, -0.2, 0.2), jnt_range[:, 0], jnt_range[:, 1])
    return d.qpos[qadr].copy(), False


@functools.lru_cache(maxsize=None)
def ready_qpos(p: SceneParams = PARAMS) -> tuple[float, ...]:
    """Arm joint angles with the TCP at p.ready_offset from the push point, approach/finger axes as in `p`; the
    collision-free IK solution (over several seeds) closest to the scene's home pose."""
    m = _full_model(p)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("closed_locked").id)
    mujoco.mj_forward(m, d)
    jids = [m.joint("arm_" + j).id for j in UR_JOINTS]
    qadr = np.array([m.jnt_qposadr[j] for j in jids]); dadr = np.array([m.jnt_dofadr[j] for j in jids])
    jr = m.jnt_range[jids].copy()
    tool, push = m.site("arm_" + TCP_SITE).id, m.site("latch_push").id
    robot_bodies = {b for b in range(m.nbody) if m.body(b).name.startswith("arm_")}
    robot_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in robot_bodies and m.geom_contype[g] | m.geom_conaffinity[g]}
    target = d.site_xpos[push] + np.array(p.ready_offset)
    q_home = d.qpos[qadr].copy()
    q0 = d.qpos.copy()
    best, best_cost = None, np.inf
    for pan in np.linspace(-np.pi, np.pi, 9):
        for elbow in (1.0, 1.57, 2.2, -1.57):
            d.qpos[:] = q0
            d.qpos[qadr] = q_home + np.array([pan, 0, 0, 0, 0, 0]); d.qpos[qadr[2]] = elbow
            q, ok = solve_ik(m, d, tool, qadr, dadr, target, p.approach_axis, jr, x_axis=p.finger_axis)
            if not ok:
                continue
            mujoco.mj_forward(m, d)
            if any({c.geom1, c.geom2} & robot_geoms and not {c.geom1, c.geom2} <= robot_geoms for c in d.contact[:d.ncon]):
                continue
            cost = np.linalg.norm(q - q_home)
            if cost < best_cost:
                best, best_cost = q, cost
    if best is None:
        raise RuntimeError("no collision-free IK solution for the ready pose: is the latch in reach of robot_base_pos?")
    return tuple(float(x) for x in best)


if __name__ == "__main__":
    import time
    t = time.time()
    print("ready_qpos (deg):", np.degrees(ready_qpos()).round(1), f"[{time.time() - t:.1f}s]")
    for name, fn in (("machine", machine_spec), ("module", module_spec), ("robot", robot_spec)):
        m = fn().compile()
        print(f"{name}: nbody={m.nbody} njnt={m.njnt} ngeom={m.ngeom} nu={m.nu}")
