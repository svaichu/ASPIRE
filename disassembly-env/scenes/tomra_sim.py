"""Helpers to drive the TOMRA scene: open the door, release the sensor-module latch, pull the module out."""
import pathlib, mujoco, numpy as np

XML = pathlib.Path(__file__).with_name("tomra_pfand_machine.xml")
# ctrl order: door, lock, printer, bin, latch (rad, rad, m, m, m), arm (UR20) joints 5-10 (rad), 2FG7 finger opening 11 (m, 0.035-0.073)
CTRL = dict(door=0, lock=1, printer=2, bin=3, latch=4, gripper=11)

def load():
    m = mujoco.MjModel.from_xml_path(str(XML)); d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("closed_locked").id)
    return m, d

def step(m, d, secs, **ctrl):
    for k, v in ctrl.items(): d.ctrl[CTRL[k]] = v
    for _ in range(int(secs / m.opt.timestep)): mujoco.mj_step(m, d)

def open_door(m, d, angle=-1.745, secs=3.0):
    """Unlock, then swing the door open with a smooth ramp (a violent swing would throw the module off its hooks)."""
    step(m, d, 1.5, lock=np.radians(90))
    n = int(secs / m.opt.timestep)
    for i in range(n):
        d.ctrl[CTRL["door"]] = angle * (0.5 - 0.5 * np.cos(np.pi * (i + 1) / n)); mujoco.mj_step(m, d)
    step(m, d, 1.5, door=angle)

def module_in_door_frame(m, d):
    """Module position expressed in the door frame (x = out of the door's inner face normal direction)."""
    R = d.xmat[m.body("door").id].reshape(3, 3); o = d.xpos[m.body("door").id]
    return R.T @ (d.xpos[m.body("sensor_module").id] - o)

def remove_module(m, d, release=True, lift_h=0.035, pull_h=0.12, max_force=20.0):
    """Scripted removal of the sensor module (door must be open): 1) pull the latch down, 2) lift the module ~3 cm so its hooks clear the
    retaining lips, 3) pull it straight out (-x) while holding its height (a stand-in for a gripper). With release=False the latch stays engaged and the module cannot be pulled out.
    Forces are applied to the module body (a stand-in for a gripper). Returns the module position in the door frame."""
    mid = m.body("sensor_module").id; door = m.body("door").id
    mass = m.body_mass[mid]; g = abs(m.opt.gravity[2])
    if release: step(m, d, 1.0, latch=0.06)
    x0 = module_in_door_frame(m, d)
    def drive(axis, target, kp=400.0, kd=80.0, secs=3.0, z_hold=None):
        for _ in range(int(secs / m.opt.timestep)):
            R = d.xmat[door].reshape(3, 3); u = R[:, 0] if axis == "x" else R[:, 2]
            p = module_in_door_frame(m, d)
            err = (target - (p[0] if axis == "x" else p[2]))
            v = d.cvel[mid][3:] @ u
            f = float(np.clip(kp * err - kd * v, -max_force, max_force)) if axis == "x" else kp * err - kd * v
            fz = kp * (z_hold - p[2]) - kd * (d.cvel[mid][3:] @ R[:, 2]) if axis == "x" else 0.0   # hold height while pulling
            d.xfrc_applied[mid, :3] = mass * g * np.array([0, 0, 1.0]) + f * u + (fz * R[:, 2] if axis == "x" else 0)
            mujoco.mj_step(m, d)
    drive("z", x0[2] + lift_h, secs=1.5)
    x_hold = x0[2] + lift_h
    drive("x", x0[0] - pull_h, secs=3.0, z_hold=x_hold)
    d.xfrc_applied[:] = 0
    return module_in_door_frame(m, d)

def pull_module(m, d, secs=4.0, force=15.0, lift=0.0):
    """Pull the module by applying a force to it along the door's -x (into the machine) direction."""
    R = d.xmat[m.body("door").id].reshape(3, 3); mid = m.body("sensor_module").id
    for _ in range(int(secs / m.opt.timestep)):
        d.xfrc_applied[mid, :3] = -force * R[:, 0] + np.array([0, 0, lift]); mujoco.mj_step(m, d)
    d.xfrc_applied[:] = 0
