"""Headless checks for the TOMRA scene. Usage: python test_tomra.py"""
import numpy as np, mujoco
import tomra_sim as T

def fmt(x): return np.round(x, 3)

m, d = T.load()
print("nbody", m.nbody, "ngeom", m.ngeom, "nu", m.nu)

# 1) door is blocked by the side latch while locked
T.step(m, d, 3, door=-1.745)
print("locked, try to open door -> %.1f deg (expect ~0)" % np.degrees(d.sensor("door_angle").data[0]))

# 2) unlock + open; the sensor module must stay hanging on the door
m, d = T.load(); T.open_door(m, d)
print("door %.1f deg, module in door frame %s (expect ~[-0.002 0.28 1.167])" %
      (np.degrees(d.sensor("door_angle").data[0]), fmt(T.module_in_door_frame(m, d))))

# 3) pull the door by the handle (force applied to the handle body only)
def pull(angle_deg, secs=3, force=60):
    m, d = T.load(); T.step(m, d, 1.5, lock=np.radians(angle_deg))
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)
    hid = m.body("lock_handle").id
    for _ in range(int(secs / m.opt.timestep)):
        d.xfrc_applied[hid, :3] = [force, 0, 0]; mujoco.mj_step(m, d)
    return np.degrees(d.sensor("door_angle").data[0])
print("pull handle, locked   -> door %.1f deg" % pull(0))
print("pull handle, unlocked -> door %.1f deg" % pull(90))

# 4) sensor module removal: latch + hooks. Without releasing the latch the module cannot be pulled out.
for release in (False, True):
    m, d = T.load(); T.open_door(m, d)
    pos = T.remove_module(m, d, release=release)
    out = pos[0] < -0.08
    print("module removal, latch released=%-5s -> module x in door frame %6.3f  %s" % (release, pos[0], "REMOVED" if out else "held"))
    assert out == release

# 5) printer / bin pull-outs
m, d = T.load(); T.open_door(m, d); T.step(m, d, 3, printer=0.28, bin=0.30)
print("printer %.3f  bin %.3f" % (d.sensor("printer_pos").data[0], d.sensor("bin_pos").data[0]))
