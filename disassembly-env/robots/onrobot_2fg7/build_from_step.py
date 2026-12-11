"""Build the OnRobot 2FG7 MuJoCo model (meshes + 2fg7.xml) from the vendor STEP assembly.

    uv run --with cadquery-ocp --with trimesh --with fast-simplification \
        python robots/onrobot_2fg7/build_from_step.py ["CAD Files/ST-RB-028-0010.STEP"] [--mount outward|inward]

Gripper frame: origin = centre of the tool-flange face, +z = out of the flange toward the fingertips, fingers move
along x. The CAD has the fingers mounted OUTWARD (external grip 35-73 mm); `--mount inward` turns each finger 180 deg
about its carriage (external grip 1-39 mm), as on the real gripper.
Datasheet (OnRobot 2FG7 v2.0): total stroke 38 mm, grip force 20-140 N, speed 16-450 mm/s (relative), 1.1 kg.
"""
import argparse
import pathlib
import tempfile

import numpy as np
import trimesh
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GProp import GProp_GProps
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.StlAPI import StlAPI_Writer

HERE = pathlib.Path(__file__).resolve().parent
STROKE = 0.038                                    # total (both fingers)
GRIP_RANGE = {"outward": (0.035, 0.073), "inward": (0.001, 0.039)}   # external grip width range (datasheet)
MAX_FORCE, MAX_SPEED = 140.0, 0.45                # N, m/s (relative, both fingers)


def solids(path):
    r = STEPControl_Reader(); r.ReadFile(str(path)); r.TransferRoots()
    ex = TopExp_Explorer(r.OneShape(), TopAbs_SOLID)
    while ex.More():
        s = ex.Current(); g = GProp_GProps(); BRepGProp.VolumeProperties_s(s, g)
        BRepMesh_IncrementalMesh(s, 0.2, False, 0.3, True)
        with tempfile.TemporaryDirectory() as td:
            w = StlAPI_Writer(); w.ASCIIMode = False; w.Write(s, td + "/s.stl")
            yield trimesh.load(td + "/s.stl"), g.Mass()
        ex.Next()


def to_gripper_frame(m):
    """CAD (mm, fingers toward -z) -> gripper frame (m, fingers toward +z): rotate 180 deg about x."""
    m = m.copy(); m.vertices = m.vertices * np.array([1, -1, -1]) / 1000.0; m.invert(); return m


def simplify(m, faces):
    return m.simplify_quadric_decimation(face_count=faces) if len(m.faces) > faces else m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", nargs="?", default=str(HERE.parents[1] / "CAD Files" / "ST-RB-028-0010.STEP"))
    ap.add_argument("--mount", choices=("outward", "inward"), default="outward")
    a = ap.parse_args()

    base, fingers = [], {"left": [], "right": []}
    for m, vol in solids(a.step):
        if vol < 50.0:                                   # connector pins (< 0.05 cm3): skip
            continue
        m = to_gripper_frame(m); c = m.bounds.mean(0)
        if c[2] > 0.105 and abs(c[0]) > 0.010:           # finger blade, pad, foot, screws
            fingers["left" if c[0] < 0 else "right"].append(m)
        else:
            base.append(m)
    base = simplify(trimesh.util.concatenate(base), 30000)
    fing = {k: trimesh.util.concatenate(v) for k, v in fingers.items()}

    # finger geometry (right finger, gripper frame): pad = part of the finger below the foot
    R = fing["right"]; v = R.sample(200000) if hasattr(R, "sample") else R.vertices
    pad = v[v[:, 2] > 0.120]; foot = v[(v[:, 2] > 0.105) & (v[:, 2] < 0.118)]
    pad_x = (pad[:, 0].min(), pad[:, 0].max()); pad_y = (pad[:, 1].min(), pad[:, 1].max())
    z_foot, z_tip = foot[:, 2].min(), pad[:, 2].max()
    if a.mount == "inward":                              # rotate each finger 180 deg about its carriage centre
        cx = (foot[:, 0].min() + foot[:, 0].max()) / 2
        for k, s in (("right", 1), ("left", -1)):
            f = fing[k].copy(); f.vertices[:, :2] = np.c_[2 * s * cx - f.vertices[:, 0], -f.vertices[:, 1]]; fing[k] = f
        pad_x = (2 * cx - pad_x[1], 2 * cx - pad_x[0]); pad_y = (-pad_y[1], -pad_y[0])
    grip_face = pad_x[0]                                   # inner pad face (|x|) touches the object in an external grip
    w0, w1 = GRIP_RANGE[a.mount]
    shift = grip_face - w0 / 2                             # move both fingers to the closed position (q = 0)
    fing["right"].vertices[:, 0] -= shift; fing["left"].vertices[:, 0] += shift
    pad_x = (pad_x[0] - shift, pad_x[1] - shift)

    out = HERE / "assets"; out.mkdir(exist_ok=True)
    base.export(out / "2fg7_base.stl")
    for k in fing:
        simplify(fing[k], 6000).export(out / f"2fg7_finger_{k}.stl")

    # collision boxes from the housing bounding boxes (gripper frame)
    hb = base.bounds
    kp = MAX_FORCE / 0.004                                 # full force at 4 mm width error
    damp = MAX_FORCE / MAX_SPEED                           # finger joint damping -> ~450 mm/s relative at full force
    f = lambda *x: " ".join(f"{v:.4f}" for v in x)
    pad_c = ((pad_x[0] + pad_x[1]) / 2, (pad_y[0] + pad_y[1]) / 2, (z_foot + 0.008 + z_tip) / 2)
    pad_h = ((pad_x[1] - pad_x[0]) / 2, (pad_y[1] - pad_y[0]) / 2, (z_tip - z_foot - 0.008) / 2)
    foot_c = ((foot[:, 0].min() + foot[:, 0].max()) / 2 - shift, (foot[:, 1].min() + foot[:, 1].max()) / 2, (z_foot + z_foot + 0.008) / 2)
    foot_h = ((foot[:, 0].max() - foot[:, 0].min()) / 2, (foot[:, 1].max() - foot[:, 1].min()) / 2, 0.004)
    if a.mount == "inward":
        foot_c = (foot_c[0], -foot_c[1], foot_c[2])
    finger = lambda k, s: f"""
      <body name="finger_{k}">
        <joint name="finger_{k}_joint" class="finger" axis="{s} 0 0"/>
        <inertial pos="{f(s * pad_c[0], 0, pad_c[2])}" mass="0.06" diaginertia="2e-5 2e-5 1e-5"/>
        <geom class="visual" mesh="2fg7_finger_{k}" material="2fg7_dark"/>
        <geom name="finger_{k}_foot" class="collision" type="box" pos="{f(s * foot_c[0], foot_c[1], foot_c[2])}" size="{f(*foot_h)}"/>
        <geom name="finger_{k}_pad" class="pad" type="box" pos="{f(s * pad_c[0], pad_c[1], pad_c[2])}" size="{f(*pad_h)}"/>
      </body>"""
    xml = f"""<!-- OnRobot 2FG7 parallel gripper, generated by build_from_step.py from the vendor STEP (fingers mounted {a.mount}).
     Gripper frame: origin = tool-flange face, +z toward the fingertips, fingers move along x.
     Actuator `fingers`: ctrl = distance between the finger pads in metres ({w0:.3f}-{w1:.3f}, external grip range for
     {a.mount} mounting). Force limit {MAX_FORCE:.0f} N, ~{MAX_SPEED*1000:.0f} mm/s. Sites: `tcp` (between the pads), `fingertip` (pad ends). -->
<mujoco model="onrobot_2fg7">
  <compiler angle="radian" meshdir="assets" autolimits="true"/>
  <default>
    <default class="2fg7">
      <joint type="slide" range="0 {STROKE / 2:.4f}" damping="{damp / 2:.1f}" armature="0.01" frictionloss="1" solreflimit="0.004 1" solimplimit="0.98 0.999 0.0005"/>
      <default class="visual"><geom type="mesh" contype="0" conaffinity="0" group="2" density="0" material="2fg7_grey"/></default>
      <default class="collision"><geom group="3" density="0" rgba="0.5 0.5 0.5 0.3"/></default>
      <default class="pad"><geom group="3" density="0" friction="1.2 0.02 0.001" condim="4" priority="1" solref="0.004 1" solimp="0.97 0.995 0.0005" rgba="0.2 0.2 0.2 0.3"/></default>
      <default class="finger"><joint type="slide"/></default>
    </default>
  </default>
  <asset>
    <material name="2fg7_grey" rgba="0.55 0.56 0.58 1"/>
    <material name="2fg7_dark" rgba="0.15 0.15 0.16 1"/>
    <mesh file="2fg7_base.stl"/>
    <mesh file="2fg7_finger_left.stl"/>
    <mesh file="2fg7_finger_right.stl"/>
  </asset>
  <worldbody>
    <body name="base" childclass="2fg7">
      <inertial pos="0 0 0.055" mass="1.0" diaginertia="0.0016 0.0018 0.0012"/>
      <geom class="visual" mesh="2fg7_base"/>
      <geom name="adapter" class="collision" type="cylinder" pos="0 0 0.0066" size="0.0355 0.0066"/>
      <geom name="housing" class="collision" type="box" pos="{f(0, (hb[0][1] + hb[1][1]) / 2, 0.0538)}" size="{f(0.0601, (hb[1][1] - hb[0][1]) / 2, 0.0406)}"/>
      <geom name="finger_plate" class="collision" type="box" pos="0 0 0.1024" size="0.0457 0.0307 0.0092"/>
      <site name="tcp" pos="{f(0, 0, pad_c[2])}" size="0.004" rgba="1 0 0 1" group="4"/>
      <site name="fingertip" pos="{f(0, 0, z_tip)}" size="0.004" rgba="0 0 1 1" group="4"/>{finger("left", -1)}{finger("right", 1)}
    </body>
  </worldbody>
  <equality>
    <joint joint1="finger_right_joint" joint2="finger_left_joint" polycoef="0 1 0 0 0" solref="0.005 1"/>
  </equality>
  <actuator>
    <general name="fingers" joint="finger_left_joint" gear="2" ctrlrange="{w0:.3f} {w1:.3f}" forcerange="-{MAX_FORCE / 2:.0f} {MAX_FORCE / 2:.0f}"
             gainprm="{kp:.0f}" biastype="affine" biasprm="{-kp * w0:.2f} {-kp:.0f} 0"/>
  </actuator>
</mujoco>
"""
    (HERE / "2fg7.xml").write_text(xml)
    print(f"wrote 2fg7.xml + meshes ({a.mount}): pad x {pad_x}, tip z {z_tip:.4f}, base faces {len(base.faces)}")


if __name__ == "__main__":
    main()
