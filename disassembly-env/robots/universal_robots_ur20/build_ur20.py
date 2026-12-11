"""Build a MuJoCo model of the Universal Robots UR20 from the official ROS 2 description package
(https://github.com/UniversalRobots/Universal_Robots_ROS2_Description; MuJoCo Menagerie has no UR20).

    git clone --depth 1 https://github.com/UniversalRobots/Universal_Robots_ROS2_Description /tmp/ur_description
    uv run --with trimesh --with pycollada --with pyyaml --with pillow --with scipy \
        python robots/universal_robots_ur20/build_ur20.py /tmp/ur_description

Writes ur20.xml + assets/ next to this script. The model follows the Menagerie UR5e/UR10e layout: bodies base,
shoulder_link ... wrist_3_link, joints *_joint, actuators shoulder_pan ... wrist_3 (position servos), site
`attachment_site` on the tool flange (= ROS `tool0`: z out of the flange), keyframe `home`. Joint zero and sign
conventions match the real robot (same as the ROS description).

Sources inside the ROS package: config/ur20/default_kinematics.yaml (factory kinematics), physical_parameters.yaml
(masses, CoMs, inertia tensors), joint_limits.yaml (position/effort limits), visual_parameters.yaml (mesh offsets),
meshes/ur20 (visual .dae -> textured .obj, collision .stl -> convex hulls).
"""
import math
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import trimesh
import yaml

HERE = pathlib.Path(__file__).resolve().parent
LINKS = ["base", "shoulder", "upper_arm", "forearm", "wrist_1", "wrist_2", "wrist_3"]
MESH = dict(base="base", shoulder="shoulder", upper_arm="upperarm", forearm="forearm", wrist_1="wrist1",
            wrist_2="wrist2", wrist_3="wrist3")
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
# position servos (with gravity compensation on the links, as the UR controller does). kp/kv per joint group.
GAINS = dict(shoulder_pan=(10000, 1000), shoulder_lift=(10000, 1000), elbow=(8000, 800),
             wrist_1=(3000, 300), wrist_2=(3000, 300), wrist_3=(3000, 300))
ARMATURE = dict(shoulder_pan=0.3, shoulder_lift=0.3, elbow=0.2, wrist_1=0.1, wrist_2=0.1, wrist_3=0.1)


def load_yaml(p):
    class L(yaml.SafeLoader):
        pass
    L.add_constructor("!degrees", lambda l, n: math.radians(float(l.construct_scalar(n))))
    return yaml.load(open(p), Loader=L)


def rpy2quat(r, p, y):
    """URDF fixed-axis roll-pitch-yaw -> MuJoCo quaternion (w x y z)."""
    cr, sr, cp, sp, cy, sy = math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2), math.cos(y / 2), math.sin(y / 2)
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


def rpy2mat(r, p, y):
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


f = lambda v: " ".join(f"{x:.6g}" for x in v)


def main(src):
    src = pathlib.Path(src)
    cfg = src / "config" / "ur20"
    kin = load_yaml(cfg / "default_kinematics.yaml")["kinematics"]
    phys = load_yaml(cfg / "physical_parameters.yaml")["inertia_parameters"]
    lim = load_yaml(cfg / "joint_limits.yaml")["joint_limits"]
    vis = load_yaml(cfg / "visual_parameters.yaml")["mesh_files"]

    out = HERE / "assets"; out.mkdir(exist_ok=True)
    shutil.copy(src / "meshes" / "ur20" / "visual" / "UR20_DIFF_8bit_2K.png", out / "ur20_texture.png")
    for link in LINKS:
        name = MESH[link]
        s = trimesh.load(src / "meshes" / "ur20" / "visual" / f"{name}.dae", force="scene")
        m = s.to_mesh()
        uv = m.visual.uv
        m.visual = trimesh.visual.TextureVisuals(uv=uv)            # drop the material: MuJoCo assigns the texture
        obj = m.export(file_type="obj", include_normals=True, include_texture=True, mtl_name=f"{name}.mtl")
        obj = obj[0] if isinstance(obj, tuple) else obj                 # (text, {mtl/png files}) in newer trimesh
        lines = [l for l in obj.splitlines() if not l.startswith(("mtllib", "usemtl"))]
        (out / f"{name}.obj").write_text("\n".join(lines) + "\n")
        shutil.copy(src / "meshes" / "ur20" / "collision" / f"{name}.stl", out / f"{name}_collision.stl")
    shutil.copy(src / "meshes" / "ur20" / "LICENSE.txt", HERE / "LICENSE_meshes.txt")
    shutil.copy(src / "LICENSE", HERE / "LICENSE_ur_description.txt")
    try:
        sha = subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        sha = "unknown"
    (HERE / "SOURCE_COMMIT").write_text(f"https://github.com/UniversalRobots/Universal_Robots_ROS2_Description {sha}\n")

    def geoms(link, ind):
        o = vis[link]["mesh_offset"]
        pq = f'pos="{f([o["x"], o["y"], o["z"]])}" quat="{f(rpy2quat(o["roll"], o["pitch"], o["yaw"]))}"'
        return (f'{ind}<geom class="visual" mesh="{MESH[link]}" {pq}/>\n'
                f'{ind}<geom class="collision" mesh="{MESH[link]}_collision" {pq}/>\n')

    def inertial(link, ind):
        if link == "base":                                  # cylinder (as in the ROS description)
            m, r, h = phys["base_mass"], phys["links"]["base"]["radius"], phys["links"]["base"]["length"]
            ixx = m * (3 * r * r + h * h) / 12
            return f'{ind}<inertial pos="0 0 0" mass="{m}" diaginertia="{f([ixx, ixx, m * r * r / 2])}"/>\n'
        t, rot, c = phys["tensor"][link], phys["rotation"][link], phys["center_of_mass"][f"{link}_cog"]
        I = np.array([[t["ixx"], t["ixy"], t["ixz"]], [t["ixy"], t["iyy"], t["iyz"]], [t["ixz"], t["iyz"], t["izz"]]])
        R = rpy2mat(rot["roll"], rot["pitch"], rot["yaw"])
        Ib = R @ I @ R.T                                     # tensor is given in the rotated CoM frame
        full = [Ib[0, 0], Ib[1, 1], Ib[2, 2], Ib[0, 1], Ib[0, 2], Ib[1, 2]]
        return (f'{ind}<inertial pos="{f([c["x"], c["y"], c["z"]])}" mass="{phys[f"{link}_mass"]}" '
                f'fullinertia="{f(full)}"/>\n')

    body_kin = dict(shoulder="shoulder", upper_arm="upper_arm", forearm="forearm", wrist_1="wrist_1",
                    wrist_2="wrist_2", wrist_3="wrist_3")
    xml_bodies = ""
    ind = "    "
    # body "base" = ROS base_link_inertia = UR controller "Base" frame. This is the frame Menagerie's UR models are
    # mounted by (their base quat="0 0 0 -1" and joint frames differ, but the world pose of the robot is the same).
    xml_bodies += f'{ind}<body name="base" childclass="ur20">\n' + inertial("base", ind + "  ") + geoms("base", ind + "  ")
    closes = [f"{ind}</body>\n"]
    for k, (link, joint) in enumerate(zip(LINKS[1:], JOINTS)):
        ind = "    " + "  " * (k + 1)
        kk = kin[body_kin[link]]
        jl = lim[f"{joint}_joint"]
        xml_bodies += (f'{ind}<body name="{link}_link" pos="{f([kk["x"], kk["y"], kk["z"]])}" '
                       f'quat="{f(rpy2quat(kk["roll"], kk["pitch"], kk["yaw"]))}" gravcomp="1">\n')
        xml_bodies += inertial(link, ind + "  ")
        xml_bodies += (f'{ind}  <joint name="{joint}_joint" range="{jl["min_position"]:.5f} {jl["max_position"]:.5f}" '
                       f'armature="{ARMATURE[joint]}" actuatorfrcrange="-{jl["max_effort"]} {jl["max_effort"]}"/>\n')
        xml_bodies += geoms(link, ind + "  ")
        if link == "wrist_3":
            xml_bodies += f'{ind}  <site name="attachment_site" pos="0 0 0" quat="1 0 0 0"/>\n'
        closes.insert(0, f"{ind}</body>\n")
    xml_bodies += "".join(closes)

    acts = "".join(
        f'    <general class="ur20" name="{j}" joint="{j}_joint" gainprm="{GAINS[j][0]}" biasprm="0 -{GAINS[j][0]} -{GAINS[j][1]}" '
        f'ctrlrange="{lim[f"{j}_joint"]["min_position"]:.4f} {lim[f"{j}_joint"]["max_position"]:.4f}" '
        f'forcerange="-{lim[f"{j}_joint"]["max_effort"]} {lim[f"{j}_joint"]["max_effort"]}"/>\n' for j in JOINTS)
    meshes = "".join(f'    <mesh file="{MESH[l]}.obj"/>\n    <mesh name="{MESH[l]}_collision" file="{MESH[l]}_collision.stl"/>\n'
                     for l in LINKS)
    xml = f"""<!-- Universal Robots UR20, GENERATED by build_ur20.py from the official ROS 2 description
     ({sha}). Kinematics, inertias and limits from config/ur20/*.yaml.
     Meshes (c) Universal Robots A/S, see LICENSE_meshes.txt. -->
<mujoco model="ur20">
  <compiler angle="radian" assetdir="assets" autolimits="true"/>
  <option integrator="implicitfast"/>
  <default>
    <default class="ur20">
      <joint axis="0 0 1" damping="1"/>
      <general biastype="affine" gaintype="fixed"/>
      <default class="visual"><geom type="mesh" contype="0" conaffinity="0" group="2" material="ur20"/></default>
      <default class="collision"><geom type="mesh" group="3" rgba="0.5 0.5 0.5 0.3"/></default>
      <site size="0.001" rgba="0.5 0.5 0.5 0.3" group="4"/>
    </default>
  </default>
  <asset>
    <texture name="ur20" type="2d" file="ur20_texture.png"/>
    <material name="ur20" texture="ur20" specular="0.4" shininess="0.3"/>
{meshes}  </asset>
  <worldbody>
{xml_bodies}  </worldbody>
  <contact>
    <exclude body1="base" body2="shoulder_link"/>
  </contact>
  <actuator>
{acts}  </actuator>
  <keyframe>
    <key name="home" qpos="-1.5708 -1.5708 1.5708 -1.5708 -1.5708 0" ctrl="-1.5708 -1.5708 1.5708 -1.5708 -1.5708 0"/>
  </keyframe>
</mujoco>
"""
    (HERE / "ur20.xml").write_text(xml)
    print("wrote", HERE / "ur20.xml")


if __name__ == "__main__":
    main(sys.argv[1])
