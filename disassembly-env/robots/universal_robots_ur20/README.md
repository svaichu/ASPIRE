# Universal Robots UR20 (MuJoCo)

MuJoCo Menagerie has no UR20, so this model is built from Universal Robots' official ROS 2 description package by
`build_ur20.py`. The upstream commit is in `SOURCE_COMMIT`. To rebuild:

```bash
git clone --depth 1 https://github.com/UniversalRobots/Universal_Robots_ROS2_Description /tmp/ur_description
uv run --with trimesh --with pycollada --with pyyaml --with pillow --with scipy \
    python robots/universal_robots_ur20/build_ur20.py /tmp/ur_description
```

**Where each part comes from**

| Item | Source |
|---|---|
| Kinematics | `config/ur20/default_kinematics.yaml` (nominal factory values) |
| Masses, CoMs, inertia tensors | `physical_parameters.yaml` (UR's published DH/dynamics data) |
| Position and effort limits | `joint_limits.yaml` |
| Mesh offsets | `visual_parameters.yaml` |
| Visual meshes | COLLADA, converted to textured OBJ |
| Collision meshes | UR's STL files, used as convex hulls |

**Conventions**
- The layout follows the Menagerie UR5e/UR10e models:
  - bodies `base` … `wrist_3_link`, joints `*_joint`, actuators `shoulder_pan` … `wrist_3`
  - flange site `attachment_site` (ROS `tool0`, z pointing out of the flange)
  - keyframe `home`
- Body `base` is the UR controller *Base* frame, so the model mounts exactly like the Menagerie UR10e.
- Joint zero positions and signs match the real robot. For the same joint vector, the flange orientation equals the UR10e's; positions scale with the longer UR20 links.

**Control**
- Actuators are position servos with the UR20 effort limits (738 / 738 / 433 / 107 / 107 / 107 N·m).
- Links have `gravcomp="1"`, standing in for the UR controller's gravity compensation. The arm holds `home` with zero error.
- Gains are kp 10000 / 10000 / 8000 / 3000 / 3000 / 3000, with kv = kp / 10. They are tuned for simulation, not identified from the real robot.

**Licensing:** the meshes are © Universal Robots A/S and are used under UR's Terms and Conditions for Use of
Graphical Documentation (`LICENSE_meshes.txt`), which permit simulation use. The parameters come from the
BSD-licensed `ur_description` package (`LICENSE_ur_description.txt`).

**Scene:** `scenes/generate_tomra.py` (`ROBOT = "ur20"`) writes `ur20_2fg7.xml`, which is this model with the OnRobot 2FG7
on the flange, and mounts it in the scene with prefix `arm_`.
