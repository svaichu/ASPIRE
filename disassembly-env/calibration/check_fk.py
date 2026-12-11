"""Does the sim UR20 reproduce the recorded flange poses from the recorded joints?

    uv run python -m calibration.check_fk
"""
import pathlib

import mujoco
import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from scipy.spatial.transform import Rotation as R

REPO = pathlib.Path(__file__).resolve().parents[1]
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")


def main():
    root = pathlib.Path(snapshot_download("robotics-action-group/disassembly", repo_type="dataset"))
    m = mujoco.MjModel.from_xml_path(str(REPO / "robots/universal_robots_ur20/ur20.xml"))
    d = mujoco.MjData(m)
    base, site = m.body("base").id, m.site("attachment_site").id
    adr = [m.joint(j + "_joint").qposadr[0] for j in JOINTS]
    ep, er = [], []
    for f in sorted(root.glob("*/data/chunk-*/file-*.parquet")):
        df = pd.read_parquet(f, columns=["observation.state", "observation.tcp_pose"])
        for q, pose in zip(df["observation.state"], df["observation.tcp_pose"]):
            d.qpos[adr] = q
            mujoco.mj_kinematics(m, d)
            Rb = d.xmat[base].reshape(3, 3)
            pos = Rb.T @ (d.site_xpos[site] - d.xpos[base])
            rot = R.from_matrix(Rb.T @ d.site_xmat[site].reshape(3, 3))
            ep.append(np.linalg.norm(pos - pose[:3]))
            er.append((rot.inv() * R.from_rotvec(pose[3:])).magnitude())
    ep, er = np.array(ep) * 1000, np.degrees(er)
    print(f"{len(ep)} frames | position error mm: median {np.median(ep):.2f} max {ep.max():.2f}"
          f" | rotation error deg: median {np.median(er):.3f} max {er.max():.3f}")


if __name__ == "__main__":
    main()
