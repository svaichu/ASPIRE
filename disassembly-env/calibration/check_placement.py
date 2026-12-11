"""Replay recorded joints in the calibrated scene: sim flange pose vs recorded, and fingertip vs latch handle.

    uv run python -m calibration.check_placement
"""
import json, pathlib

import mujoco
import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download

REPO = pathlib.Path(__file__).resolve().parents[1]
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")


def main():
    root = pathlib.Path(snapshot_download("robotics-action-group/disassembly", repo_type="dataset"))
    m = mujoco.MjModel.from_xml_path(str(REPO / "scenes/tomra_pfand_machine.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("closed_locked").id)
    mujoco.mj_forward(m, d)
    base = m.body("arm_base").id
    print("UR base in world:", d.xpos[base].round(3), "x-axis:", d.xmat[base].reshape(3, 3)[:, 0].round(3))
    adr = [m.joint(f"arm_{j}_joint").qposadr[0] for j in JOINTS]
    robot = {g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith("arm_")}
    for s in sorted(p for p in root.iterdir() if (p / "meta/info.json").exists()):
        df = pd.concat([pd.read_parquet(f, columns=["observation.state", "episode_index", "frame_index"])
                        for f in sorted((s / "data").glob("chunk-*/file-*.parquet"))])
        for ep, g in df.groupby("episode_index"):
            hits, first, nearest = {}, None, np.inf
            for q, f in zip(g["observation.state"], g["frame_index"]):
                mujoco.mj_resetDataKeyframe(m, d, m.key("closed_locked").id)
                d.qpos[adr] = q
                mujoco.mj_forward(m, d)
                nearest = min(nearest, np.linalg.norm(d.site("arm_2fg7_fingertip").xpos - d.body("lock_handle").xpos))
                for c in d.contact[:d.ncon]:
                    a, b = int(c.geom1), int(c.geom2)
                    if (a in robot) != (b in robot) and c.dist < -0.002:
                        other = m.body(m.geom_bodyid[b if a in robot else a]).name
                        hits[other] = hits.get(other, 0) + 1
                        first = f if first is None else first
            print(f"{s.name[:-20]} {s.name[-4:]} ep{ep}: fingertip-to-handle min {nearest * 100:.1f} cm | "
                  f"static overlaps (contact count) {hits or 'none'} first at frame {first}")


if __name__ == "__main__":
    main()
