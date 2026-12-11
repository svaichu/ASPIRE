"""Side by side: real wrist image | sim `arm_wrist` render at the same recorded joint angles.

    MUJOCO_GL=egl uv run python -m calibration.compare_views [session-suffix frame ...]
"""
import io, json, pathlib, sys

import mujoco
import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from PIL import Image, ImageDraw

REPO = pathlib.Path(__file__).resolve().parents[1]
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")


def main(picks=(("4137", 0), ("4137", 40), ("9559", 54), ("4360", 245))):
    root = pathlib.Path(snapshot_download("robotics-action-group/disassembly", repo_type="dataset"))
    m = mujoco.MjModel.from_xml_path(str(REPO / "scenes/tomra_pfand_machine.xml"))
    d = mujoco.MjData(m)
    ren = mujoco.Renderer(m, 360, 640)
    rows = []
    for suffix, frame in picks:
        s = next(p for p in root.iterdir() if p.name.endswith(suffix))
        df = pd.concat([pd.read_parquet(f) for f in sorted((s / "data").glob("chunk-*/file-*.parquet"))])
        r = df[(df.episode_index == 0) & (df.frame_index == frame)].iloc[0]
        real = Image.open(io.BytesIO(r["observation.images.rgb"]["bytes"])).convert("RGB").resize((640, 360))
        mujoco.mj_resetDataKeyframe(m, d, 0)
        for j, q in zip(JOINTS, r["observation.state"]):
            d.joint(f"arm_{j}_joint").qpos = q
        width = json.loads(r["observation.telemetry_json"])["gripper_state"]["data"]["width_mm"] / 1000
        for side in ("left", "right"):
            d.joint(f"arm_2fg7_finger_{side}_joint").qpos = np.clip((width - 0.035) / 2, 0, 0.019)
        mujoco.mj_forward(m, d)
        ren.update_scene(d, camera="arm_wrist")
        row = Image.new("RGB", (1280, 360))
        row.paste(real, (0, 0))
        row.paste(Image.fromarray(ren.render()), (640, 0))
        ImageDraw.Draw(row).text((8, 8), f"{suffix} frame {frame}: real | sim", fill=(255, 0, 0))
        rows.append(row)
    sheet = Image.new("RGB", (1280, 360 * len(rows)))
    for k, row in enumerate(rows):
        sheet.paste(row, (0, 360 * k))
    out = REPO / "calibration/compare_views.jpg"
    sheet.save(out, quality=88)
    print(out)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(*([tuple((a[i], int(a[i + 1])) for i in range(0, len(a), 2))] if a else []))
