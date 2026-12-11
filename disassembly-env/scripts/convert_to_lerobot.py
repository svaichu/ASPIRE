"""Merge the raw session folders of robotics-action-group/disassembly into ONE LeRobotDataset.

Each session folder is a self-contained dataset (meta/info.json + data/*.parquet with PNG/TIFF bytes).
Every episode of every session becomes an episode of the merged dataset; the session's task
("Gripper", "Latch", ...) becomes the per-episode task string.

The raw data has no `action`, so `action` is derived: the next frame's joint positions
(last frame repeats itself). Use --action-source to change that.
"""
import argparse, io, json, shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from huggingface_hub import snapshot_download
from lerobot.datasets.lerobot_dataset import LeRobotDataset

JOINTS = ["base", "shoulder", "elbow", "wrist_1", "wrist_2", "wrist_3"]
TCP = ["x", "y", "z", "rx", "ry", "rz"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=None, help="local copy of the raw repo (default: download from the Hub)")
    ap.add_argument("--repo-id", default="robotics-action-group/disassembly")
    ap.add_argument("--out", default="dataset/lerobot", help="output dataset root")
    ap.add_argument("--no-depth", action="store_true", help="skip the depth camera")
    ap.add_argument("--action-source", choices=["next_state", "state"], default="next_state")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--max-sessions", type=int, default=None)
    args = ap.parse_args()

    src = Path(args.src or snapshot_download(args.repo_id, repo_type="dataset"))
    out = Path(args.out)
    if out.exists():
        if not args.overwrite:
            raise SystemExit(f"{out} exists, pass --overwrite")
        shutil.rmtree(out)

    sessions = sorted(p.parent.parent for p in src.glob("*/meta/info.json"))[: args.max_sessions]
    h, w = 720, 1280
    features = {
        "observation.images.rgb": {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (6,), "names": JOINTS},
        "observation.tcp_pose": {"dtype": "float32", "shape": (6,), "names": TCP},
        "action": {"dtype": "float32", "shape": (6,), "names": JOINTS},
    }
    if not args.no_depth:
        features["observation.images.depth"] = {
            "dtype": "video", "shape": (h, w, 1), "names": ["height", "width", "channels"],
            "info": {"is_depth_map": True},
        }

    ds = LeRobotDataset.create(
        args.repo_id, fps=1, features=features, root=out, robot_type="ur20", use_videos=True,
    )
    n_ep = 0
    for s in sessions:
        task = json.loads((s / "session.json").read_text()).get("task") or s.name.rsplit("_", 1)[0]
        df = pd.concat([pd.read_parquet(f) for f in sorted((s / "data").glob("chunk-*/file-*.parquet"))])
        for ep, g in df.groupby("episode_index", sort=True):
            g = g.sort_values("frame_index")
            state = np.stack(g["observation.state"].to_numpy()).astype(np.float32)
            action = np.concatenate([state[1:], state[-1:]]) if args.action_source == "next_state" else state
            tcp = np.stack(g["observation.tcp_pose"].to_numpy()).astype(np.float32)
            for i, (_, r) in enumerate(g.iterrows()):
                frame = {
                    "task": task,
                    "observation.state": state[i],
                    "observation.tcp_pose": tcp[i],
                    "action": action[i],
                    "observation.images.rgb": np.asarray(
                        Image.open(io.BytesIO(r["observation.images.rgb"]["bytes"])).convert("RGB")),
                }
                if not args.no_depth:
                    d = np.asarray(Image.open(io.BytesIO(r["observation.images.depth"]["bytes"])), dtype=np.float32)
                    frame["observation.images.depth"] = d[..., None]
                ds.add_frame(frame)
            ds.save_episode()
            n_ep += 1
            print(f"{s.name} ep{ep}: {len(g)} frames, task={task!r}", flush=True)
    ds.finalize()
    print(f"Done: {n_ep} episodes -> {out}")


if __name__ == "__main__":
    main()
