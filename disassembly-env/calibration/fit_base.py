"""Where is the robot relative to the machine? Measured from the wrist depth image taken at home.

Back-projects the first frame of a session into the robot base frame (hand-eye from handeye.json),
fits the floor and the machine front planes, and reports the machine in base coordinates.

    uv run python -m calibration.fit_base          # writes calibration/base_fit.json + base_fit.jpg
"""
import io, json, pathlib

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from PIL import Image
from scipy.spatial.transform import Rotation as R

HERE = pathlib.Path(__file__).resolve().parent


def cloud(session_dir, frame, he):
    """(H, W, 3) points in the robot base frame (NaN where there is no depth), plus the RGB image."""
    df = pd.concat([pd.read_parquet(f) for f in sorted((session_dir / "data").glob("chunk-*/file-*.parquet"))])
    r = df[(df.episode_index == 0) & (df.frame_index == frame)].iloc[0]
    K = he["intrinsics"]
    z = np.asarray(Image.open(io.BytesIO(r["observation.images.depth"]["bytes"])), float)
    z[(z < 0.2) | (z > 4.0)] = np.nan
    v, u = np.mgrid[0:z.shape[0], 0:z.shape[1]]
    x, y = (u - K["cx"]) / K["fx"], (v - K["cy"]) / K["fy"]
    k1, k2, p1, p2, k3 = K["distortion"]
    r2 = x * x + y * y
    f = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    p = np.stack([(x * f + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) * z,
                  (y * f + 2 * p2 * x * y + p1 * (r2 + 2 * y * y)) * z, z], -1)
    qw, qx, qy, qz = he["quat_wxyz"]
    p = p @ R.from_quat([qx, qy, qz, qw]).as_matrix().T + he["translation_m"]
    pose = np.asarray(r["observation.tcp_pose"], float)
    p = p @ R.from_rotvec(pose[3:]).as_matrix().T + pose[:3]
    return p, Image.open(io.BytesIO(r["observation.images.rgb"]["bytes"])).convert("RGB")


def ransac_plane(pts, rng, accept, tol=0.012, iters=1500):
    best, count = None, 0
    sub = pts[rng.choice(len(pts), min(len(pts), 20000), replace=False)]
    for _ in range(iters):
        a, b, c = sub[rng.choice(len(sub), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if not accept(n):
            continue
        k = (np.abs((sub - a) @ n) < tol).sum()
        if k > count:
            best, count = (n, n @ a), k
    n, d = best
    inl = pts[np.abs(pts @ n - d) < tol]
    c = inl.mean(0)
    n = np.linalg.svd(inl - c, full_matrices=False)[2][2]
    return n, float(n @ c), np.abs(pts @ n - n @ c) < tol


def main():
    root = pathlib.Path(snapshot_download("robotics-action-group/disassembly", repo_type="dataset"))
    he = json.loads((HERE / "handeye.json").read_text())
    s = next(p for p in root.iterdir() if p.name.endswith("4137"))
    P, rgb = cloud(s, 0, he)
    valid = np.isfinite(P[..., 2])
    pts = P[valid]
    rng = np.random.default_rng(0)

    n, d, floor = ransac_plane(pts, rng, lambda n: abs(n[2]) > 0.95)
    if n[2] < 0:
        n, d = -n, -d
    floor_z, tilt = d / n[2], np.degrees(np.arccos(min(1, n[2])))

    above = pts[pts[:, 2] > floor_z + 0.25]          # drop floor, cables, feet
    m, dm, front = ransac_plane(above, rng, lambda n: abs(n[2]) < 0.15)
    if dm > 0:                                        # make the normal point from the machine toward the robot base
        m, dm = -m, -dm
    face = above[front]
    side = np.cross([0, 0, 1], m); side /= np.linalg.norm(side)   # machine +y (right, facing the machine)
    along = face @ side
    lo, hi = np.percentile(along, [0.5, 99.5])
    z_lo, z_hi = np.percentile(face[:, 2], [0.5, 99.5])
    res = dict(
        floor_z_in_base_m=round(float(floor_z), 4), floor_tilt_deg=round(float(tilt), 2),
        base_height_above_floor_m=round(float(-floor_z), 4),
        front_normal_in_base=m.round(4).tolist(),
        front_distance_from_base_m=round(float(-dm), 4),
        front_side_axis_in_base=side.round(4).tolist(),
        front_side_extent_m=[round(float(lo), 3), round(float(hi), 3)],
        front_width_m=round(float(hi - lo), 3),
        front_height_above_floor_m=[round(float(z_lo - floor_z), 3), round(float(z_hi - floor_z), 3)],
    )
    (HERE / "base_fit.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    img = np.array(rgb, float)
    mask_f = np.zeros(valid.shape, bool); mask_f[valid] = floor
    idx = np.argwhere(valid)[pts[:, 2] > floor_z + 0.25][front]
    img[mask_f] = img[mask_f] * 0.5 + np.array([0, 0, 255]) * 0.5
    img[idx[:, 0], idx[:, 1]] = img[idx[:, 0], idx[:, 1]] * 0.5 + np.array([0, 255, 0]) * 0.5
    Image.fromarray(img.astype(np.uint8)).resize((960, 540)).save(HERE / "base_fit.jpg", quality=88)


if __name__ == "__main__":
    main()
