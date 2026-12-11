"""Hand-eye calibration of the wrist camera from the demo dataset.

Finds X = flange <- camera (OpenCV optical frame) such that static scene points, seen from
different arm poses, land on the same base-frame position:  T_i X p_i = T_j X p_j.
T = flange pose in the robot base frame (`observation.tcp_pose`, tcp_offset is zero),
p = SIFT keypoint back-projected with the depth image.

    uv run python -m calibration.handeye        # writes calibration/handeye.json
"""
import io, json, itertools, pathlib

import cv2
import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

OUT = pathlib.Path(__file__).with_name("handeye.json")


def load_views():
    """One view per distinct stationary arm pose per session."""
    root = pathlib.Path(snapshot_download("robotics-action-group/disassembly", repo_type="dataset"))
    views = []
    for s in sorted(p for p in root.iterdir() if (p / "meta/info.json").exists()):
        meta = json.loads(open(s / "capture_metadata.jsonl").readline())
        K = meta["intrinsics"]
        df = pd.concat([pd.read_parquet(f) for f in sorted((s / "data").glob("chunk-*/file-*.parquet"))])
        poses, prev = [], None
        for _, r in df.iterrows():
            st = json.loads(r["observation.telemetry_json"])["state"]["data"]
            pose = np.asarray(r["observation.tcp_pose"], float)
            still = np.abs(st["joint_velocities"]).max() < 2e-3 and prev is not None and np.abs(pose - prev).max() < 2e-3
            prev = pose
            if not still or any(np.abs(pose - q).max() < 0.03 for q in poses):
                continue
            poses.append(pose)
            T = np.eye(4)
            T[:3, :3] = R.from_rotvec(pose[3:]).as_matrix()
            T[:3, 3] = pose[:3]
            rgb = np.asarray(Image.open(io.BytesIO(r["observation.images.rgb"]["bytes"])).convert("L"))
            depth = np.asarray(Image.open(io.BytesIO(r["observation.images.depth"]["bytes"])), np.float32)
            views.append(dict(session=s.name, frame=int(r["frame_index"]), T=T, K=K, gray=rgb, depth=depth))
    return views


def features(v, sift):
    """Keypoints with valid depth -> (3-D points in the camera frame, descriptors)."""
    kp, des = sift.detectAndCompute(v["gray"], None)
    K, d = v["K"], v["depth"]
    uv = np.array([k.pt for k in kp])
    ij = np.clip(np.round(uv).astype(int), 0, [d.shape[1] - 1, d.shape[0] - 1])
    z = d[ij[:, 1], ij[:, 0]]
    ok = (z > 0.15) & (z < 2.5)
    x, y = (uv[:, 0] - K["cx"]) / K["fx"], (uv[:, 1] - K["cy"]) / K["fy"]
    k1, k2, p1, p2, k3 = K["distortion"]               # librealsense inverse Brown-Conrady
    r2 = x * x + y * y
    f = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xu = x * f + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yu = y * f + 2 * p2 * x * y + p1 * (r2 + 2 * y * y)
    return np.c_[xu * z, yu * z, z][ok], des[ok]


def kabsch(a, b):
    ca, cb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    S = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    Rm = Vt.T @ S @ U.T
    return Rm, cb - Rm @ ca


def rigid_inliers(a, b, rng, tol=0.012, iters=400):
    """RANSAC on b = R a + t: keeps matches consistent with ONE rigid motion (drops moving objects, bad depth)."""
    best = np.zeros(len(a), bool)
    for _ in range(iters):
        i = rng.choice(len(a), 3, replace=False)
        Rm, t = kabsch(a[i], b[i])
        inl = np.linalg.norm(a @ Rm.T + t - b, axis=1) < tol
        if inl.sum() > best.sum():
            best = inl
    return best


def collect_pairs(views):
    sift, matcher, rng = cv2.SIFT_create(4000), cv2.BFMatcher(cv2.NORM_L2), np.random.default_rng(0)
    feats = [features(v, sift) for v in views]
    pairs = []
    for i, j in itertools.combinations(range(len(views)), 2):
        rel = np.linalg.inv(views[j]["T"]) @ views[i]["T"]
        if np.linalg.norm(rel[:3, 3]) < 0.03 and R.from_matrix(rel[:3, :3]).magnitude() < 0.05:
            continue                                    # same pose: carries no information about X
        (pa, da), (pb, db) = feats[i], feats[j]
        m = [a for a, b in (x for x in matcher.knnMatch(da, db, k=2) if len(x) == 2) if a.distance < 0.75 * b.distance]
        if len(m) < 25:
            continue
        a, b = pa[[x.queryIdx for x in m]], pb[[x.trainIdx for x in m]]
        inl = rigid_inliers(a, b, rng)
        if inl.sum() < 25:
            continue
        k = rng.permutation(np.flatnonzero(inl))[:150]  # cap so no pair dominates
        pairs.append((i, j, a[k], b[k]))
    return pairs


def residuals(x, views, pairs):
    Rx, tx = R.from_rotvec(x[:3]).as_matrix(), x[3:]
    out = []
    for i, j, a, b in pairs:
        Ti, Tj = views[i]["T"], views[j]["T"]
        wa = (a @ Rx.T + tx) @ Ti[:3, :3].T + Ti[:3, 3]
        wb = (b @ Rx.T + tx) @ Tj[:3, :3].T + Tj[:3, 3]
        out.append((wa - wb).ravel())
    return np.concatenate(out)


def solve(views, pairs):
    best = None
    for yaw in (0, 90, 180, 270):                       # camera roll about the flange axis
        for ang in (0, 90, 180, 270):                   # side of the flange it sits on
            a = np.radians(ang)
            x0 = np.r_[R.from_euler("z", yaw, degrees=True).as_rotvec(), 0.08 * np.cos(a), 0.08 * np.sin(a), 0.0]
            s = least_squares(residuals, x0, args=(views, pairs), loss="cauchy", f_scale=0.008, max_nfev=60)
            if best is None or s.cost < best.cost:
                best = s
    return best


def trim(views, pairs, sol):
    """Drop pairs that disagree with the current X (door or people moved between the two views), then refit."""
    for limit in (0.04, 0.025, 0.018, 0.015):
        keep = [p for p in pairs if np.median(np.linalg.norm(residuals(sol.x, views, [p]).reshape(-1, 3), axis=1)) < limit]
        sol = least_squares(residuals, sol.x, args=(views, keep), loss="cauchy", f_scale=0.008)
    return sol, keep


def main():
    views = load_views()
    pairs = collect_pairs(views)
    print(f"{len(views)} views, {len(pairs)} usable pairs, {sum(len(p[2]) for p in pairs)} matches")
    sol, pairs = trim(views, pairs, solve(views, pairs))
    err = np.linalg.norm(sol.fun.reshape(-1, 3), axis=1)
    Rx, t = R.from_rotvec(sol.x[:3]), sol.x[3:]
    # repeatability: re-solve on random halves of the pairs
    rng, halves = np.random.default_rng(1), []
    for _ in range(6):
        sub = [pairs[k] for k in rng.choice(len(pairs), len(pairs) // 2, replace=False)]
        halves.append(least_squares(residuals, sol.x, args=(views, sub), loss="cauchy", f_scale=0.008).x)
    halves = np.array(halves)
    res = dict(
        convention="flange <- camera optical frame (x right, y down, z forward)",
        translation_m=t.round(4).tolist(),
        quat_wxyz=Rx.as_quat()[[3, 0, 1, 2]].round(5).tolist(),
        radial_offset_m=round(float(np.hypot(*t[:2])), 4),
        residual_median_mm=round(float(np.median(err) * 1000), 2),
        residual_p90_mm=round(float(np.percentile(err, 90) * 1000), 2),
        halves_translation_std_mm=(halves[:, 3:].std(0) * 1000).round(1).tolist(),
        halves_rotation_std_deg=np.degrees(halves[:, :3].std(0)).round(2).tolist(),
        n_views=len(views), n_pairs=len(pairs),
        intrinsics=views[0]["K"],
    )
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "intrinsics"}, indent=2))
    print("optical axis in flange frame:", Rx.apply([0, 0, 1]).round(3), " image-right:", Rx.apply([1, 0, 0]).round(3))


if __name__ == "__main__":
    main()
