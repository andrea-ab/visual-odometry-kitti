"""Monocular visual odometry on KITTI, version 1.

Pipeline per frame pair (k-1, k):
    ORB features -> brute-force Hamming matching + Lowe ratio test
    -> essential matrix with RANSAC -> recoverPose (R, unit t)
    -> scale t with the ground-truth distance -> chain poses.

Monocular VO cannot observe scale, so v1 borrows it from ground truth. This
isolates rotation and direction errors; stereo scale comes in a later version.

Usage (from the repo root):
    python -m src.vo --seq 04
    python -m src.vo --seq 00 --max-frames 1000
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from src.kitti_loader import KittiSequence, write_poses


@dataclass
class VOConfig:
    n_features: int = 3000
    ratio: float = 0.75  # Lowe ratio test
    ransac_prob: float = 0.999
    ransac_threshold_px: float = 1.0
    min_inliers: int = 30
    min_scale: float = 0.01  # metres; below this the car is ~stopped, skip the update


@dataclass
class StepStats:
    n_keypoints: int = 0
    n_matches: int = 0
    n_inliers: int = 0
    skipped: bool = False


class MonoVO:
    def __init__(self, K: np.ndarray, cfg: VOConfig | None = None):
        self.K = K
        self.cfg = cfg or VOConfig()
        self.orb = cv2.ORB_create(nfeatures=self.cfg.n_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.prev_kp = None
        self.prev_des = None
        self.pose = np.eye(4)  # T_world_cam of the current frame

    def _match(self, des1, des2):
        if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
            return []
        knn = self.matcher.knnMatch(des1, des2, k=2)
        return [p[0] for p in knn if len(p) == 2 and p[0].distance < self.cfg.ratio * p[1].distance]

    def step(self, img: np.ndarray, scale: float) -> StepStats:
        """Process one new frame. `scale` is the metric length of the translation."""
        kp, des = self.orb.detectAndCompute(img, None)
        stats = StepStats(n_keypoints=len(kp))

        if self.prev_des is None:  # first frame
            self.prev_kp, self.prev_des = kp, des
            return stats

        matches = self._match(self.prev_des, des)
        stats.n_matches = len(matches)

        if len(matches) >= 8 and scale > self.cfg.min_scale:
            pts_prev = np.float32([self.prev_kp[m.queryIdx].pt for m in matches])
            pts_cur = np.float32([kp[m.trainIdx].pt for m in matches])

            try:
                E, mask = cv2.findEssentialMat(
                    pts_prev, pts_cur, self.K, method=cv2.RANSAC,
                    prob=self.cfg.ransac_prob, threshold=self.cfg.ransac_threshold_px,
                )
            except cv2.error:  # degenerate sample (e.g. polynomial solver fails)
                E, mask = None, None
            if E is not None and E.shape == (3, 3):
                n_inl, R, t, mask = cv2.recoverPose(E, pts_prev, pts_cur, self.K, mask=mask)
                stats.n_inliers = int(n_inl)
                if n_inl >= self.cfg.min_inliers:
                    # recoverPose: x_cur = R @ x_prev + t  (prev-camera -> cur-camera)
                    T_cur_prev = np.eye(4)
                    T_cur_prev[:3, :3] = R
                    T_cur_prev[:3, 3] = scale * t.ravel()
                    self.pose = self.pose @ np.linalg.inv(T_cur_prev)
                else:
                    stats.skipped = True
            else:
                stats.skipped = True
        else:
            stats.skipped = True

        self.prev_kp, self.prev_des = kp, des
        return stats


def plot_trajectory(est: np.ndarray, gt: np.ndarray | None, title: str, out: Path) -> None:
    """Top-down (x-z) view: KITTI cameras look along +z, x is to the right."""
    fig, ax = plt.subplots(figsize=(7, 7))
    if gt is not None:
        ax.plot(gt[:, 0, 3], gt[:, 2, 3], label="ground truth", lw=2, color="#444444")
    ax.plot(est[:, 0, 3], est[:, 2, 3], label="VO estimate", lw=1.5, color="#1f77b4")
    ax.scatter(est[0, 0, 3], est[0, 2, 3], c="green", zorder=3, label="start")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    ax.set_title(title)
    ax.axis("equal")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Monocular VO on KITTI (GT scale), v1")
    ap.add_argument("--data", default="data", help="KITTI dataset/ folder (default: data symlink)")
    ap.add_argument("--seq", default="04", help="sequence id, 00-10 have ground truth")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out", default="outputs", help="folder for trajectory and plot")
    ap.add_argument("--n-features", type=int, default=VOConfig.n_features)
    ap.add_argument("--seed", type=int, default=0, help="random seed for RANSAC")
    args = ap.parse_args()

    cv2.setRNGSeed(args.seed)  # RANSAC is random: fix the seed so runs are repeatable
    seq = KittiSequence(args.data, args.seq)
    if seq.gt_poses is None:
        raise SystemExit("v1 needs ground truth for scale: use sequences 00-10.")
    n = min(len(seq), args.max_frames or len(seq))
    print(f"Sequence {seq.seq}: {n} frames, fx={seq.K[0, 0]:.1f}, baseline={seq.baseline:.3f} m")

    vo = MonoVO(seq.K, VOConfig(n_features=args.n_features))
    poses = np.zeros((n, 4, 4))
    inliers, skipped = [], 0
    t0 = time.perf_counter()
    for i in tqdm(range(n), unit="frame"):
        scale = seq.gt_scale(i) if i > 0 else 0.0
        st = vo.step(seq.image(i), scale)
        poses[i] = vo.pose
        if i > 0:
            inliers.append(st.n_inliers)
            skipped += st.skipped
    dt = time.perf_counter() - t0

    gt = seq.gt_poses[:n]
    err = np.linalg.norm(poses[:, :3, 3] - gt[:, :3, 3], axis=1)
    path_len = np.sum(np.linalg.norm(np.diff(gt[:, :3, 3], axis=0), axis=1))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    traj_path = out / f"{seq.seq}_est.txt"
    write_poses(traj_path, poses)
    plot_path = out / f"{seq.seq}_trajectory.png"
    plot_trajectory(poses, gt, f"KITTI {seq.seq}: monocular VO (GT scale)", plot_path)

    print(f"\nFrames: {n} in {dt:.1f} s ({n / dt:.1f} fps)")
    print(f"Median inliers per pair: {np.median(inliers):.0f}, skipped updates: {skipped}")
    print(f"Path length: {path_len:.1f} m")
    print(f"Position error (no alignment): RMSE {np.sqrt(np.mean(err**2)):.2f} m, "
          f"final {err[-1]:.2f} m ({100 * err[-1] / max(path_len, 1e-9):.2f}% of path)")
    print(f"Saved {traj_path} and {plot_path}")
    print(f"Evaluate: evo_ape kitti data/poses/{seq.seq}.txt {traj_path} -va --plot")


if __name__ == "__main__":
    main()
