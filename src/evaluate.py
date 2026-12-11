"""Evaluate VO trajectories on KITTI odometry.

Metrics
-------
* KITTI official metric (port of the devkit's evaluate_odometry.cpp):
  for every 10th frame and every segment length in 100, 200, ..., 800 m,
  compare the relative motion over the segment with ground truth.
    - t_err: translational error in % of the segment length
    - r_err: rotational error in deg per 100 m
  Errors are averaged over all segments (pooled across sequences for "all").
* ATE: RMSE of camera positions after a rigid (SE(3)) alignment, or a
  similarity (Sim(3)) alignment with --sim3. Umeyama (1991).

Usage (from the repo root)
--------------------------
    # one method
    python -m src.evaluate --est outputs/baseline

    # compare methods, each folder holding <seq>_est.txt files
    python -m src.evaluate --est outputs/baseline outputs/klt outputs/sift --out outputs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.kitti_loader import read_poses

SEGMENT_LENGTHS = (100, 200, 300, 400, 500, 600, 700, 800)
STEP = 10  # evaluate every 10th frame, as the KITTI devkit does


# ---------------------------------------------------------------- KITTI metric
def trajectory_distances(poses: np.ndarray) -> np.ndarray:
    """Cumulative distance travelled along the ground-truth path (metres)."""
    steps = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(steps)])


def rotation_angle(T: np.ndarray) -> float:
    """Angle (rad) of the rotation part of a 4x4 transform."""
    c = 0.5 * (np.trace(T[:3, :3]) - 1.0)
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def segment_errors(gt: np.ndarray, est: np.ndarray) -> list[tuple[float, float, float]]:
    """Return (length, r_err [rad/m], t_err [m/m]) for every valid segment."""
    dist = trajectory_distances(gt)
    errors = []
    for first in range(0, len(gt), STEP):
        for length in SEGMENT_LENGTHS:
            # first frame whose distance exceeds the segment length
            ahead = np.nonzero(dist > dist[first] + length)[0]
            if len(ahead) == 0:
                continue
            last = ahead[0]
            delta_gt = np.linalg.inv(gt[first]) @ gt[last]
            delta_est = np.linalg.inv(est[first]) @ est[last]
            err = np.linalg.inv(delta_est) @ delta_gt
            errors.append((
                length,
                rotation_angle(err) / length,
                float(np.linalg.norm(err[:3, 3])) / length,
            ))
    return errors


# ------------------------------------------------------------------------ ATE
def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool) -> tuple[float, np.ndarray, np.ndarray]:
    """Find s, R, t minimising ||dst - (s R src + t)||^2. src, dst: (N, 3)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = float(np.trace(np.diag(D) @ S) / xs.var(0).sum()) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def ate_rmse(gt: np.ndarray, est: np.ndarray, with_scale: bool) -> float:
    p_gt, p_est = gt[:, :3, 3], est[:, :3, 3]
    s, R, t = umeyama(p_est, p_gt, with_scale)
    aligned = (s * (R @ p_est.T)).T + t
    return float(np.sqrt(np.mean(np.sum((aligned - p_gt) ** 2, axis=1))))


# ------------------------------------------------------------------- driver
def evaluate_folder(est_dir: Path, gt_dir: Path, with_scale: bool) -> dict:
    """Evaluate every <seq>_est.txt in est_dir that has ground truth."""
    results, pooled = {}, []
    for est_path in sorted(est_dir.glob("*_est.txt")):
        seq = est_path.name.split("_")[0]
        gt_path = gt_dir / f"{seq}.txt"
        if not gt_path.exists():
            continue
        est = read_poses(est_path)
        gt = read_poses(gt_path)[: len(est)]
        errs = segment_errors(gt, est)
        if not errs:
            continue
        pooled += errs
        e = np.array(errs)
        results[seq] = {
            "frames": len(est),
            "t_err_pct": 100 * e[:, 2].mean(),
            "r_err_deg_100m": np.degrees(e[:, 1].mean()) * 100,
            "ate_m": ate_rmse(gt, est, with_scale),
        }
    if pooled:
        e = np.array(pooled)
        results["all"] = {
            "frames": sum(r["frames"] for r in results.values()),
            "t_err_pct": 100 * e[:, 2].mean(),
            "r_err_deg_100m": np.degrees(e[:, 1].mean()) * 100,
            "ate_m": float(np.mean([r["ate_m"] for r in results.values()])),
        }
    return results


def per_sequence_table(name: str, res: dict, ate_label: str) -> str:
    lines = [
        f"### {name}",
        "",
        f"| Seq | Frames | t_err (%) | r_err (deg/100 m) | {ate_label} (m) |",
        "|---|---:|---:|---:|---:|",
    ]
    for seq, r in res.items():
        label = "**all**" if seq == "all" else seq
        lines.append(f"| {label} | {r['frames']} | {r['t_err_pct']:.2f} | "
                     f"{r['r_err_deg_100m']:.2f} | {r['ate_m']:.1f} |")
    return "\n".join(lines)


def comparison_table(all_res: dict[str, dict], ate_label: str) -> str:
    lines = [
        f"| Method | t_err (%) | r_err (deg/100 m) | mean {ate_label} (m) |",
        "|---|---:|---:|---:|",
    ]
    for name, res in all_res.items():
        if "all" in res:
            r = res["all"]
            lines.append(f"| {name} | {r['t_err_pct']:.2f} | {r['r_err_deg_100m']:.2f} | {r['ate_m']:.1f} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="KITTI odometry metrics for VO trajectories")
    ap.add_argument("--est", nargs="+", required=True, help="folder(s) with <seq>_est.txt files")
    ap.add_argument("--gt", default="data/poses", help="ground-truth poses folder")
    ap.add_argument("--sim3", action="store_true", help="ATE with scale alignment (Sim(3))")
    ap.add_argument("--out", default=None, help="write metrics.md / metrics.json here")
    args = ap.parse_args()

    ate_label = "ATE Sim(3)" if args.sim3 else "ATE SE(3)"
    all_res, blocks = {}, []
    for folder in args.est:
        folder = Path(folder)
        res = evaluate_folder(folder, Path(args.gt), args.sim3)
        if not res:
            print(f"[skip] no trajectories with ground truth in {folder}")
            continue
        all_res[folder.name] = res
        blocks.append(per_sequence_table(folder.name, res, ate_label))

    report = "\n\n".join(blocks)
    if len(all_res) > 1:
        report = "## Comparison (all sequences)\n\n" + comparison_table(all_res, ate_label) + "\n\n" + report
    print(report)

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.md").write_text(report + "\n")
        (out / "metrics.json").write_text(json.dumps(all_res, indent=2))
        print(f"\nSaved {out / 'metrics.md'} and {out / 'metrics.json'}")


if __name__ == "__main__":
    main()
