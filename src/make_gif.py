"""Animate a VO trajectory being built, next to ground truth, as a GIF.

Usage (from the repo root):
    python -m src.make_gif --est outputs/baseline/00_est.txt --seq 00
    python -m src.make_gif --est outputs/baseline/00_est.txt --seq 00 --out assets/demo.gif
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from src.kitti_loader import read_poses


def main() -> None:
    ap = argparse.ArgumentParser(description="GIF of a VO trajectory vs ground truth")
    ap.add_argument("--est", required=True, help="estimated trajectory, KITTI format")
    ap.add_argument("--seq", required=True, help="sequence id, for ground truth and title")
    ap.add_argument("--gt-dir", default="data/poses")
    ap.add_argument("--out", default="assets/demo.gif")
    ap.add_argument("--frames", type=int, default=120, help="animation frames (GIF length)")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--title", default=None)
    args = ap.parse_args()

    seq = f"{int(args.seq):02d}"
    est = read_poses(Path(args.est))
    gt = read_poses(Path(args.gt_dir) / f"{seq}.txt")[: len(est)]
    ex, ez = est[:, 0, 3], est[:, 2, 3]
    gx, gz = gt[:, 0, 3], gt[:, 2, 3]

    fig, ax = plt.subplots(figsize=(5.5, 5.5), dpi=80)
    ax.plot(gx, gz, color="#bbbbbb", lw=2, label="ground truth")  # full GT drawn once
    (gt_line,) = ax.plot([], [], color="#444444", lw=2)
    (est_line,) = ax.plot([], [], color="#1f77b4", lw=1.8, label="VO estimate")
    (head,) = ax.plot([], [], "o", color="#d62728", ms=6)
    ax.scatter(gx[0], gz[0], c="green", zorder=3, s=30, label="start")

    pad = 20
    ax.set_xlim(min(ex.min(), gx.min()) - pad, max(ex.max(), gx.max()) + pad)
    ax.set_ylim(min(ez.min(), gz.min()) - pad, max(ez.max(), gz.max()) + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    ax.set_title(args.title or f"KITTI {seq}: monocular visual odometry")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()

    n = len(est)
    idx = [max(1, round(k * (n - 1) / (args.frames - 1))) for k in range(args.frames)]
    idx += [n - 1] * args.fps  # hold the final frame for one second

    def update(i):
        gt_line.set_data(gx[: i + 1], gz[: i + 1])
        est_line.set_data(ex[: i + 1], ez[: i + 1])
        head.set_data([ex[i]], [ez[i]])
        return gt_line, est_line, head

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, update, frames=idx, blit=True).save(out, writer=PillowWriter(fps=args.fps))
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB, {len(idx)} frames)")


if __name__ == "__main__":
    main()
