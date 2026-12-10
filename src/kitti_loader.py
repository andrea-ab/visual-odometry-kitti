"""Minimal loader for the KITTI Odometry benchmark (grayscale sequences).

Expected layout (the `data` symlink points at KITTI's `dataset/` folder):

    data/
    ├── sequences/<seq>/image_0/*.png   left grayscale camera
    ├── sequences/<seq>/image_1/*.png   right grayscale camera
    ├── sequences/<seq>/calib.txt       projection matrices P0..P3
    ├── sequences/<seq>/times.txt       timestamps in seconds
    └── poses/<seq>.txt                 ground truth (sequences 00-10 only)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


def read_calib(path: Path) -> dict[str, np.ndarray]:
    """Return the 3x4 projection matrices in calib.txt, keyed by name (P0..P3, Tr)."""
    calib = {}
    for line in path.read_text().splitlines():
        if ":" not in line:
            continue
        key, values = line.split(":", 1)
        calib[key.strip()] = np.array(values.split(), dtype=np.float64).reshape(3, 4)
    return calib


def read_poses(path: Path) -> np.ndarray:
    """Read KITTI poses (one flattened 3x4 matrix per line) as an (N, 4, 4) array.

    Each pose maps points from camera-k coordinates into the frame of camera 0
    (the world frame), i.e. it is T_world_cam.
    """
    rows = np.loadtxt(path, dtype=np.float64).reshape(-1, 3, 4)
    poses = np.tile(np.eye(4), (len(rows), 1, 1))
    poses[:, :3, :4] = rows
    return poses


def write_poses(path: Path, poses: np.ndarray) -> None:
    """Write (N, 4, 4) poses in KITTI format, readable by `evo` (`evo_ape kitti ...`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, poses[:, :3, :4].reshape(len(poses), 12), fmt="%.6e")


@dataclass
class KittiSequence:
    """One KITTI odometry sequence: images, intrinsics and (if available) ground truth."""

    root: Path
    seq: str
    camera: int = 0  # 0 = left grayscale, 1 = right grayscale
    K: np.ndarray = field(init=False)
    baseline: float = field(init=False)
    image_paths: list[Path] = field(init=False)
    times: np.ndarray = field(init=False)
    gt_poses: np.ndarray | None = field(init=False)

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.seq = f"{int(self.seq):02d}"
        seq_dir = self.root / "sequences" / self.seq
        if not seq_dir.is_dir():
            raise FileNotFoundError(f"Sequence folder not found: {seq_dir}")

        calib = read_calib(seq_dir / "calib.txt")
        P0, P1 = calib["P0"], calib["P1"]
        self.K = P0[:, :3].copy()
        # P1 = K [I | -b e_x]  ->  P1[0, 3] = -fx * b
        self.baseline = -P1[0, 3] / P1[0, 0]

        self.image_paths = sorted((seq_dir / f"image_{self.camera}").glob("*.png"))
        if not self.image_paths:
            raise FileNotFoundError(f"No images in {seq_dir / f'image_{self.camera}'}")
        self.times = np.loadtxt(seq_dir / "times.txt", dtype=np.float64)

        gt_path = self.root / "poses" / f"{self.seq}.txt"
        self.gt_poses = read_poses(gt_path) if gt_path.exists() else None

    def __len__(self) -> int:
        return len(self.image_paths)

    def image(self, i: int) -> np.ndarray:
        """Load frame i as a uint8 grayscale image."""
        img = cv2.imread(str(self.image_paths[i]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise IOError(f"Could not read {self.image_paths[i]}")
        return img

    def gt_scale(self, i: int) -> float:
        """Ground-truth distance travelled between frames i-1 and i (metres)."""
        if self.gt_poses is None:
            raise ValueError(f"Sequence {self.seq} has no ground truth (only 00-10 do)")
        return float(np.linalg.norm(self.gt_poses[i, :3, 3] - self.gt_poses[i - 1, :3, 3]))
