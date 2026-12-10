# visual-odometry-kitti

![demo](assets/demo.gif)

## Problem

## Approach

## Results
| Method | Metric | Value |
|---|---|---|

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ln -s ../datasets/kitti/dataset data   # KITTI odometry: sequences/ and poses/
```

## Run
```bash
python -m src.vo --seq 04                  # short sequence, ~5 s
python -m src.vo --seq 00                  # 4,541 frames, ~2 min
evo_ape kitti data/poses/00.txt outputs/00_est.txt -va --plot --align --correct_scale
```
Each run writes `outputs/<seq>_est.txt` (KITTI pose format) and `outputs/<seq>_trajectory.png`.

## References

## Future work
