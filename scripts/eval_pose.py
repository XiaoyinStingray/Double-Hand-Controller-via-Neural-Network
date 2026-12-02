"""Evaluate a YOLO-pose checkpoint on a split and save a JSON summary.

Example:
    python scripts/eval_pose.py --split test --out runs/eval/pose_test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path,
                   default=ROOT / "runs" / "pose" / "full" / "best.pt")
    p.add_argument("--data", type=Path,
                   default=ROOT / "data" / "pose" / "pose.yaml")
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    model = YOLO(str(args.model))
    metrics = model.val(
        data=str(args.data),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        plots=False,
        verbose=True,
    )

    out = args.out or (ROOT / "runs" / "eval" / f"pose_{args.split}")
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "model": str(args.model),
        "data": str(args.data),
        "split": args.split,
        "imgsz": args.imgsz,
        "results_dict": {k: float(v) for k, v in metrics.results_dict.items()},
        "speed_ms": {k: float(v) for k, v in metrics.speed.items()},
    }
    (out / "metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["results_dict"], indent=2))
    print(f"saved {out / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
