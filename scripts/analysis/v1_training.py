"""V1 YOLO-pose training curves for the report."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.analysis.figure_style import PALETTE, apply, save  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path,
                   default=ROOT / "runs" / "pose" / "full" / "results.csv")
    p.add_argument("--out", type=Path,
                   default=ROOT / "docs" / "report" / "figures")
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply()
    rows = []
    with open(args.csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    ep = [int(float(r["epoch"])) for r in rows]

    def col(name):
        return [float(r[name]) for r in rows]

    fig, axs = plt.subplots(1, 2, figsize=(6.7, 2.75))
    axs[0].plot(ep, col("metrics/mAP50(B)"), color=PALETTE["blue"],
                label="bbox mAP50")
    axs[0].plot(ep, col("metrics/mAP50(P)"), color=PALETTE["orange"],
                label="pose mAP50")
    axs[0].plot(ep, col("metrics/mAP50-95(P)"), color=PALETTE["green"],
                label="pose mAP50-95")
    axs[0].set_xlabel("epoch")
    axs[0].set_ylabel("mAP")
    axs[0].set_ylim(0, 1)
    axs[0].legend(loc="lower right")
    axs[0].set_title("V1 detection / pose")

    axs[1].plot(ep, col("train/box_loss"), color=PALETTE["blue"],
                label="train box")
    axs[1].plot(ep, col("val/box_loss"), color=PALETTE["blue"],
                ls="--", alpha=0.75, label="val box")
    axs[1].plot(ep, col("train/pose_loss"), color=PALETTE["orange"],
                label="train pose")
    axs[1].plot(ep, col("val/pose_loss"), color=PALETTE["orange"],
                ls="--", alpha=0.75, label="val pose")
    axs[1].set_xlabel("epoch")
    axs[1].set_ylabel("loss")
    axs[1].legend(loc="upper right")
    axs[1].set_title("V1 losses")
    fig.tight_layout()
    save(fig, args.out / "v1_training")
    print(f"saved {args.out / 'v1_training.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
