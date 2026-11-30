"""V1 YOLO-pose training curves for the report."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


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

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10,
                         "savefig.dpi": 180,
                         "axes.spines.top": False,
                         "axes.spines.right": False})
    rows = []
    with open(args.csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    ep = [int(float(r["epoch"])) for r in rows]

    def col(name):
        return [float(r[name]) for r in rows]

    args.out.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.1))
    axs[0].plot(ep, col("metrics/mAP50(B)"), label="bbox mAP50")
    axs[0].plot(ep, col("metrics/mAP50(P)"), label="pose mAP50")
    axs[0].plot(ep, col("metrics/mAP50-95(P)"), label="pose mAP50-95")
    axs[0].set_xlabel("epoch")
    axs[0].set_ylabel("mAP")
    axs[0].set_ylim(0, 1)
    axs[0].legend(fontsize=7)
    axs[0].set_title("V1 detection / pose")
    axs[1].plot(ep, col("train/box_loss"), label="train box")
    axs[1].plot(ep, col("val/box_loss"), label="val box")
    axs[1].plot(ep, col("train/pose_loss"), label="train pose")
    axs[1].plot(ep, col("val/pose_loss"), label="val pose")
    axs[1].set_xlabel("epoch")
    axs[1].set_ylabel("loss")
    axs[1].legend(fontsize=7)
    axs[1].set_title("V1 losses")
    fig.tight_layout()
    fig.savefig(args.out / "v1_training.png")
    plt.close(fig)
    print(f"saved {args.out / 'v1_training.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
