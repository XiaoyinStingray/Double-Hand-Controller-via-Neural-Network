"""Compare V2 sequence models on the official val and test splits.

Reads the metrics.json files written by scripts/eval_gesture.py and produces
a compact macro-F1 figure plus a JSON summary for the report.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.analysis.figure_style import PALETTE, apply, save  # noqa: E402

MODELS = ["mlp", "tcn", "transformer", "gru"]
LABELS = ["MLP", "TCN", "Transformer", "GRU"]


def load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval-root", type=Path, default=ROOT / "runs" / "eval")
    p.add_argument("--out", type=Path,
                   default=ROOT / "docs" / "report" / "figures")
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply()
    args.out.mkdir(parents=True, exist_ok=True)

    summary = {}
    for m in MODELS:
        summary[m] = {}
        for split in ("val", "test"):
            for source in ("gt", "mph"):
                d = load(args.eval_root / f"{m}_{source}_{split}" / "metrics.json")
                summary[m][f"{source}_{split}"] = {
                    "accuracy": d.get("accuracy"),
                    "macro_f1": d.get("macro_f1"),
                    "windows": d.get("windows"),
                }

    fig, axs = plt.subplots(1, 2, figsize=(6.7, 2.7), sharey=True)
    x = np.arange(len(MODELS))
    w = 0.36
    for ax, source, title in (
        (axs[0], "gt", "GT landmarks"),
        (axs[1], "mph", "MediaPipe landmarks"),
    ):
        val = [summary[m][f"{source}_val"]["macro_f1"] or 0 for m in MODELS]
        test = [summary[m][f"{source}_test"]["macro_f1"] or 0 for m in MODELS]
        ax.bar(x - w / 2, val, w, color=PALETTE["blue"], label="val")
        ax.bar(x + w / 2, test, w, color=PALETTE["orange"], label="test")
        for xi, v in zip(x - w / 2, val):
            ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=6)
        for xi, v in zip(x + w / 2, test):
            ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=6)
        ax.set_xticks(x)
        ax.set_xticklabels(LABELS, rotation=20, ha="right")
        ax.set_ylim(0, 0.75)
        ax.set_title(title)
        ax.grid(axis="y", color="#DDDDDD")
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("macro-F1")
    axs[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, args.out / "v2_test_comparison")

    (args.out / "v2_test_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"saved {args.out / 'v2_test_comparison.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
