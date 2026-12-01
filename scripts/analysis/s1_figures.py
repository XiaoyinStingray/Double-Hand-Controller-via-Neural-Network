"""S1 domain-adaptation figure: summary metrics and per-class F1.

Reads the baseline (IPN-only) and S1 fine-tuned predictions on the held-out
S1 reps (14-15), then writes a two-panel vector figure for the report.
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


def per_class_f1(y_true, y_pred, n_classes):
    out = []
    for i in range(n_classes):
        tp = int(((y_pred == i) & (y_true == i)).sum())
        fp = int(((y_pred == i) & (y_true != i)).sum())
        fn = int(((y_pred != i) & (y_true == i)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        out.append(2 * prec * rec / max(prec + rec, 1e-9))
    return np.asarray(out, np.float64)


def load_metrics(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path,
                   default=ROOT / "runs" / "eval" / "gru_s1_val_baseline")
    p.add_argument("--ft", type=Path,
                   default=ROOT / "runs" / "eval" / "gru_s1_val_ft")
    p.add_argument("--meta", type=Path, default=ROOT / "data" / "gesture" / "meta.json")
    p.add_argument("--out", type=Path,
                   default=ROOT / "docs" / "report" / "figures")
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply()
    meta = json.loads(args.meta.read_text(encoding="utf-8"))
    names = [meta["classes"][str(i)] for i in range(len(meta["classes"]))]
    n = len(names)

    base_metrics = load_metrics(args.base / "metrics.json")
    ft_metrics = load_metrics(args.ft / "metrics.json")
    base = np.load(args.base / "preds.npz")
    ft = np.load(args.ft / "preds.npz")
    yb, pb = base["y_true"].astype(int), base["y_pred"].astype(int)
    yf, pf = ft["y_true"].astype(int), ft["y_pred"].astype(int)
    f1b = per_class_f1(yb, pb, n)
    f1f = per_class_f1(yf, pf, n)

    fig = plt.figure(figsize=(6.8, 3.45))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.55], wspace=0.38)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])

    metrics = ["accuracy", "macro-F1", "weighted-F1"]
    keys = ["accuracy", "macro_f1", "weighted_f1"]
    bvals = np.array([base_metrics[k] for k in keys])
    fvals = np.array([ft_metrics[k] for k in keys])
    y = np.arange(len(metrics))
    h = 0.34
    ax0.barh(y + h / 2, bvals, h, color=PALETTE["orange"], label="IPN-only")
    ax0.barh(y - h / 2, fvals, h, color=PALETTE["blue"], label="S1 fine-tuned")
    ax0.set_yticks(y)
    ax0.set_yticklabels(metrics)
    ax0.invert_yaxis()
    ax0.set_xlim(0, 1.0)
    ax0.set_xlabel("score")
    ax0.set_title("S1 held-out (reps 14-15)")
    ax0.grid(axis="x", color="#DDDDDD")
    ax0.grid(axis="y", visible=False)
    ax0.legend(loc="lower right", frameon=False)
    for yi, v in zip(y + h / 2, bvals):
        ax0.text(v + 0.015, yi, f"{v:.2f}", va="center", fontsize=6.5)
    for yi, v in zip(y - h / 2, fvals):
        ax0.text(v + 0.015, yi, f"{v:.2f}", va="center", fontsize=6.5)

    y = np.arange(n)
    ax1.barh(y + h / 2, f1b, h, color=PALETTE["orange"], label="IPN-only")
    ax1.barh(y - h / 2, f1f, h, color=PALETTE["blue"], label="S1 fine-tuned")
    ax1.set_yticks(y)
    ax1.set_yticklabels(names)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 1.0)
    ax1.set_xlabel("F1")
    ax1.set_title("Per-class F1 on S1 held-out")
    ax1.grid(axis="x", color="#DDDDDD")
    ax1.grid(axis="y", visible=False)
    for yi, v in zip(y - h / 2, f1f):
        ax1.text(v + 0.012, yi, f"{v:.2f}", va="center", fontsize=5.8)

    fig.tight_layout()
    save(fig, args.out / "s1_domain")
    print(json.dumps({
        "baseline": {"acc": base_metrics["accuracy"],
                     "macro_f1": base_metrics["macro_f1"]},
        "fine_tuned": {"acc": ft_metrics["accuracy"],
                       "macro_f1": ft_metrics["macro_f1"]},
        "per_class_f1": {name: [float(a), float(b)]
                         for name, a, b in zip(names, f1b, f1f)},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
