"""Evaluate IPN-only / S1-adapted models on a self-collected session (S2/S3).

Example after recording S2:
    python scripts/build_self_dataset.py --session S2 --split-name val \
        --out data/self/gesture_s2
    python scripts/eval_cross_session.py --data data/self/gesture_s2 --tag s2

Outputs runs/eval/cross_<tag>/summary.json/md/tex and
docs/report/figures/<tag>_domain.pdf.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analysis.figure_style import PALETTE, apply, save  # noqa: E402
from scripts.analysis.s1_figures import per_class_f1  # noqa: E402

PY = sys.executable


def run_eval(checkpoint: Path, data: Path, out: Path):
    if (out / "metrics.json").exists() and (out / "preds.npz").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    cmd = [PY, str(ROOT / "scripts" / "eval_gesture.py"),
           "--checkpoint", str(checkpoint), "--data", str(data),
           "--split", "val", "--out", str(out)]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def load_eval(out: Path):
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    p = np.load(out / "preds.npz")
    return m, p["y_true"].astype(int), p["y_pred"].astype(int)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--tag", default="s2")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--ipn", type=Path,
                   default=ROOT / "runs" / "gesture_gru" / "best.pt")
    p.add_argument("--s1", type=Path,
                   default=ROOT / "runs" / "gesture_gru_s1" / "best.pt")
    p.add_argument("--fold-glob", default="runs/gesture_gru_s1_fold*/best.pt")
    p.add_argument("--meta", type=Path, default=ROOT / "data" / "gesture" / "meta.json")
    p.add_argument("--fig-dir", type=Path,
                   default=ROOT / "docs" / "report" / "figures")
    args = p.parse_args()

    out_root = args.out or (ROOT / "runs" / "eval" / f"cross_{args.tag}")
    out_root.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads(args.meta.read_text(encoding="utf-8"))
    names = [meta["classes"][str(i)] for i in range(len(meta["classes"]))]
    n = len(names)

    models = [("ipn_only", args.ipn), ("s1_full", args.s1)]
    folds = sorted(ROOT.glob(args.fold_glob))
    for i, ckpt in enumerate(folds):
        models.append((f"s1_fold{i}", ckpt))

    results = {}
    for name, ckpt in models:
        out = out_root / name
        run_eval(ckpt, args.data, out)
        m, y, pred = load_eval(out)
        results[name] = {
            "checkpoint": str(ckpt),
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "weighted_f1": m["weighted_f1"],
            "windows": m["windows"],
            "per_class_f1": per_class_f1(y, pred, n).tolist(),
        }

    fold_names = [f"s1_fold{i}" for i in range(len(folds))]
    fold_metrics = {
        key: {
            "mean": float(np.mean([results[f][key] for f in fold_names])),
            "std": float(np.std([results[f][key] for f in fold_names])),
        }
        for key in ("accuracy", "macro_f1", "weighted_f1")
    } if fold_names else None
    fold_per_class = (np.asarray([results[f]["per_class_f1"] for f in fold_names])
                      if fold_names else None)

    summary = {
        "tag": args.tag,
        "data": str(args.data),
        "models": results,
        "s1_fold_aggregate": fold_metrics,
    }
    (out_root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "| 模型 | acc | macro-F1 | weighted-F1 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, label in (("ipn_only", "IPN-only"), ("s1_full", "S1 full")):
        r = results[name]
        md.append(f"| {label} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | "
                  f"{r['weighted_f1']:.4f} |")
    if fold_metrics:
        f = fold_metrics
        md.append(
            f"| S1 5-fold | {f['accuracy']['mean']:.4f}±{f['accuracy']['std']:.4f} | "
            f"{f['macro_f1']['mean']:.4f}±{f['macro_f1']['std']:.4f} | "
            f"{f['weighted_f1']['mean']:.4f}±{f['weighted_f1']['std']:.4f} |")
    (out_root / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    tex = [
        r"\begin{tabular}{lrrr}", r"\toprule",
        r"模型 & acc & macro-F1 & weighted-F1 \\", r"\midrule",
    ]
    for name, label in (("ipn_only", "IPN-only"), ("s1_full", "S1 full")):
        r = results[name]
        tex.append(f"{label} & {r['accuracy']:.4f} & {r['macro_f1']:.4f} & "
                   f"{r['weighted_f1']:.4f} \\\\")
    if fold_metrics:
        f = fold_metrics
        tex.append(
            f"S1 5-fold & {f['accuracy']['mean']:.4f}$\\pm${f['accuracy']['std']:.4f} & "
            f"{f['macro_f1']['mean']:.4f}$\\pm${f['macro_f1']['std']:.4f} & "
            f"{f['weighted_f1']['mean']:.4f}$\\pm${f['weighted_f1']['std']:.4f} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (out_root / "summary.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        apply()
        fig = plt.figure(figsize=(6.8, 3.4))
        gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.55], wspace=0.40)
        ax0 = fig.add_subplot(gs[0, 0])
        ax1 = fig.add_subplot(gs[0, 1])

        labels = ["IPN-only", "S1 full", "S1 5-fold"]
        vals = [results["ipn_only"]["macro_f1"], results["s1_full"]["macro_f1"]]
        errs = [0.0, 0.0]
        if fold_metrics:
            vals.append(fold_metrics["macro_f1"]["mean"])
            errs.append(fold_metrics["macro_f1"]["std"])
        x = np.arange(len(vals))
        colors = [PALETTE["orange"], PALETTE["blue"], PALETTE["green"]][:len(vals)]
        ax0.bar(x, vals, color=colors, width=0.6, yerr=errs,
                error_kw={"elinewidth": 0.8, "capsize": 2})
        for xi, v in zip(x, vals):
            ax0.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=7)
        ax0.set_xticks(x)
        ax0.set_xticklabels(labels, rotation=15, ha="right")
        ax0.set_ylim(0, max(0.75, max(vals) + 0.1))
        ax0.set_ylabel("macro-F1")
        ax0.set_title(f"{args.tag.upper()} cross-session")
        ax0.grid(axis="y", color="#DDDDDD")
        ax0.grid(axis="x", visible=False)

        y = np.arange(n)
        h = 0.36
        base = np.asarray(results["ipn_only"]["per_class_f1"])
        s1 = np.asarray(results["s1_full"]["per_class_f1"])
        ax1.barh(y + h / 2, base, h, color=PALETTE["orange"], label="IPN-only")
        ax1.barh(y - h / 2, s1, h, color=PALETTE["blue"], label="S1 fine-tuned")
        ax1.set_yticks(y)
        ax1.set_yticklabels(names)
        ax1.invert_yaxis()
        ax1.set_xlim(0, 1.0)
        ax1.set_xlabel("F1")
        ax1.set_title(f"Per-class F1 on {args.tag.upper()}")
        ax1.grid(axis="x", color="#DDDDDD")
        ax1.grid(axis="y", visible=False)
        ax1.legend(frameon=False, loc="lower right")
        fig.tight_layout()
        save(fig, args.fig_dir / f"{args.tag}_domain")
    except Exception as exc:
        print(f"[warn] figure failed: {exc}")

    print(f"saved {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
