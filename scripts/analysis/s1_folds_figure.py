"""S1 5-fold (by repetition) domain-adaptation figure.

Reads runs/eval/gru_s1_fold{0..4} (fine-tuned) and
runs/eval/gru_s1_fold{0..4}_base (IPN-only), then reports mean +/- std.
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
from scripts.analysis.s1_figures import per_class_f1  # noqa: E402


def load_fold(root: Path):
    m = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    p = np.load(root / "preds.npz")
    return m, p


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval-root", type=Path, default=ROOT / "runs" / "eval")
    p.add_argument("--meta", type=Path, default=ROOT / "data" / "gesture" / "meta.json")
    p.add_argument("--out", type=Path,
                   default=ROOT / "docs" / "report" / "figures")
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply()
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    meta = json.loads(args.meta.read_text(encoding="utf-8"))
    names = [meta["classes"][str(i)] for i in range(len(meta["classes"]))]
    n = len(names)

    base_m, ft_m = [], []
    base_f1, ft_f1 = [], []
    for fold in range(5):
        bm, bp = load_fold(args.eval_root / f"gru_s1_fold{fold}_base")
        fm, fp = load_fold(args.eval_root / f"gru_s1_fold{fold}")
        base_m.append(bm)
        ft_m.append(fm)
        base_f1.append(per_class_f1(bp["y_true"].astype(int),
                                    bp["y_pred"].astype(int), n))
        ft_f1.append(per_class_f1(fp["y_true"].astype(int),
                                  fp["y_pred"].astype(int), n))
    base_f1 = np.asarray(base_f1)
    ft_f1 = np.asarray(ft_f1)

    def agg(metrics, key):
        vals = np.array([m[key] for m in metrics])
        return float(vals.mean()), float(vals.std())

    rows = ["accuracy", "macro_f1", "weighted_f1"]
    b_mean = np.array([agg(base_m, k)[0] for k in rows])
    b_std = np.array([agg(base_m, k)[1] for k in rows])
    f_mean = np.array([agg(ft_m, k)[0] for k in rows])
    f_std = np.array([agg(ft_m, k)[1] for k in rows])

    fig = plt.figure(figsize=(6.8, 3.45))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.55], wspace=0.40)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])

    labels = ["准确率", "宏平均 F1", "加权 F1"]
    y = np.arange(len(rows))
    h = 0.34
    ax0.barh(y + h / 2, b_mean, h, xerr=b_std, color=PALETTE["orange"],
             label="仅 IPN", error_kw={"elinewidth": 0.8, "capsize": 2})
    ax0.barh(y - h / 2, f_mean, h, xerr=f_std, color=PALETTE["blue"],
             label="自采微调", error_kw={"elinewidth": 0.8, "capsize": 2})
    ax0.set_yticks(y)
    ax0.set_yticklabels(labels)
    ax0.invert_yaxis()
    ax0.set_xlim(0, 1.0)
    ax0.set_xlabel("分数")
    ax0.set_title("自采手势集 5 折（均值 $\\pm$ 标准差）")
    ax0.grid(axis="x", color="#DDDDDD")
    ax0.grid(axis="y", visible=False)
    ax0.legend(loc="lower right", frameon=False)
    for yi, v, e in zip(y + h / 2, b_mean, b_std):
        ax0.text(v + e + 0.015, yi, f"{v:.2f}", va="center", fontsize=6.5)
    for yi, v, e in zip(y - h / 2, f_mean, f_std):
        ax0.text(v + e + 0.015, yi, f"{v:.2f}", va="center", fontsize=6.5)

    y = np.arange(n)
    bm, bs = base_f1.mean(axis=0), base_f1.std(axis=0)
    fm, fs = ft_f1.mean(axis=0), ft_f1.std(axis=0)
    ax1.barh(y + h / 2, bm, h, xerr=bs, color=PALETTE["orange"],
             label="仅 IPN", error_kw={"elinewidth": 0.8, "capsize": 2})
    ax1.barh(y - h / 2, fm, h, xerr=fs, color=PALETTE["blue"],
             label="自采微调", error_kw={"elinewidth": 0.8, "capsize": 2})
    ax1.set_yticks(y)
    ax1.set_yticklabels(names)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 1.0)
    ax1.set_xlabel("F1")
    ax1.set_title("自采留出集的逐类 F1（5 折）")
    ax1.grid(axis="x", color="#DDDDDD")
    ax1.grid(axis="y", visible=False)
    for yi, v, e in zip(y - h / 2, fm, fs):
        ax1.text(min(v + e + 0.012, 0.96), yi, f"{v:.2f}", va="center",
                 fontsize=5.8)

    fig.tight_layout()
    save(fig, args.out / "s1_domain_cv")

    result = {
        "folds": 5,
        "baseline": {k: {"mean": float(a), "std": float(b)}
                     for k, a, b in zip(rows, b_mean, b_std)},
        "fine_tuned": {k: {"mean": float(a), "std": float(b)}
                       for k, a, b in zip(rows, f_mean, f_std)},
        "per_class_f1": {
            name: {
                "base_mean": float(bm[i]), "base_std": float(bs[i]),
                "ft_mean": float(fm[i]), "ft_std": float(fs[i]),
            } for i, name in enumerate(names)
        },
    }
    (args.out / "s1_folds.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"saved {args.out / 's1_domain_cv.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
