"""V2 GRU figures: per-class F1, confusion, training, timeline, models."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT))

from scripts.analysis.figure_style import (  # noqa: E402
    CLASS_CMAP, CLASS_COLORS, PALETTE, apply, save,
)


def load_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def per_class(y_true, y_pred, names):
    out = {}
    for i, name in enumerate(names):
        tp = int(((y_pred == i) & (y_true == i)).sum())
        fp = int(((y_pred == i) & (y_true != i)).sum())
        fn = int(((y_pred != i) & (y_true == i)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        out[name] = {"precision": prec, "recall": rec, "f1": f1,
                     "support": int((y_true == i).sum())}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preds", type=Path,
                   default=ROOT / "runs" / "eval" / "gru_gt_val" / "preds.npz")
    p.add_argument("--meta", type=Path, default=ROOT / "data" / "gesture" / "meta.json")
    p.add_argument("--history", type=Path,
                   default=ROOT / "runs" / "gesture_gru_ce" / "history.csv")
    p.add_argument("--out", type=Path,
                   default=ROOT / "docs" / "report" / "figures")
    p.add_argument("--timeline-windows", type=int, default=280)
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from scipy.ndimage import uniform_filter1d

    apply()
    args.out.mkdir(parents=True, exist_ok=True)
    meta = json.loads(args.meta.read_text(encoding="utf-8"))
    names = [meta["classes"][str(i)] for i in range(len(meta["classes"]))]
    val_videos = meta["splits"]["val"]["videos"]
    data = np.load(args.preds)
    y_true = data["y_true"].astype(int)
    y_pred = data["y_pred"].astype(int)
    probs = data["probs"].astype(np.float32)
    video_idx = data["video_idx"].astype(int)
    center = data["center"].astype(float)

    metrics = per_class(y_true, y_pred, names)
    macro = float(np.mean([v["f1"] for v in metrics.values()]))
    result = {"macro_f1_recomputed": macro, "per_class": metrics}

    # horizontal per-class F1
    fig, ax = plt.subplots(figsize=(5.8, 3.5))
    vals = [metrics[n]["f1"] for n in names]
    ypos = np.arange(len(names))
    colors = [PALETTE["red"] if v < 0.5 else PALETTE["blue"] for v in vals]
    ax.barh(ypos, vals, color=colors, height=0.72)
    ax.set_yticks(ypos)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("F1")
    ax.grid(axis="x", color="#DDDDDD")
    ax.grid(axis="y", visible=False)
    ax.set_title("V2 GRU per-class F1 (val, GT landmarks)")
    for y, v in zip(ypos, vals):
        ax.text(v + 0.015, y, f"{v:.2f}", va="center", fontsize=7)
    save(fig, args.out / "v2_class_f1")

    # normalized confusion
    cm = np.zeros((len(names), len(names)), np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    row = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.5, 4.7))
    im = ax.imshow(row, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=60, ha="right", fontsize=7)
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("V2 confusion (row-normalized, val)")
    ax.grid(False)
    for i in range(len(names)):
        for j in range(len(names)):
            if row[i, j] >= 0.05:
                ax.text(j, i, f"{row[i, j]:.2f}", ha="center", va="center",
                        fontsize=5.5,
                        color="white" if row[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save(fig, args.out / "v2_confusion")

    # training curves: unweighted CE vs the weighted training criterion
    hist = []
    with open(args.history, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            hist.append({k: float(v) for k, v in r.items()})
    if hist:
        ep = np.array([h["epoch"] for h in hist])
        val_ce = np.array([h.get("val_ce_unweighted", h["val_loss"]) for h in hist])
        val_w = np.array([h["val_loss"] for h in hist])
        train_ce = np.array([h.get("train_ce_unweighted", np.nan) for h in hist])
        val_f1 = np.array([h["val_f1"] for h in hist])
        train_f1 = np.array([h["train_f1"] for h in hist])
        best = int(np.argmax(val_f1))

        fig, axs = plt.subplots(1, 2, figsize=(6.7, 2.85))
        axs[0].plot(ep, val_ce, color=PALETTE["blue"], label="val CE (unweighted)")
        axs[0].plot(ep, val_w, "--", color=PALETTE["gray"],
                    label="val weighted criterion")
        if np.isfinite(train_ce).any():
            axs[0].plot(ep, train_ce, ":", color=PALETTE["sky"],
                        label="train CE (unweighted)")
        axs[0].axvline(ep[best], color=PALETTE["red"], lw=0.9, ls=":")
        axs[0].set_xlabel("epoch")
        axs[0].set_ylabel("loss")
        axs[0].set_title("GRU loss")
        axs[0].legend(loc="best")
        axs[0].set_ylim(0.8, max(2.45, float(val_w.max()) + 0.1))

        axs[1].plot(ep, train_f1, color=PALETTE["sky"], label="train")
        axs[1].plot(ep, val_f1, color=PALETTE["blue"], label="val")
        axs[1].axvline(ep[best], color=PALETTE["red"], lw=0.9, ls=":")
        axs[1].scatter([ep[best]], [val_f1[best]], color=PALETTE["red"], zorder=5)
        axs[1].annotate(f"best {val_f1[best]:.3f} @ {int(ep[best])}",
                        (ep[best], val_f1[best]),
                        xytext=(-55, 12), textcoords="offset points",
                        fontsize=7, color=PALETTE["red"])
        axs[1].set_xlabel("epoch")
        axs[1].set_ylabel("macro-F1")
        axs[1].set_title("GRU macro-F1")
        axs[1].legend(loc="lower right")
        axs[1].set_ylim(0.4, 1.0)
        fig.tight_layout()
        save(fig, args.out / "v2_training")

    # model comparison GT vs MediaPipe
    models = ["mlp", "tcn", "transformer", "gru"]
    labels = ["MLP", "TCN", "Transformer", "GRU"]
    gt, mph = [], []
    for m in models:
        a = load_json(ROOT / "runs" / "eval" / f"{m}_gt_val" / "metrics.json") or {}
        b = load_json(ROOT / "runs" / "eval" / f"{m}_mph_val" / "metrics.json") or {}
        gt.append(float(a.get("macro_f1", 0)))
        mph.append(float(b.get("macro_f1", 0)))
    if any(gt):
        fig, ax = plt.subplots(figsize=(6.2, 2.6))
        x = np.arange(len(models))
        w = 0.36
        ax.barh(x + w / 2, gt, w, color=PALETTE["blue"], label="GT landmarks")
        ax.barh(x - w / 2, mph, w, color=PALETTE["orange"], label="MediaPipe")
        ax.set_yticks(x)
        ax.set_yticklabels(labels)
        ax.set_xlim(0, 0.75)
        ax.set_xlabel("macro-F1")
        ax.set_title("Sequence models (val)")
        ax.legend(ncol=1, loc="upper left", bbox_to_anchor=(1.01, 1.0),
                  frameon=False, borderaxespad=0)
        ax.grid(axis="x", color="#DDDDDD")
        ax.grid(axis="y", visible=False)
        for xi, v in zip(x + w / 2, gt):
            ax.text(v + 0.01, xi, f"{v:.2f}", va="center", fontsize=6.5)
        for xi, v in zip(x - w / 2, mph):
            ax.text(v + 0.01, xi, f"{v:.2f}", va="center", fontsize=6.5)
        save(fig, args.out / "v2_model_comparison")

    # class distribution
    counts = np.bincount(y_true, minlength=len(names))
    fig, ax = plt.subplots(figsize=(5.8, 2.2))
    ax.barh(np.arange(len(names)), counts, color=PALETTE["green"], height=0.7)
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("windows (log)")
    ax.set_title("Val window distribution")
    ax.grid(axis="x", color="#DDDDDD")
    ax.grid(axis="y", visible=False)
    save(fig, args.out / "v2_class_distribution")

    # timeline: choose a video with many GT transitions and a dense segment
    best_video, best_start = None, 0
    best_score = -1
    seg_len = args.timeline_windows
    for v in np.unique(video_idx):
        idx = np.where(video_idx == v)[0]
        idx = idx[np.argsort(center[idx])]
        yt = y_true[idx]
        trans = np.concatenate([[0], (yt[1:] != yt[:-1]).astype(int)])
        if len(yt) <= seg_len:
            score = int(trans.sum())
            start = 0
        else:
            csum = np.convolve(trans, np.ones(seg_len, np.int32), "valid")
            start = int(np.argmax(csum))
            score = int(csum[start])
        if score > best_score:
            best_score = score
            best_video = v
            best_start = start
    idx = np.where(video_idx == best_video)[0]
    idx = idx[np.argsort(center[idx])]
    idx = idx[best_start:best_start + seg_len]
    yt, yp = y_true[idx], y_pred[idx]
    sm = uniform_filter1d(probs[idx], size=9, axis=0, mode="nearest")
    yps = sm.argmax(axis=1)
    t = center[idx] / 30.0

    fig, axs = plt.subplots(2, 1, figsize=(6.7, 3.4), sharex=True,
                            gridspec_kw={"height_ratios": [1.35, 1]})
    axs[0].imshow(np.vstack([yt, yps]), aspect="auto", interpolation="nearest",
                  cmap=CLASS_CMAP, vmin=-0.5, vmax=14.5,
                  extent=[t[0], t[-1], 1.5, -0.5])
    axs[0].set_yticks([0, 1])
    axs[0].set_yticklabels(["GT", "pred"])
    axs[0].set_title(f"V2 continuous timeline: val video #"
                     f"{best_video} ({val_videos[best_video]})")
    axs[0].grid(False)
    cbar = fig.colorbar(plt.cm.ScalarMappable(
        norm=Normalize(-0.5, 14.5), cmap=CLASS_CMAP), ax=axs[0],
        ticks=range(len(names)), fraction=0.035, pad=0.02)
    cbar.ax.set_yticklabels(names, fontsize=6)

    conf = sm.max(axis=1)
    axs[1].plot(t, conf, color=PALETTE["blue"], lw=1.1)
    axs[1].fill_between(t, 0, conf, color=PALETTE["blue"], alpha=0.12)
    axs[1].set_ylim(0, 1)
    axs[1].set_ylabel("max prob")
    axs[1].set_xlabel("time (s)")
    axs[1].set_title("Prediction confidence (9-window smooth)", fontsize=8)
    fig.tight_layout()
    save(fig, args.out / "v2_timeline")
    result["timeline"] = {"video_idx": int(best_video),
                          "video": val_videos[best_video],
                          "start_window": int(best_start),
                          "windows": int(len(idx)),
                          "gt_transitions": int((yt[1:] != yt[:-1]).sum())}

    (args.out / "v2_metrics.json").write_text(json.dumps(result, indent=2),
                                                 encoding="utf-8")
    print(json.dumps({"macro_f1": macro,
                      "timeline": result["timeline"]}, indent=2))
    print(f"saved figures to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
