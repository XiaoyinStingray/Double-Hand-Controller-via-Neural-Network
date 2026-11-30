"""V2 GRU figures: per-class F1, confusion, training curves, timeline, models."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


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
                   default=ROOT / "runs" / "gesture_gru" / "history.csv")
    p.add_argument("--out", type=Path,
                   default=ROOT / "docs" / "report" / "figures")
    p.add_argument("--timeline-windows", type=int, default=280)
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import uniform_filter1d

    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "figure.dpi": 120, "savefig.dpi": 180, "axes.spines.top": False,
        "axes.spines.right": False,
    })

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

    # per-class F1
    fig, ax = plt.subplots(figsize=(9, 3.2))
    vals = [metrics[n]["f1"] for n in names]
    ax.bar(range(len(names)), vals, color="#2a7fb8")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1")
    ax.set_title("V2 GRU per-class F1 (val, GT landmarks)")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=6)
    fig.tight_layout()
    fig.savefig(args.out / "v2_class_f1.png")
    plt.close(fig)

    # normalized confusion
    cm = np.zeros((len(names), len(names)), np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    row = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    im = ax.imshow(row, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=60, ha="right", fontsize=7)
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("V2 confusion (row-normalized, val)")
    for i in range(len(names)):
        for j in range(len(names)):
            if row[i, j] >= 0.05:
                ax.text(j, i, f"{row[i, j]:.2f}", ha="center", va="center",
                        fontsize=5.5,
                        color="white" if row[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(args.out / "v2_confusion.png")
    plt.close(fig)

    # training curves
    hist = []
    with open(args.history, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            hist.append({k: float(v) for k, v in r.items()})
    if hist:
        ep = [h["epoch"] for h in hist]
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.1))
        axs[0].plot(ep, [h["train_loss"] for h in hist], label="train")
        axs[0].plot(ep, [h["val_loss"] for h in hist], label="val")
        axs[0].set_xlabel("epoch")
        axs[0].set_ylabel("loss")
        axs[0].legend()
        axs[0].set_title("GRU loss")
        axs[1].plot(ep, [h["train_f1"] for h in hist], label="train")
        axs[1].plot(ep, [h["val_f1"] for h in hist], label="val")
        axs[1].set_xlabel("epoch")
        axs[1].set_ylabel("macro-F1")
        axs[1].legend()
        axs[1].set_title("GRU macro-F1")
        fig.tight_layout()
        fig.savefig(args.out / "v2_training.png")
        plt.close(fig)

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
        x = np.arange(len(models))
        fig, ax = plt.subplots(figsize=(7, 3.1))
        ax.bar(x - 0.2, gt, 0.4, label="GT landmarks", color="#2a7fb8")
        ax.bar(x + 0.2, mph, 0.4, label="MediaPipe", color="#f0a23a")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 0.8)
        ax.set_ylabel("macro-F1")
        ax.set_title("Sequence models (val)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.out / "v2_model_comparison.png")
        plt.close(fig)

    # class distribution
    counts = np.bincount(y_true, minlength=len(names))
    fig, ax = plt.subplots(figsize=(9, 2.8))
    ax.bar(range(len(names)), counts, color="#6b9e6b")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yscale("log")
    ax.set_ylabel("windows (log)")
    ax.set_title("Val window distribution")
    fig.tight_layout()
    fig.savefig(args.out / "v2_class_distribution.png")
    plt.close(fig)

    # timeline: val video with most GT transitions, densest segment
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
    pr = probs[idx]
    sm = uniform_filter1d(pr, size=9, axis=0, mode="nearest")
    yps = sm.argmax(axis=1)
    t = center[idx] / 30.0
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.step(t, yt, where="mid", color="black", lw=1.6, label="GT")
    ax.step(t, yp, where="mid", color="#e07b39", lw=0.8, alpha=0.55,
            label="pred")
    ax.step(t, yps, where="mid", color="#2a7fb8", lw=1.2, label="pred smooth")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=6.5)
    ax.set_xlabel("time (s)")
    ax.set_title(f"V2 continuous timeline: val video #"
                 f"{best_video} ({val_videos[best_video]})")
    ax.legend(loc="upper right", ncol=3, fontsize=7)
    fig.tight_layout()
    fig.savefig(args.out / "v2_timeline.png")
    plt.close(fig)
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
