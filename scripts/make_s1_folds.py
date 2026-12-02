"""Create 5 repetition-based folds from the full S1 feature cache.

The full cache is data/self/gesture_s1 (225 clips, windows_train.npz).
Each fold holds out 3 repetitions per class (45 clips) and trains on the other
12 repetitions (180 clips). Frames/offsets are shared by hard link when
possible; only the window indices differ.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def link_or_copy(src: Path, dst: Path):
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path,
                   default=ROOT / "data" / "self" / "gesture_s1")
    p.add_argument("--labels", type=Path,
                   default=ROOT / "data" / "self" / "S1" / "labels.csv")
    p.add_argument("--out-root", type=Path,
                   default=ROOT / "data" / "self")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--reps", type=int, default=15)
    args = p.parse_args()

    rows = list(csv.DictReader(args.labels.open(encoding="utf-8")))
    if len(rows) != 225:
        raise SystemExit(f"expected 225 S1 clips, got {len(rows)}")
    reps = np.array([int(r["rep"]) for r in rows])
    if reps.min() != 1 or reps.max() != args.reps:
        raise SystemExit(f"unexpected reps: {reps.min()}..{reps.max()}")

    w = np.load(args.src / "windows_train.npz")
    video_idx = w["video_idx"]
    start, center, label = w["start"], w["center"], w["label"]
    frames_src = args.src / "frames_train.npy"
    offsets_src = args.src / "offsets_train.npy"
    meta = json.loads((args.src / "meta.json").read_text(encoding="utf-8"))
    n_classes = len(meta["classes"])

    for fold in range(args.folds):
        lo = fold * 3 + 1
        hi = lo + 2
        val_reps = set(range(lo, hi + 1))
        val_videos = np.where(np.isin(reps, list(val_reps)))[0]
        train_videos = np.where(~np.isin(reps, list(val_reps)))[0]
        out = args.out_root / f"s1_fold{fold}"
        out.mkdir(parents=True, exist_ok=True)

        for name, videos in (("train", train_videos), ("val", val_videos)):
            sel = np.where(np.isin(video_idx, videos))[0]
            np.savez(out / f"windows_{name}.npz",
                     video_idx=video_idx[sel], start=start[sel],
                     center=center[sel], label=label[sel])
            link_or_copy(frames_src, out / f"frames_{name}.npy")
            link_or_copy(offsets_src, out / f"offsets_{name}.npy")
            counts = np.bincount(label[sel], minlength=n_classes)
            weights = len(sel) / np.maximum(n_classes * counts, 1)
            np.save(out / f"class_weights_{name}.npy", weights)

        fold_meta = dict(meta)
        fold_meta.update({
            "source": f"self:S1 fold{fold}",
            "fold": fold,
            "val_reps": sorted(val_reps),
            "train_clips": int(len(train_videos)),
            "val_clips": int(len(val_videos)),
            "train_windows": int(np.isin(video_idx, train_videos).sum()),
            "val_windows": int(np.isin(video_idx, val_videos).sum()),
        })
        (out / "meta.json").write_text(
            json.dumps(fold_meta, indent=2, ensure_ascii=False),
            encoding="utf-8")
        print(f"fold{fold}: val reps {sorted(val_reps)} | "
              f"train {fold_meta['train_clips']} clips / "
              f"{fold_meta['train_windows']} windows | "
              f"val {fold_meta['val_clips']} clips / "
              f"{fold_meta['val_windows']} windows")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
