"""Build V2 windows from self-collected clips using the V1 tracker/features.

Input: data/self/<session>/labels.csv + class videos produced by record_self.py.
Output: frames_<split>.npy, offsets_<split>.npy, windows_<split>.npz, meta.json,
so GestureWindowDataset and train_gesture.py can consume it directly.

Usage:
    python scripts/build_self_dataset.py --session S1 --split-name train \
        --out data/self/gesture_s1
    python scripts/build_self_dataset.py --session S2 --split-name val \
        --out data/self/gesture_s2
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features.hand_features import TrackFeatureState  # noqa: E402
from src.tracking.simple_tracker import (  # noqa: E402
    HandObservation, SimpleHandTracker,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT / "data" / "self")
    p.add_argument("--session", default="S1")
    p.add_argument("--split-name", default="train")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "self" / "gesture_s1")
    p.add_argument("--meta", type=Path, default=ROOT / "data" / "gesture" / "meta.json")
    p.add_argument("--model", type=Path,
                   default=ROOT / "runs" / "pose" / "full" / "best.pt")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--max-clips", type=int, default=0)
    p.add_argument("--device", default="0")
    args = p.parse_args()

    from ultralytics import YOLO

    meta = json.loads(args.meta.read_text(encoding="utf-8"))
    classes = [meta["classes"][str(i)] for i in range(len(meta["classes"]))]
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    T = int(meta["T"])

    session_dir = args.root / args.session
    labels_path = session_dir / "labels.csv"
    if not labels_path.exists():
        raise SystemExit(f"missing {labels_path}")
    rows = list(csv.DictReader(labels_path.open(encoding="utf-8")))
    if args.max_clips:
        rows = rows[:args.max_clips]
    if not rows:
        raise SystemExit("empty labels.csv")

    model = YOLO(str(args.model))
    args.out.mkdir(parents=True, exist_ok=True)
    frames_all = []
    offsets = []
    win_video, win_start, win_center, win_label = [], [], [], []
    n_frames_total = 0
    n_skipped = 0
    t0 = time.perf_counter()

    for ci, row in enumerate(rows):
        cls = row["class"]
        if cls not in cls_to_idx:
            n_skipped += 1
            continue
        path = args.root / row["file"]
        import cv2
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            print(f"[warn] cannot open {path}")
            n_skipped += 1
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        tracker = SimpleHandTracker(max_tracks=2, min_hits=1, max_age=0.5)
        state = TrackFeatureState(T=T)
        feats = []
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = idx / fps
            res = model.predict(frame, imgsz=640, conf=args.conf,
                                device=args.device, verbose=False)[0]
            obs = []
            if res.boxes is not None and len(res.boxes) > 0 and res.keypoints is not None:
                boxes = res.boxes.xyxy.cpu().numpy()
                scores = res.boxes.conf.cpu().numpy()
                kpts = res.keypoints.xy.cpu().numpy()
                kconf = getattr(res.keypoints, "conf", None)
                if kconf is not None:
                    kconf = kconf.cpu().numpy()
                for bi, (box, score, kp) in enumerate(zip(boxes, scores, kpts)):
                    x1, y1, x2, y2 = box
                    bw, bh = x2 - x1, y2 - y1
                    if bw < 20 or bh < 20:
                        continue
                    if bw / max(bh, 1e-6) < 0.25 or bw / max(bh, 1e-6) > 3.5:
                        continue
                    if kconf is not None:
                        if float(kconf[bi].mean()) < 0.30:
                            continue
                    inside = ((kp[:, 0] >= x1) & (kp[:, 0] <= x2) &
                              (kp[:, 1] >= y1) & (kp[:, 1] <= y2)).mean()
                    if inside < 0.55:
                        continue
                    obs.append(HandObservation(box, kp, float(score)))
            tracks = tracker.update(obs, now)
            if tracks:
                # same policy as training: two hands -> rightmost; one -> by x half
                if len(tracks) >= 2:
                    tr = max(tracks, key=lambda t: (t.box[0] + t.box[2]) / 2)
                    side = "Right"
                else:
                    tr = tracks[0]
                    cx = (tr.box[0] + tr.box[2]) / 2
                    side = "Right" if cx >= frame.shape[1] / 2 else "Left"
                feat = state.update(tr.kpts, side, now)
            else:
                feat = None
            if feat is None:
                feats.append(np.zeros(85, np.float32))
            else:
                feats.append(feat.vector())
            idx += 1
        cap.release()

        if len(feats) < T:
            n_skipped += 1
            continue
        base = len(frames_all)
        frames_all.extend(feats)
        offsets.append(n_frames_total)
        n_frames_total += len(feats)
        label = cls_to_idx[cls]
        for s in range(0, len(feats) - T + 1, args.stride):
            win_video.append(len(offsets) - 1)
            win_start.append(s)
            win_center.append(s + T // 2)
            win_label.append(label)
        if (ci + 1) % 10 == 0:
            print(f"  clips {ci + 1}/{len(rows)} | frames {n_frames_total} | "
                  f"windows {len(win_label)} | {time.perf_counter() - t0:.0f}s")

    if not win_label:
        raise SystemExit("no windows produced")

    frames = np.asarray(frames_all, dtype=np.float32)
    np.save(args.out / f"frames_{args.split_name}.npy", frames)
    np.save(args.out / f"offsets_{args.split_name}.npy", np.asarray(offsets, np.int64))
    np.savez(args.out / f"windows_{args.split_name}.npz",
             video_idx=np.asarray(win_video, np.int32),
             start=np.asarray(win_start, np.int64),
             center=np.asarray(win_center, np.int64),
             label=np.asarray(win_label, np.int16))

    counts = np.bincount(np.asarray(win_label), minlength=len(classes))
    weights = len(win_label) / np.maximum(len(classes) * counts, 1)
    np.save(args.out / f"class_weights_{args.split_name}.npy", weights)
    out_meta = dict(meta)
    out_meta.update({
        "source": f"self:{args.session}",
        "T": T,
        "stride": args.stride,
        "feature_dim": 85,
        "clips": len(offsets),
        "windows": int(len(win_label)),
        "skipped": int(n_skipped),
        "class_counts": {classes[i]: int(c) for i, c in enumerate(counts)},
    })
    (args.out / "meta.json").write_text(json.dumps(out_meta, indent=2),
                                        encoding="utf-8")
    print(f"saved {args.out} | clips {len(offsets)} | frames {len(frames)} | "
          f"windows {len(win_label)} | skipped {n_skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
