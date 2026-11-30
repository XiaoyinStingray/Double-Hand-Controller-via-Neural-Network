"""V1 keypoint PCK and qualitative predictions on the val split.

The official YOLO metrics report pose mAP; this adds PCK@0.1/0.2 normalized by
the GT hand-box diagonal, per-keypoint error, and a 2x3 qualitative grid.

Usage:
    python scripts/analysis/v1_pose_metrics.py
    python scripts/analysis/v1_pose_metrics.py --max-images 200
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

KPT_NAMES = ["wrist", "thumb1", "thumb2", "thumb3", "thumb4",
             "index1", "index2", "index3", "index4",
             "middle1", "middle2", "middle3", "middle4",
             "ring1", "ring2", "ring3", "ring4",
             "pinky1", "pinky2", "pinky3", "pinky4"]
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def read_gt(path, w, h):
    hands = []
    if not path.exists():
        return hands
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5 + 21 * 3:
            continue
        cx, cy, bw, bh = map(float, parts[1:5])
        box = np.array([(cx - bw / 2) * w, (cy - bh / 2) * h,
                        (cx + bw / 2) * w, (cy + bh / 2) * h], np.float64)
        kpts = np.array(parts[5:5 + 63], np.float64).reshape(21, 3)
        kpts[:, 0] *= w
        kpts[:, 1] *= h
        hands.append({"box": box, "kpts": kpts})
    return hands


def draw_hand(img, kpts, box, color, label=None):
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    pts = kpts.astype(int)
    for a, b in CONNECTIONS:
        cv2.line(img, tuple(pts[a]), tuple(pts[b]), color, 1, cv2.LINE_AA)
    for p in pts:
        cv2.circle(img, tuple(p), 2, color, -1)
    if label:
        cv2.putText(img, label, (x1, max(14, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path,
                   default=ROOT / "runs" / "pose" / "full" / "best.pt")
    p.add_argument("--images", type=Path,
                   default=ROOT / "data" / "pose_bundle" / "images" / "val")
    p.add_argument("--labels", type=Path,
                   default=ROOT / "data" / "pose_bundle" / "labels" / "val")
    p.add_argument("--out", type=Path,
                   default=ROOT / "docs" / "report" / "figures")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--match-iou", type=float, default=0.5)
    p.add_argument("--max-images", type=int, default=0)
    p.add_argument("--device", default="0")
    p.add_argument("--qualitative", type=int, default=6)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.model))
    images = sorted(args.images.rglob("*.jpg"))
    if args.max_images:
        images = images[:args.max_images]
    if not images:
        raise SystemExit(f"no images under {args.images}")

    ns = {"0.1": 0, "0.2": 0, "0.3": 0}
    total = 0
    gt_hands = 0
    matched = 0
    missed = 0
    per_kpt = np.zeros((21, 2), np.float64)   # sum sq / count
    per_kpt_n = np.zeros(21, np.int64)
    qual = []          # (score, image, gt_kpts, gt_box, pred_kpts, pred_box, iou)
    qual_videos = set()

    for i, img_path in enumerate(images):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        rel = img_path.relative_to(args.images)
        gt = read_gt(args.labels / rel.with_suffix(".txt"), w, h)
        if not gt:
            continue
        res = model.predict(img, imgsz=640, conf=args.conf,
                            device=args.device, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0 or res.keypoints is None:
            missed += len(gt)
            gt_hands += len(gt)
            continue
        pb = res.boxes.xyxy.cpu().numpy()
        pk = res.keypoints.xy.cpu().numpy()

        # greedy IoU matching (max 2 hands is enough)
        used = set()
        pairs = []
        for gi, g in enumerate(gt):
            best, best_iou = -1, args.match_iou
            for pi in range(len(pb)):
                if pi in used:
                    continue
                v = iou(g["box"], pb[pi])
                if v >= best_iou:
                    best, best_iou = pi, v
            if best >= 0:
                used.add(best)
                pairs.append((gi, best, best_iou))
            else:
                missed += 1
        gt_hands += len(gt)
        matched += len(pairs)
        if not pairs:
            continue

        for gi, pi, v in pairs:
            g = gt[gi]
            diag = float(np.linalg.norm(g["box"][2:] - g["box"][:2]))
            diag = max(diag, 1.0)
            gp = g["kpts"][:, :2]
            pp = pk[pi]
            d = np.linalg.norm(pp - gp, axis=1) / diag
            vis = g["kpts"][:, 2] > 0
            total += int(vis.sum())
            for a in ns:
                ns[a] += int((d[vis] <= float(a)).sum())
            per_kpt[vis, 0] += (d[vis] ** 2)
            per_kpt_n[vis] += 1
            if v >= 0.80 and len(gt) == 1 and img_path.parent.name not in qual_videos:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                score = sharp * v
                qual.append((score, img.copy(), g["kpts"][:, :2].copy(),
                             g["box"].copy(), pp.copy(), pb[pi].copy(), v))
                qual_videos.add(img_path.parent.name)

        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(images)}")

    if total == 0:
        raise SystemExit("no matched keypoints")
    rmse = np.sqrt(per_kpt[:, 0] / np.maximum(per_kpt_n, 1))
    result = {
        "model": str(args.model),
        "images": len(images),
        "gt_hands": int(gt_hands),
        "matched_hands": int(matched),
        "missed_gt": int(missed),
        "detection_recall": float(matched / max(1, matched + missed)),
        "conf": args.conf,
        "match_iou": args.match_iou,
        "keypoints": int(total),
        "pck@0.1": float(ns["0.1"] / total),
        "pck@0.2": float(ns["0.2"] / total),
        "pck@0.3": float(ns["0.3"] / total),
        "mean_norm_rmse": float(np.sqrt(((per_kpt[:, 0] / np.maximum(per_kpt_n, 1)).mean()))),
        "per_keypoint_rmse": {KPT_NAMES[k]: float(rmse[k]) for k in range(21)},
    }
    (args.out / "v1_pck.json").write_text(json.dumps(result, indent=2),
                                           encoding="utf-8")
    print(json.dumps({k: result[k] for k in
                      ("gt_hands", "matched_hands", "missed_gt",
                       "pck@0.1", "pck@0.2", "pck@0.3")}, indent=2))

    # per-keypoint bar
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 3.6))
        ax.bar(range(21), rmse, color="#2a7fb8")
        ax.set_xticks(range(21))
        ax.set_xticklabels(KPT_NAMES, rotation=60, ha="right", fontsize=8)
        ax.set_ylabel("normalized RMSE (box diag)")
        ax.set_title("V1 keypoint error (val)")
        fig.tight_layout()
        fig.savefig(args.out / "v1_keypoint_rmse.png", dpi=180)
        plt.close(fig)
    except Exception as exc:
        print(f"[warn] plot failed: {exc}")

    if qual:
        qual.sort(key=lambda q: q[0], reverse=True)
        tiles = []
        for score, img, gk, gb, pk, pbx, v in qual[:args.qualitative]:
            q = img.copy()
            draw_hand(q, gk, gb, (0, 220, 0))
            draw_hand(q, pk, pbx, (0, 0, 255))
            text = f"GT green | pred red  IoU {v:.2f}"
            cv2.rectangle(q, (6, 6), (6 + 320, 30), (0, 0, 0), -1)
            cv2.putText(q, text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 255, 255), 1)
            tiles.append(cv2.resize(q, (480, 360)))
        while len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
        grid = np.vstack(rows)
        cv2.imwrite(str(args.out / "v1_qualitative.jpg"), grid)
        print(f"saved {args.out / 'v1_qualitative.jpg'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
