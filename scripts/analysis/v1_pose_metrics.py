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

from scripts.analysis.figure_style import PALETTE, apply, save  # noqa: E402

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


def canonical_hand(kpts):
    """Wrist at origin, palm-scaled, middle MCP pointing up (plot coords)."""
    pts = np.asarray(kpts, np.float64)[:, :2].copy()
    palm = float(np.linalg.norm(pts[0] - pts[9]))
    if not np.isfinite(palm) or palm < 1e-6:
        return pts - pts[0]
    q = (pts - pts[0]) / palm
    v = q[9]
    ang = -np.pi / 2 - np.arctan2(v[1], v[0])
    c, s = np.cos(ang), np.sin(ang)
    q = q @ np.array([[c, -s], [s, c]]).T
    q[:, 1] *= -1
    return q


HAND_TEMPLATE = np.array([
    [0.00, 0.00],
    [-0.28, 0.12], [-0.46, 0.32], [-0.58, 0.52], [-0.66, 0.70],
    [-0.26, 0.58], [-0.28, 0.93], [-0.29, 1.16], [-0.30, 1.36],
    [0.00, 0.64], [0.00, 1.05], [0.00, 1.31], [0.00, 1.54],
    [0.24, 0.60], [0.27, 0.97], [0.29, 1.20], [0.30, 1.38],
    [0.45, 0.50], [0.50, 0.80], [0.53, 0.98], [0.55, 1.14],
], np.float64)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path,
                   default=ROOT / "runs" / "pose" / "full" / "best.pt")
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--images", type=Path, default=None)
    p.add_argument("--labels", type=Path, default=None)
    p.add_argument("--out", type=Path,
                   default=ROOT / "docs" / "report" / "figures")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--match-iou", type=float, default=0.5)
    p.add_argument("--max-images", type=int, default=0)
    p.add_argument("--device", default="0")
    p.add_argument("--qualitative", type=int, default=6)
    p.add_argument("--tag", default=None,
                   help="suffix for output files, e.g. test")
    args = p.parse_args()

    if args.images is None:
        args.images = ROOT / "data" / "pose_bundle" / "images" / args.split
    if args.labels is None:
        args.labels = ROOT / "data" / "pose_bundle" / "labels" / args.split
    suffix = f"_{args.tag}" if args.tag else ""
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
    sample_kpts = None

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
            if sample_kpts is None and v >= 0.88 and len(gt) == 1:
                sample_kpts = g["kpts"][:, :2].copy()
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
        "split": args.split,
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
    (args.out / f"v1_pck{suffix}.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in
                      ("gt_hands", "matched_hands", "missed_gt",
                       "pck@0.1", "pck@0.2", "pck@0.3")}, indent=2))

    # per-keypoint skeleton heatmap
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        apply()

        q = HAND_TEMPLATE.copy()
        fig, ax = plt.subplots(figsize=(4.35, 4.35))
        for a, b in CONNECTIONS:
            ax.plot([q[a, 0], q[b, 0]], [q[a, 1], q[b, 1]],
                    color="#B8B8B8", lw=2.4, solid_capstyle="round", zorder=1)
        vmin = float(rmse.min()) * 0.85
        vmax = float(rmse.max()) * 1.05
        sc = ax.scatter(q[:, 0], q[:, 1], c=rmse, s=78, cmap="YlOrRd",
                        edgecolors="white", linewidths=0.8,
                        vmin=vmin, vmax=vmax, zorder=3)
        ax.annotate("wrist", q[0], xytext=(0, -13), textcoords="offset points",
                    ha="center", fontsize=7, color=PALETTE["gray"])
        tips = {4: ("T", (-10, 0), "right"), 8: ("I", (-4, 7), "right"),
                12: ("M", (0, 9), "center"), 16: ("R", (4, 7), "left"),
                20: ("P", (0, 9), "center")}
        for k, (label, off, ha) in tips.items():
            ax.annotate(f"{label} {rmse[k]:.3f}", q[k], xytext=off,
                        textcoords="offset points", fontsize=6.8,
                        ha=ha, color="#333333")
        ax.set_xlim(q[:, 0].min() - 0.24, q[:, 0].max() + 0.24)
        ax.set_ylim(q[:, 1].min() - 0.10, q[:, 1].max() + 0.16)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"V1 per-keypoint error ({args.split})", fontsize=9)
        cbar = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02, shrink=0.66)
        cbar.set_label("normalized RMSE", fontsize=7.5)
        cbar.ax.tick_params(labelsize=6.5)
        ax.text(0.01, 0.01, f"n={total:,} keypoints", transform=ax.transAxes,
                fontsize=6.5, color=PALETTE["gray"])
        save(fig, args.out / f"v1_keypoint_error{suffix}")
    except Exception as exc:
        print(f"[warn] plot failed: {exc}")

    if qual and args.qualitative > 0:
        qual.sort(key=lambda q: q[0], reverse=True)
        tiles = []
        for score, img, gk, gb, pk, pbx, v in qual[:args.qualitative]:
            q = img.copy()
            draw_hand(q, gk, gb, (0, 220, 0))
            draw_hand(q, pk, pbx, (0, 0, 255))
            text = f"GT green | pred red | IoU {v:.2f}"
            cv2.rectangle(q, (6, 6), (6 + 360, 40), (0, 0, 0), -1)
            cv2.putText(q, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(cv2.resize(q, (480, 360)))
        while len(tiles) % 3:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
        grid = np.vstack(rows)
        qual_path = args.out / f"v1_qualitative{suffix}.jpg"
        cv2.imwrite(str(qual_path), grid)
        print(f"saved {qual_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
