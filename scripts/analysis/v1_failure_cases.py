"""Pick and draw V1 failure cases (missed hands, low IoU, large keypoint error).

Usage:
    python scripts/analysis/v1_failure_cases.py --split val
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.analysis.v1_pose_metrics import draw_hand, iou, read_gt  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path,
                   default=ROOT / "runs" / "pose" / "full" / "best.pt")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--images", type=Path, default=None)
    p.add_argument("--labels", type=Path, default=None)
    p.add_argument("--out", type=Path,
                   default=ROOT / "docs" / "report" / "figures")
    p.add_argument("--conf", type=float, default=0.01)
    p.add_argument("--match-iou", type=float, default=0.5)
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--max-images", type=int, default=0)
    p.add_argument("--device", default="0")
    args = p.parse_args()

    if args.images is None:
        args.images = ROOT / "data" / "pose_bundle" / "images" / args.split
    if args.labels is None:
        args.labels = ROOT / "data" / "pose_bundle" / "labels" / args.split
    args.out.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(args.model))
    images = sorted(args.images.rglob("*.jpg"))
    if args.max_images:
        images = images[:args.max_images]

    candidates = []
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
        pb = (res.boxes.xyxy.cpu().numpy()
              if res.boxes is not None and len(res.boxes) else np.zeros((0, 4)))
        pk = (res.keypoints.xy.cpu().numpy()
              if res.keypoints is not None and len(pb) else np.zeros((0, 21, 2)))

        worst = None
        for g in gt:
            if len(pb) == 0:
                worst = (1.0, None, "missed hand", img, g, None, "detect")
                break
            ious = [iou(g["box"], b) for b in pb]
            pi = int(np.argmax(ious))
            best_iou = float(ious[pi])
            if best_iou < args.match_iou:
                score, reason = 1.0, f"low IoU {best_iou:.2f}"
                pred = None
                kind = "detect"
            else:
                diag = max(float(np.linalg.norm(g["box"][2:] - g["box"][:2])), 1.0)
                vis = g["kpts"][:, 2] > 0
                err = np.linalg.norm(pk[pi] - g["kpts"][:, :2], axis=1) / diag
                score = float(err[vis].mean())
                reason = f"IoU {best_iou:.2f} | err {score:.2f}"
                pred = pk[pi]
                kind = "keypoint"
            if worst is None or score > worst[0]:
                worst = (score, pred, reason, img, g,
                         pb[pi] if pred is not None else None, kind)

        if worst is not None:
            score, pred, reason, img0, g, box, kind = worst
            candidates.append({
                "score": score, "reason": reason, "img": img0, "kind": kind,
                "gt_kpts": g["kpts"][:, :2], "gt_box": g["box"],
                "pred_kpts": pred, "pred_box": box,
                "video": img_path.parent.name, "file": img_path.name,
            })
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(images)}")

    # mix detection failures and keypoint failures, one example per video
    candidates.sort(key=lambda c: c["score"], reverse=True)
    picked, seen = [], set()

    def add(c):
        if c["video"] in seen:
            return False
        seen.add(c["video"])
        picked.append(c)
        return True

    for kind, quota in (("detect", 3), ("keypoint", 3)):
        got = 0
        for c in candidates:
            if got >= quota:
                break
            if c["kind"] == kind and add(c):
                got += 1
    for c in candidates:
        if len(picked) >= args.top_k:
            break
        add(c)
    picked = picked[:args.top_k]

    tiles = []
    for c in picked:
        q = c["img"].copy()
        draw_hand(q, c["gt_kpts"], c["gt_box"], (0, 220, 0))
        if c["pred_kpts"] is not None:
            draw_hand(q, c["pred_kpts"], c["pred_box"], (0, 0, 255))
        text = c["reason"]
        cv2.rectangle(q, (6, 6), (6 + 390, 40), (0, 0, 0), -1)
        cv2.putText(q, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.resize(q, (480, 360)))
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
    grid = np.vstack(rows)
    out = args.out / "v1_failure.jpg"
    cv2.imwrite(str(out), grid)
    for c in picked:
        print(f"{c['score']:.3f} {c['video']}/{c['file']} {c['reason']}")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
