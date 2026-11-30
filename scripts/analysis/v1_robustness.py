"""Controlled degradation stress test for V1 (proxy for camera domain shift).

For each condition, run the detector on val images and report detection recall
and PCK on matched hands. This is a simulation, not a replacement for
self-collected cross-session data.

Usage:
    python scripts/analysis/v1_robustness.py --max-images 300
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

from scripts.analysis.v1_pose_metrics import read_gt, iou  # noqa: E402

CONDS = ["clean", "dark", "bright", "blur", "noise", "lowres"]


def degrade(img, cond, rng):
    if cond == "clean":
        return img
    if cond == "dark":
        return np.clip(img.astype(np.float32) * 0.5, 0, 255).astype(np.uint8)
    if cond == "bright":
        return np.clip(img.astype(np.float32) * 1.6, 0, 255).astype(np.uint8)
    if cond == "blur":
        return cv2.GaussianBlur(img, (5, 5), 0)
    if cond == "noise":
        n = rng.normal(0, 15.0, img.shape).astype(np.float32)
        return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
    if cond == "lowres":
        h, w = img.shape[:2]
        small = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return img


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
    p.add_argument("--conf", type=float, default=0.01)
    p.add_argument("--match-iou", type=float, default=0.5)
    p.add_argument("--max-images", type=int, default=300)
    p.add_argument("--device", default="0")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.model))
    images = sorted(args.images.rglob("*.jpg"))[:args.max_images]
    if not images:
        raise SystemExit("no images")

    results = {}
    for cond in CONDS:
        rng = np.random.default_rng(0)
        gt_n = matched = 0
        ok = {"0.1": 0, "0.2": 0, "0.3": 0}
        kp_n = 0
        for img_path in images:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            rel = img_path.relative_to(args.images)
            gt = read_gt(args.labels / rel.with_suffix(".txt"), w, h)
            if not gt:
                continue
            deg = degrade(img, cond, rng)
            res = model.predict(deg, imgsz=640, conf=args.conf,
                                device=args.device, verbose=False)[0]
            if res.boxes is None or len(res.boxes) == 0 or res.keypoints is None:
                gt_n += len(gt)
                continue
            pb = res.boxes.xyxy.cpu().numpy()
            pk = res.keypoints.xy.cpu().numpy()
            used = set()
            gt_n += len(gt)
            for g in gt:
                best, bi = -1, args.match_iou
                for pi in range(len(pb)):
                    if pi in used:
                        continue
                    v = iou(g["box"], pb[pi])
                    if v >= bi:
                        best, bi = pi, v
                if best < 0:
                    continue
                used.add(best)
                matched += 1
                gk = g["kpts"]
                diag = max(float(np.linalg.norm(g["box"][2:] - g["box"][:2])), 1.0)
                d = np.linalg.norm(pk[best] - gk[:, :2], axis=1) / diag
                vis = gk[:, 2] > 0
                kp_n += int(vis.sum())
                for a in ok:
                    ok[a] += int((d[vis] <= float(a)).sum())
        results[cond] = {
            "detection_recall": matched / max(gt_n, 1),
            "pck@0.1": ok["0.1"] / max(kp_n, 1),
            "pck@0.2": ok["0.2"] / max(kp_n, 1),
            "pck@0.3": ok["0.3"] / max(kp_n, 1),
            "gt_hands": gt_n,
            "matched": matched,
        }
        print(cond, json.dumps(results[cond]))

    (args.out / "v1_robustness.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 9, "savefig.dpi": 180,
                             "axes.spines.top": False,
                             "axes.spines.right": False})
        x = np.arange(len(CONDS))
        fig, ax = plt.subplots(figsize=(8, 3.2))
        ax.bar(x - 0.2, [results[c]["detection_recall"] for c in CONDS],
               0.4, label="detection recall", color="#2a7fb8")
        ax.bar(x + 0.2, [results[c]["pck@0.2"] for c in CONDS],
               0.4, label="PCK@0.2", color="#f0a23a")
        ax.set_xticks(x)
        ax.set_xticklabels(CONDS)
        ax.set_ylim(0, 1)
        ax.set_ylabel("score")
        ax.set_title(f"V1 under controlled degradations ({len(images)} val images)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.out / "v1_robustness.png")
        plt.close(fig)
    except Exception as exc:
        print(f"[warn] plot failed: {exc}")
    print(f"saved {args.out / 'v1_robustness.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
