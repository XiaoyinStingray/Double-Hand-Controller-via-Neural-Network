"""Compose a clean 2x3 V1 qualitative panel for the report.

Each panel is a hand crop with GT (green) and prediction (red), a fixed aspect
ratio, and an IoU label.  Output is a 300 dpi PDF/PNG suitable for the report.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.analysis.v1_pose_metrics import CONNECTIONS, iou, read_gt  # noqa: E402


def draw_panel_hand(img, kpts, box, color):
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    pts = kpts.astype(int)
    for a, b in CONNECTIONS:
        cv2.line(img, tuple(pts[a]), tuple(pts[b]), color, 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(img, tuple(p), 3, color, -1, cv2.LINE_AA)


def font(size: int):
    for name in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/msyh.ttc"):
        p = Path(name)
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path,
                   default=ROOT / "runs" / "pose" / "full" / "best.pt")
    p.add_argument("--images", type=Path,
                   default=ROOT / "data" / "pose_bundle" / "images" / "val")
    p.add_argument("--labels", type=Path,
                   default=ROOT / "data" / "pose_bundle" / "labels" / "val")
    p.add_argument("--out", type=Path,
                   default=ROOT / "docs" / "report" / "figures" / "v1_qualitative_panel")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--device", default="0")
    args = p.parse_args()

    model = YOLO(str(args.model))
    candidates = []
    seen = set()
    for img_path in sorted(args.images.rglob("*.jpg")):
        rel = img_path.relative_to(args.images)
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt = read_gt(args.labels / rel.with_suffix(".txt"), w, h)
        if len(gt) != 1:
            continue
        res = model.predict(img, imgsz=640, conf=args.conf,
                            device=args.device, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0 or res.keypoints is None:
            continue
        pb = res.boxes.xyxy.cpu().numpy()
        pk = res.keypoints.xy.cpu().numpy()
        g = gt[0]
        ious = [iou(g["box"], b) for b in pb]
        pi = int(np.argmax(ious))
        v = float(ious[pi])
        if v < 0.82:
            continue
        video = img_path.parent.name
        if video in seen:
            continue
        seen.add(video)
        candidates.append((v, img_path, img, g, pb[pi], pk[pi]))

    candidates.sort(key=lambda x: x[0], reverse=True)
    picked = candidates[:args.top_k]
    if not picked:
        raise SystemExit("no qualitative samples found")

    tile_w, tile_h = 540, 400
    label_h = 42
    margin = 12
    font_main = font(22)
    font_small = font(18)

    tiles = []
    for i, (v, path, img, g, pbox, pk) in enumerate(picked):
        x1, y1, x2, y2 = g["box"]
        bw, bh = x2 - x1, y2 - y1
        pad = 0.28 * max(bw, bh)
        x1 = int(max(0, x1 - pad))
        y1 = int(max(0, y1 - pad))
        x2 = int(min(img.shape[1], x2 + pad))
        y2 = int(min(img.shape[0], y2 + pad))
        crop = img[y1:y2, x1:x2].copy()
        # shift annotations into the crop coordinate frame
        gk = g["kpts"][:, :2] - np.array([x1, y1])
        gb = g["box"] - np.array([x1, y1, x1, y1])
        pp = pk - np.array([x1, y1])
        pb = pbox - np.array([x1, y1, x1, y1])
        draw_panel_hand(crop, gk, gb, (0, 200, 80))
        draw_panel_hand(crop, pp, pb, (0, 150, 255))

        crop_h, crop_w = crop.shape[:2]
        scale = min(tile_w / crop_w, tile_h / crop_h)
        crop = cv2.resize(crop, (max(1, int(crop_w * scale)),
                                 max(1, int(crop_h * scale))),
                          interpolation=cv2.INTER_AREA)
        canvas = Image.new("RGB", (tile_w, tile_h + label_h), "white")
        ox = (tile_w - crop.shape[1]) // 2
        oy = (tile_h - crop.shape[0]) // 2
        canvas.paste(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)),
                     (ox, oy))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, tile_w - 1, tile_h + label_h - 1],
                       outline=(205, 205, 205), width=2)
        draw.text((14, tile_h + 8), f"({chr(97 + i)})  IoU {v:.2f}",
                  font=font_main, fill=(35, 35, 35))
        tiles.append(canvas)

    while len(tiles) < 6:
        blank = Image.new("RGB", (tile_w, tile_h + label_h), "white")
        ImageDraw.Draw(blank).rectangle(
            [0, 0, tile_w - 1, tile_h + label_h - 1],
            outline=(205, 205, 205), width=2)
        tiles.append(blank)

    W = 3 * tile_w + 4 * margin
    H = 2 * (tile_h + label_h) + 3 * margin + 36
    sheet = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 8), "GT (green)   vs.   prediction (orange)",
              font=font_small, fill=(60, 60, 60))
    for i, tile in enumerate(tiles):
        x = margin + (i % 3) * (tile_w + margin)
        y = 36 + margin + (i // 3) * (tile_h + label_h + margin)
        sheet.paste(tile, (x, y))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out.with_suffix(".png"), dpi=(300, 300))
    sheet.save(args.out.with_suffix(".pdf"), "PDF", resolution=300)
    print(f"saved {args.out.with_suffix('.pdf')}")
    for v, path, *_ in picked:
        print(f"{v:.3f} {path.parent.name}/{path.name}")


if __name__ == "__main__":
    raise SystemExit(main())
