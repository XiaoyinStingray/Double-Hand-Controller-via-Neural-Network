"""Build a 15x15 contact sheet of the S1 self-collected dataset.

Each cell is the middle frame of one clip; rows are classes, columns are
repetitions (1..15).  The result is a compact visual summary of the 225 clips.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ["NOG", "P1F", "P2F", "C1F", "C2F", "TUP", "TDN", "TLT",
           "TRT", "OP2", "2C1", "2C2", "ZIN", "ZOT", "GRB"]


def find_font(size: int):
    for path in ("C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/arial.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT / "data" / "self")
    p.add_argument("--session", default="S1")
    p.add_argument("--out", type=Path,
                   default=ROOT / "docs" / "report" / "figures" / "s1_contact_sheet.png")
    p.add_argument("--tile-w", type=int, default=96)
    p.add_argument("--tile-h", type=int, default=72)
    p.add_argument("--reps", type=int, default=15)
    args = p.parse_args()

    labels = args.root / args.session / "labels.csv"
    rows = list(csv.DictReader(labels.open(encoding="utf-8")))
    by_key = {(r["class"], int(r["rep"])): r for r in rows}

    font = find_font(16)
    small = find_font(11)
    left = 52
    top = 24
    W = left + args.reps * args.tile_w
    H = top + len(CLASSES) * args.tile_h
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)

    for j in range(args.reps):
        draw.text((left + j * args.tile_w + 4, 5), str(j + 1), font=small,
                  fill=(80, 80, 80))

    for i, cls in enumerate(CLASSES):
        y = top + i * args.tile_h
        draw.text((4, y + args.tile_h // 2 - 9), cls, font=font,
                  fill=(20, 20, 20))
        for j in range(args.reps):
            row = by_key.get((cls, j + 1))
            tile = np.full((args.tile_h, args.tile_w, 3), 235, np.uint8)
            if row is not None:
                path = args.root / row["file"]
                cap = cv2.VideoCapture(str(path))
                if cap.isOpened():
                    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n // 2))
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        tile = cv2.resize(frame, (args.tile_w, args.tile_h),
                                          interpolation=cv2.INTER_AREA)
                cap.release()
            rgb = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
            canvas.paste(Image.fromarray(rgb),
                         (left + j * args.tile_w, y))
        draw.line([(0, y), (W, y)], fill=(210, 210, 210), width=1)

    for j in range(args.reps + 1):
        x = left + j * args.tile_w
        draw.line([(x, top), (x, H)], fill=(225, 225, 225), width=1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out)
    print(f"saved {args.out} ({W}x{H})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
