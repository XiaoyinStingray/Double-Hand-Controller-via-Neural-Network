"""Compose six real screenshots into a labelled 2x3 report figure."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]

DEFAULT = [
    ("real_calibration.png", "实时关键点"),
    ("real_mouse.png", "单手鼠标"),
    ("real_twohand.png", "双手鼠标"),
    ("real_hockey.png", "空气曲棍球"),
    ("real_3d.png", "3D 操控"),
    ("real_fruit.png", "切水果"),
]


def find_font(size: int):
    for path in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path,
                   default=ROOT / "docs" / "report" / "figures")
    p.add_argument("--out", type=Path,
                   default=ROOT / "docs" / "report" / "figures" / "ui_grid_real.png")
    p.add_argument("--tile", type=int, default=560)
    args = p.parse_args()

    tile = args.tile
    font = find_font(max(18, tile // 22))
    tiles = []
    for name, label in DEFAULT:
        path = args.dir / name
        if not path.exists():
            raise SystemExit(f"missing {path}")
        img = Image.open(path).convert("RGB")
        w, h = img.size
        scale = tile / max(w, h)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))),
                         Image.LANCZOS)
        canvas = Image.new("RGB", (tile, tile), "white")
        canvas.paste(img, ((tile - img.width) // 2,
                           (tile - img.height) // 2 + 26))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, tile, 34], fill=(255, 255, 255))
        draw.text((10, 4), label, font=font, fill=(20, 20, 20))
        tiles.append(canvas)

    out = Image.new("RGB", (tile * 3, tile * 2), "white")
    for i, img in enumerate(tiles):
        out.paste(img, ((i % 3) * tile, (i // 3) * tile))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.save(args.out)
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
