"""Compose six real screenshots into a clean 3x2 report figure."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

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
    p.add_argument("--tile-w", type=int, default=600)
    p.add_argument("--tile-h", type=int, default=338)
    args = p.parse_args()

    tile_w, tile_h = args.tile_w, args.tile_h
    label_h, gap = 34, 10
    font = find_font(23)
    tiles = []

    for name, label in DEFAULT:
        path = args.dir / name
        if not path.exists():
            raise SystemExit(f"missing {path}")
        img = Image.open(path).convert("RGB")
        # keep the top part for game HUDs, center for browser frames
        centering = (0.5, 0.38) if "hockey" in name or "3d" in name or "fruit" in name else (0.5, 0.5)
        img = ImageOps.fit(img, (tile_w, tile_h), method=Image.LANCZOS,
                           centering=centering)
        canvas = Image.new("RGB", (tile_w, tile_h + label_h), "white")
        canvas.paste(img, (0, 0))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, tile_h + 5), label, font=font, fill=(30, 30, 30))
        draw.rectangle([0, 0, tile_w - 1, tile_h + label_h - 1],
                       outline=(205, 205, 205), width=2)
        tiles.append(canvas)

    W = 3 * tile_w + 4 * gap
    H = 2 * (tile_h + label_h) + 3 * gap
    sheet = Image.new("RGB", (W, H), (250, 250, 250))
    for i, tile in enumerate(tiles):
        x = gap + (i % 3) * (tile_w + gap)
        y = gap + (i // 3) * (tile_h + label_h + gap)
        sheet.paste(tile, (x, y))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print(f"saved {args.out} ({W}x{H})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
