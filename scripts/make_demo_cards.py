"""Generate title and metrics cards for the final demo video."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "report" / "figures"


def font(size: int, bold: bool = False):
    names = ("msyhbd.ttc", "msyh.ttc") if bold else ("msyh.ttc", "simhei.ttf")
    for name in names:
        path = Path("C:/Windows/Fonts") / name
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def canvas():
    img = Image.new("RGB", (1920, 1080), (16, 22, 36))
    draw = ImageDraw.Draw(img)
    for y in range(1080):
        a = int(28 * (1 - y / 1080))
        draw.line([(0, y), (1920, y)], fill=(16 + a, 22 + a, 36 + a))
    draw.rectangle([80, 120, 90, 960], fill=(0, 158, 115))
    return img, draw


def title_card():
    img, draw = canvas()
    draw.text((150, 300), "手势控制的鼠标与双手小游戏", font=font(82, True),
              fill=(245, 245, 245))
    draw.text((155, 430), "YOLO11n-pose  +  BiGRU  +  Hybrid interaction",
              font=font(42), fill=(120, 200, 255))
    draw.text((155, 540), "单手鼠标 · 双手鼠标 · 空气曲棍球 · 3D 操控 · 切水果",
              font=font(34), fill=(180, 185, 195))
    draw.text((155, 760), "《深度学习实践》大作业  ·  赵俊宇  PB24061271",
              font=font(30), fill=(130, 135, 145))
    img.save(OUT / "demo_title.png")


def metrics_card():
    img, draw = canvas()
    draw.text((150, 130), "主要结果", font=font(64, True), fill=(245, 245, 245))
    rows = [
        ("V1 检测 / 姿态", "test bbox mAP50 0.992  ·  pose mAP50 0.877"),
        ("V2 手势分类", "GRU macro-F1 0.642 (val)  ·  0.601 (test)"),
        ("连续评估", "micro-F1 0.726 (val)  ·  0.656 (test)"),
        ("自采 S1", "5 折 macro-F1 0.086 → 0.443"),
        ("实时系统", "24–30 FPS  ·  ONNX CPU 21 ms"),
    ]
    y = 280
    for name, value in rows:
        draw.text((160, y), name, font=font(38, True), fill=(120, 200, 255))
        draw.text((560, y), value, font=font(36), fill=(225, 228, 235))
        y += 130
    img.save(OUT / "demo_metrics.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    title_card()
    metrics_card()
    print(f"saved {OUT / 'demo_title.png'}")
    print(f"saved {OUT / 'demo_metrics.png'}")
