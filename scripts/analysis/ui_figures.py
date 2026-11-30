"""Build a 2x2 UI figure (calibration, hockey, 3D, fruit) for the report."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.calibrate import compose  # noqa: E402
from src.app.hockey import AirHockey  # noqa: E402
from src.app.manip3d import Manip3D  # noqa: E402
from src.app.fruit import Fruit, FruitNinja  # noqa: E402

FRAME = ROOT / "data" / "pose_bundle" / "images" / "val" / \
    "1CM1_4_R_#231" / "1CM1_4_R_#231_000014.jpg"


def label(img, text):
    strip = np.full((30, img.shape[1], 3), 15, np.uint8)
    cv2.putText(strip, text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 1)
    return np.vstack([img, strip])


def main():
    out = ROOT / "docs" / "report" / "figures" / "ui_grid.png"
    img = cv2.imread(str(FRAME))
    if img is None:
        raise SystemExit(f"cannot read {FRAME}")
    img = cv2.flip(img, 1)
    h, w = img.shape[:2]

    # calibration UI
    cal = compose(960, 720, img, np.array([w * 0.45, h * 0.55]),
                  (480, 360), 0, "aim", 0.35, "")
    cal = cv2.resize(cal, (w, h))

    # hockey
    hk = AirHockey(w, h, target=3, seed=3)
    hk.reset(0.0)
    for i in range(40):
        t = i / 30
        hk.set_inputs({
            "Left": {"u": 0.65, "v": 0.55,
                     "palm": np.array([w * 0.30, h * 0.58])},
            "Right": {"u": 0.35, "v": 0.45,
                      "palm": np.array([w * 0.70, h * 0.42])},
        }, t)
        hk.update(t, 1 / 30)
    hk_frame = img.copy()
    hk.draw_world(hk_frame)
    hk.draw_hud(hk_frame, 1.3)

    # 3D
    m3 = Manip3D(w, h)
    m3.reset(0.0)
    for i in range(20):
        t = i / 30
        m3.set_inputs({"Right": {"tip": np.array([w * 0.62, h * 0.48]),
                                 "pinch": 0.15}}, t)
        m3.update(t, 1 / 30)
    m3_frame = img.copy()
    m3.draw_world(m3_frame)
    m3.draw_hud(m3_frame, 0.7)

    # fruit
    fr = FruitNinja(w, h, seed=4)
    fr.reset(0.0)
    fr.fruits = [
        Fruit(w * 0.35, h * 0.38, 0, 0, 30, (40, 120, 40), (60, 60, 220)),
        Fruit(w * 0.62, h * 0.30, 0, 0, 28, (20, 140, 255), (60, 190, 255)),
        Fruit(w * 0.72, h * 0.55, 0, 0, 26, (30, 230, 250), (90, 250, 255)),
    ]
    fr.trail["Left"].extend([(w * 0.22, h * 0.70), (w * 0.30, h * 0.55),
                             (w * 0.38, h * 0.40)])
    fr.trail["Right"].extend([(w * 0.85, h * 0.60), (w * 0.75, h * 0.42),
                              (w * 0.64, h * 0.33)])
    fr.score, fr.combo = 12, 3
    fr_frame = img.copy()
    fr.draw_world(fr_frame)
    fr.draw_hud(fr_frame, 12.0)

    tiles = [
        label(cal, "5-point calibration"),
        label(hk_frame, "Air hockey (two hands)"),
        label(m3_frame, "3D pinch control"),
        label(fr_frame, "Fruit slicing"),
    ]
    grid = np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4])])
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), grid)
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
