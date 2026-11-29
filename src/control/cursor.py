"""Camera -> screen coordinate mapping for the mouse layer."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class FixedRegionMapper:
    """Map the central camera region to the full primary screen.

    The user points inside the active region; values outside are clamped.
    """

    x_range: tuple = (0.25, 0.75)
    y_range: tuple = (0.30, 0.70)

    def map(self, tip_xy, frame_w: int, frame_h: int,
            screen_w: int, screen_h: int):
        x0, x1 = self.x_range
        y0, y1 = self.y_range
        nx = (float(tip_xy[0]) / frame_w - x0) / (x1 - x0)
        ny = (float(tip_xy[1]) / frame_h - y0) / (y1 - y0)
        nx = float(np.clip(nx, 0.0, 1.0))
        ny = float(np.clip(ny, 0.0, 1.0))
        return nx * (screen_w - 1), ny * (screen_h - 1)

    def region_px(self, frame_w: int, frame_h: int):
        """Active region in pixels, for the preview overlay."""
        x0, x1 = self.x_range
        y0, y1 = self.y_range
        return (int(x0 * frame_w), int(y0 * frame_h),
                int(x1 * frame_w), int(y1 * frame_h))


@dataclass
class HomographyMapper:
    """Map camera pixels to screen pixels with a calibrated homography."""

    H: np.ndarray
    cal_w: int
    cal_h: int
    cal_screen_w: int
    cal_screen_h: int

    @classmethod
    def from_file(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        H = np.asarray(data["H"], dtype=np.float64)
        if H.shape != (3, 3):
            raise ValueError("calibration H must be 3x3")
        cw, ch = data["frame"]
        sw, sh = data.get("screen", (1920, 1080))
        return cls(H, int(cw), int(ch), int(sw), int(sh))

    def map(self, tip_xy, frame_w: int, frame_h: int,
            screen_w: int, screen_h: int):
        # Normalize to the frame size used during calibration.
        x = float(tip_xy[0]) * self.cal_w / max(frame_w, 1)
        y = float(tip_xy[1]) * self.cal_h / max(frame_h, 1)
        v = self.H @ np.array([x, y, 1.0], dtype=np.float64)
        if abs(v[2]) < 1e-9:
            return 0.0, 0.0
        sx = v[0] / v[2] * (screen_w / max(self.cal_screen_w, 1))
        sy = v[1] / v[2] * (screen_h / max(self.cal_screen_h, 1))
        return (float(np.clip(sx, 0.0, screen_w - 1)),
                float(np.clip(sy, 0.0, screen_h - 1)))
