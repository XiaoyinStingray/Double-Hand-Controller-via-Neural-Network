"""Five-point screen calibration for the hand mouse.

Point at each dot with your index finger and hold still. The script collects
the index-fingertip positions from the V1 pose model and fits a homography
(camera pixels -> screen pixels), saved as JSON for the live mouse.

Usage:
    python scripts/calibrate.py
    python scripts/calibrate.py --out configs/calibration.json
    python scripts/v1v2_live.py --mouse --calibration configs/calibration.json
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.control.mouse import set_dpi_awareness  # noqa: E402

# center first so the user sees how the feedback works
FRACTIONS = [(0.50, 0.50), (0.10, 0.10), (0.90, 0.10),
             (0.10, 0.90), (0.90, 0.90)]


def screen_size():
    set_dpi_awareness()
    if os.name == "nt":
        try:
            user32 = ctypes.windll.user32
            return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
        except Exception:
            pass
    return 1920, 1080


def detect_tip(model, frame, conf, min_kpt_conf, device):
    res = model.predict(frame, imgsz=640, conf=conf, device=device, verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0:
        return None
    idx = int(res.boxes.conf.argmax())
    if res.keypoints is None:
        return None
    kpts = res.keypoints.xy[idx].cpu().numpy()
    kconfs = getattr(res.keypoints, "conf", None)
    if kconfs is not None:
        kconfs = kconfs[idx].cpu().numpy()
    if kconfs is not None and float(kconfs[8]) < min_kpt_conf:
        return None
    tip = kpts[8]
    if not np.all(np.isfinite(tip)):
        return None
    return np.asarray(tip, dtype=np.float64)


def draw_canvas(w, h, target, idx, progress, hand_ok, phase):
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    color = (0, 220, 120) if hand_ok else (60, 60, 60)
    cv2.circle(canvas, target, 14, color, -1, cv2.LINE_AA)
    cv2.circle(canvas, target, 30, color, 2, cv2.LINE_AA)
    cv2.line(canvas, (target[0] - 46, target[1]), (target[0] - 20, target[1]),
             color, 1, cv2.LINE_AA)
    cv2.line(canvas, (target[0] + 20, target[1]), (target[0] + 46, target[1]),
             color, 1, cv2.LINE_AA)
    cv2.line(canvas, (target[0], target[1] - 46), (target[0], target[1] - 20),
             color, 1, cv2.LINE_AA)
    cv2.line(canvas, (target[0], target[1] + 20), (target[0], target[1] + 46),
             color, 1, cv2.LINE_AA)

    title = f"CALIBRATION {idx + 1}/5"
    cv2.putText(canvas, title, (w // 2 - 150, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (240, 240, 240), 2, cv2.LINE_AA)
    sub = ("point at the dot with your index finger"
           if phase != "collect" else "hold still...")
    cv2.putText(canvas, sub, (w // 2 - 260, 112),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (190, 190, 190), 1, cv2.LINE_AA)
    status = "HAND OK" if hand_ok else "SHOW HAND"
    cv2.putText(canvas, status, (w // 2 - 65, h - 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 220, 120) if hand_ok else (80, 80, 220), 2, cv2.LINE_AA)

    bar_w, bar_h = 520, 18
    x0 = (w - bar_w) // 2
    y0 = h - 60
    cv2.rectangle(canvas, (x0, y0), (x0 + bar_w, y0 + bar_h), (60, 60, 60), 1)
    fill = int(bar_w * max(0.0, min(1.0, progress)))
    if fill > 0:
        cv2.rectangle(canvas, (x0, y0), (x0 + fill, y0 + bar_h),
                      (0, 200, 255), -1)
    cv2.putText(canvas, "Esc/q: cancel", (20, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (130, 130, 130), 1)
    return canvas


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path,
                   default=ROOT / "runs" / "pose" / "full" / "best.pt")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--out", type=Path,
                   default=ROOT / "configs" / "calibration.json")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--min-kpt-conf", type=float, default=0.30)
    p.add_argument("--device", default="0")
    p.add_argument("--settle", type=float, default=0.45)
    p.add_argument("--dwell", type=float, default=1.0)
    p.add_argument("--no-flip", action="store_true")
    args = p.parse_args()

    if not args.model.exists():
        raise SystemExit(f"model not found: {args.model}")

    screen_w, screen_h = screen_size()
    print(f"screen {screen_w}x{screen_h}")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    model = YOLO(str(args.model))
    cv2.namedWindow("calibrate", cv2.WINDOW_NORMAL)
    cv2.moveWindow("calibrate", 0, 0)
    cv2.setWindowProperty("calibrate", cv2.WND_PROP_FULLSCREEN,
                          cv2.WINDOW_FULLSCREEN)

    cam_pts, scr_pts = [], []
    frame_size = None
    try:
        for idx, (fx, fy) in enumerate(FRACTIONS):
            target = (int(fx * (screen_w - 1)), int(fy * (screen_h - 1)))
            samples = []
            settle_start = None
            phase = "wait"
            hand_ok = False
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise SystemExit("camera read failed")
                if not args.no_flip:
                    frame = cv2.flip(frame, 1)
                if frame_size is None:
                    frame_size = (frame.shape[1], frame.shape[0])
                now = time.perf_counter()
                tip = detect_tip(model, frame, args.conf, args.min_kpt_conf,
                                 args.device)

                if tip is None:
                    hand_ok = False
                    samples = []
                    settle_start = None
                    phase = "wait"
                else:
                    hand_ok = True
                    if phase == "wait":
                        settle_start = now
                        phase = "settle"
                    if phase == "settle" and now - settle_start >= args.settle:
                        phase = "collect"
                        samples = []
                    if phase == "collect":
                        samples.append(tip)

                progress = 0.0
                if phase == "collect":
                    progress = len(samples) / max(1, args.dwell * 30.0)
                canvas = draw_canvas(screen_w, screen_h, target, idx,
                                     progress, hand_ok, phase)
                cv2.imshow("calibrate", canvas)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    raise SystemExit("calibration cancelled")
                if phase == "collect" and len(samples) >= max(8, int(args.dwell * 30)):
                    pts = np.asarray(samples, dtype=np.float64)
                    med = np.median(pts, axis=0)
                    cam_pts.append(med.tolist())
                    scr_pts.append([float(target[0]), float(target[1])])
                    print(f"point {idx + 1}: camera ({med[0]:.1f}, {med[1]:.1f}) "
                          f"screen {target}")
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if len(cam_pts) < 4:
        raise SystemExit("not enough points")

    H, _ = cv2.findHomography(np.asarray(cam_pts, np.float32),
                              np.asarray(scr_pts, np.float32), 0)
    if H is None or not np.all(np.isfinite(H)):
        raise SystemExit("homography failed; please recalibrate")
    proj = cv2.perspectiveTransform(
        np.asarray(cam_pts, np.float32).reshape(-1, 1, 2), H).reshape(-1, 2)
    err = np.linalg.norm(proj - np.asarray(scr_pts), axis=1)
    print(f"reprojection: mean {err.mean():.1f} px, max {err.max():.1f} px")
    if err.mean() > 80.0:
        print("WARNING: mean error > 80 px; consider recalibrating")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "version": 1,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "frame": [int(frame_size[0]), int(frame_size[1])],
        "screen": [int(screen_w), int(screen_h)],
        "camera": cam_pts,
        "screen_pts": scr_pts,
        "H": H.tolist(),
        "reproj_mean_px": float(err.mean()),
        "reproj_max_px": float(err.max()),
    }
    args.out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
