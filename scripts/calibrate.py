"""Five-point screen calibration for the hand mouse.

The screen shows a mirrored camera preview plus one target dot. Point at the
dot, check that your fingertip is tracked, and press SPACE to capture. There is
no timer: you can take as long as you need to position your hand.

Usage:
    python scripts/calibrate.py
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

from src.control.screen import print_monitors, select_monitor  # noqa: E402

# Targets are shown inset so the user can point comfortably, but the four
# outer targets are mapped to the *screen edges*.  This stretches the
# comfortable pointing area to the full screen, so the cursor can reach the
# taskbar / bottom edge without the hand leaving the camera view.
DISPLAY_FRACTIONS = [(0.50, 0.50), (0.10, 0.10), (0.90, 0.10),
                     (0.10, 0.90), (0.90, 0.90)]
MAP_FRACTIONS = [(0.50, 0.50), (0.00, 0.00), (1.00, 0.00),
                 (0.00, 1.00), (1.00, 1.00)]


def place_borderless(name, left, top, width, height):
    """Put the OpenCV window exactly on one monitor, without a title bar."""
    if os.name != "nt":
        return False
    user32 = ctypes.windll.user32
    hwnd = user32.FindWindowW(None, name)
    if not hwnd:
        return False
    GWL_STYLE = -16
    WS_POPUP = 0x80000000
    WS_VISIBLE = 0x10000000
    SWP_FRAMECHANGED = 0x0020
    SWP_SHOWWINDOW = 0x0040
    HWND_TOPMOST = -1
    user32.SetWindowLongW(hwnd, GWL_STYLE, WS_POPUP | WS_VISIBLE)
    user32.SetWindowPos(hwnd, HWND_TOPMOST, int(left), int(top),
                        int(width), int(height),
                        SWP_FRAMECHANGED | SWP_SHOWWINDOW)
    user32.SetForegroundWindow(hwnd)
    return True


def detect_tip(model, frame, conf, min_kpt_conf, device):
    res = model.predict(frame, imgsz=640, conf=conf, device=device, verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0 or res.keypoints is None:
        return None
    idx = int(res.boxes.conf.argmax())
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


def compose(screen_w, screen_h, frame, tip, target, idx, phase, progress, note):
    canvas = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
    fh, fw = frame.shape[:2]
    scale = min(screen_w / fw, screen_h / fh)
    nw, nh = int(fw * scale), int(fh * scale)
    ox, oy = (screen_w - nw) // 2, (screen_h - nh) // 2
    small = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas[oy:oy + nh, ox:ox + nw] = (small * 0.55).astype(np.uint8)

    if tip is not None:
        px = int(ox + tip[0] * scale)
        py = int(oy + tip[1] * scale)
        cv2.drawMarker(canvas, (px, py), (0, 200, 255),
                       cv2.MARKER_CROSS, 26, 2, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), 9, (0, 200, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, "FINGERTIP", (px + 14, py - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

    if phase != "intro":
        cv2.circle(canvas, target, 26, (0, 0, 0), -1)
        cv2.circle(canvas, target, 12, (0, 220, 120), -1, cv2.LINE_AA)
        cv2.circle(canvas, target, 34, (0, 220, 120), 2, cv2.LINE_AA)
        cv2.line(canvas, (target[0] - 52, target[1]), (target[0] - 24, target[1]),
                 (0, 220, 120), 1, cv2.LINE_AA)
        cv2.line(canvas, (target[0] + 24, target[1]), (target[0] + 52, target[1]),
                 (0, 220, 120), 1, cv2.LINE_AA)
        cv2.line(canvas, (target[0], target[1] - 52), (target[0], target[1] - 24),
                 (0, 220, 120), 1, cv2.LINE_AA)
        cv2.line(canvas, (target[0], target[1] + 24), (target[0], target[1] + 52),
                 (0, 220, 120), 1, cv2.LINE_AA)

    title = "CALIBRATION" if idx is None else f"CALIBRATION {idx + 1}/5"
    cv2.putText(canvas, title, (screen_w // 2 - 190, 72),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (240, 240, 240), 2, cv2.LINE_AA)
    sub = ("point at the green dot  |  SPACE to capture  |  "
           "inset dots map to screen edges"
           if phase == "aim" else "hold still...")
    if phase == "intro":
        sub = "point at each dot with your index finger (inset dots -> full screen)"
    cv2.putText(canvas, sub, (screen_w // 2 - 310, 118),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1, cv2.LINE_AA)

    status = "TRACKING" if tip is not None else "SHOW HAND"
    cv2.putText(canvas, status, (screen_w // 2 - 62, screen_h - 118),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 220, 120) if tip is not None else (80, 80, 220),
                2, cv2.LINE_AA)
    if note:
        cv2.putText(canvas, note, (screen_w // 2 - 220, 132),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1)

    bar_w, bar_h = 560, 18
    x0 = (screen_w - bar_w) // 2
    y0 = screen_h - 86
    cv2.rectangle(canvas, (x0, y0), (x0 + bar_w, y0 + bar_h), (60, 60, 60), 1)
    fill = int(bar_w * max(0.0, min(1.0, progress)))
    if fill > 0:
        cv2.rectangle(canvas, (x0, y0), (x0 + fill, y0 + bar_h),
                      (0, 200, 255), -1)

    if phase == "intro":
        help_text = "SPACE start   |   Esc/q cancel"
    else:
        help_text = "SPACE capture   |   R redo point   |   Esc/q cancel"
    cv2.putText(canvas, help_text, (20, screen_h - 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 150), 1)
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
    p.add_argument("--capture", type=float, default=0.8,
                   help="seconds to average after pressing SPACE")
    p.add_argument("--monitor", default="auto",
                   help="auto | primary | monitor index (see --list-monitors)")
    p.add_argument("--list-monitors", action="store_true")
    p.add_argument("--no-flip", action="store_true")
    args = p.parse_args()

    if args.list_monitors:
        print_monitors()
        return 0
    if not args.model.exists():
        raise SystemExit(f"model not found: {args.model}")

    mon = select_monitor(args.monitor)
    screen_w, screen_h = mon["width"], mon["height"]
    print(f"monitor {mon['width']}x{mon['height']} at "
          f"({mon['left']}, {mon['top']})"
          f"{' primary' if mon['primary'] else ''}"
          f" | use --list-monitors / --monitor N to change")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    model = YOLO(str(args.model))
    cv2.namedWindow("calibrate", cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
    cv2.imshow("calibrate", np.zeros((screen_h, screen_w, 3), np.uint8))
    cv2.waitKey(1)
    if not place_borderless("calibrate", mon["left"], mon["top"],
                            screen_w, screen_h):
        print("WARNING: could not place borderless window; using fullscreen")
        cv2.moveWindow("calibrate", mon["left"], mon["top"])
        cv2.setWindowProperty("calibrate", cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN)

    cam_pts, scr_pts = [], []
    frame_size = None
    space_until = 0.0
    note = ""
    note_t = 0.0
    started = False
    try:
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
            if now - note_t > 2.0:
                note = ""
            target = (screen_w // 2, screen_h // 2)
            canvas = compose(screen_w, screen_h, frame, tip, target, None,
                             "intro", 0.0, note)
            cv2.imshow("calibrate", canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                raise SystemExit("calibration cancelled")
            if key in (32, 13) and now >= space_until:
                if tip is None:
                    note = "hand not detected - show your hand first"
                    note_t = now
                    space_until = now + 0.4
                    continue
                started = True
                space_until = now + 0.4
                break
    finally:
        pass

    if not started:
        cap.release()
        cv2.destroyAllWindows()
        raise SystemExit("calibration cancelled")

    try:
        for idx, ((fx, fy), (mx, my)) in enumerate(
                zip(DISPLAY_FRACTIONS, MAP_FRACTIONS)):
            target = (int(fx * (screen_w - 1)), int(fy * (screen_h - 1)))
            mapped = (int(mx * (screen_w - 1)), int(my * (screen_h - 1)))
            phase = "aim"
            samples = []
            capture_start = 0.0
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise SystemExit("camera read failed")
                if not args.no_flip:
                    frame = cv2.flip(frame, 1)
                now = time.perf_counter()
                tip = detect_tip(model, frame, args.conf, args.min_kpt_conf,
                                 args.device)
                if now - note_t > 2.0:
                    note = ""

                if phase == "capture":
                    if tip is None:
                        phase = "aim"
                        samples = []
                        note = "hand lost - retry this point"
                        note_t = now
                    else:
                        samples.append(tip)
                        if now - capture_start >= args.capture:
                            pts = np.asarray(samples, dtype=np.float64)
                            med = np.median(pts, axis=0)
                            cam_pts.append(med.tolist())
                            scr_pts.append([float(mapped[0]), float(mapped[1])])
                            print(f"point {idx + 1}: camera "
                                  f"({med[0]:.1f}, {med[1]:.1f}) "
                                  f"display {target} -> screen {mapped}")
                            break

                progress = 0.0
                if phase == "capture":
                    progress = (now - capture_start) / max(args.capture, 1e-3)
                canvas = compose(screen_w, screen_h, frame, tip, target, idx,
                                 phase, progress, note)
                cv2.imshow("calibrate", canvas)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    raise SystemExit("calibration cancelled")
                if key == ord("r"):
                    phase = "aim"
                    samples = []
                    note = "point reset"
                    note_t = now
                if key in (32, 13) and now >= space_until:
                    if tip is None:
                        note = "hand not detected - show your hand"
                        note_t = now
                    else:
                        phase = "capture"
                        capture_start = now
                        samples = []
                    space_until = now + 0.35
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
        "monitor": [int(mon["left"]), int(mon["top"]),
                    int(screen_w), int(screen_h)],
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
