"""Self-collected gesture clips for domain adaptation.

For each class and repetition: read the class hint, wait for the countdown,
perform for `--perform` seconds, and save a clip. Existing clips are skipped,
so an interrupted session can be resumed. Writes labels.csv and session.json.

Usage:
    python scripts/record_self.py --session S1 --list-monitors
    python scripts/record_self.py --session S1
    python scripts/record_self.py --session S1 --classes P1F,P2F --reps 3  # test
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.control.screen import print_monitors, select_monitor  # noqa: E402

CLASS_INFO = {
    "NOG": ("NO GESTURE", "relaxed hands, no gesture"),
    "P1F": ("POINT 1", "index only, hold the point"),
    "P2F": ("POINT 2", "index + middle, hold"),
    "C1F": ("CLICK 1", "tap index twice"),
    "C2F": ("CLICK 2", "tap index + middle twice"),
    "TUP": ("SWIPE UP", "open palm, swipe up twice"),
    "TDN": ("SWIPE DOWN", "open palm, swipe down twice"),
    "TLT": ("SWIPE LEFT", "open palm, swipe left twice"),
    "TRT": ("SWIPE RIGHT", "open palm, swipe right twice"),
    "OP2": ("OPEN x2", "open -> fist -> open, twice"),
    "2C1": ("DOUBLE CLICK 1", "double-tap index twice"),
    "2C2": ("DOUBLE CLICK 2", "double-tap index + middle twice"),
    "ZIN": ("ZOOM IN", "two hands move apart, twice"),
    "ZOT": ("ZOOM OUT", "two hands move together, twice"),
    "GRB": ("GRAB", "open then close to a grab, twice"),
}
CLASS_ORDER = ["NOG", "P1F", "P2F", "C1F", "C2F", "TUP", "TDN", "TLT",
               "TRT", "OP2", "2C1", "2C2", "ZIN", "ZOT", "GRB"]

HAND_MODE = {
    "NOG": ("BOTH HANDS VISIBLE - NO ACTION", (200, 200, 200)),
    "ZIN": ("TWO HANDS", (0, 255, 120)),
    "ZOT": ("TWO HANDS", (0, 255, 120)),
}
DEFAULT_HAND_MODE = ("ONE HAND ONLY (SAME HAND)", (0, 220, 255))

W, H = 960, 720


def beep(freq, ms=70, enabled=True):
    if not enabled or os.name != "nt":
        return
    try:
        import winsound
        winsound.Beep(int(freq), int(ms))
    except Exception:
        pass


def draw(frame, session, cls, rep, reps, state, count, progress,
         paused, note=""):
    canvas = cv2.resize(frame, (W, H), interpolation=cv2.INTER_LINEAR)
    cv2.rectangle(canvas, (0, 0), (W, 112), (18, 18, 18), -1)
    title, desc = CLASS_INFO.get(cls, (cls, ""))
    cv2.putText(canvas, f"{session}   {cls}  {title}", (18, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    cv2.putText(canvas, desc, (18, 64),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (190, 190, 190), 1)
    mode, mode_color = HAND_MODE.get(cls, DEFAULT_HAND_MODE)
    cv2.putText(canvas, mode, (18, 98),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, mode_color, 2)
    cv2.putText(canvas, f"{rep}/{reps}", (W - 130, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)

    center = (W // 2, H // 2)
    if state == "intro":
        lines = [("SELF-COLLECTED DATA", 1.0),
                 (f"{session}: {reps} reps per class", 0.65),
                 ("SPACE start   |   q quit", 0.65)]
        for i, (text, scale) in enumerate(lines):
            size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0]
            cv2.putText(canvas, text, ((W - size[0]) // 2, 240 + i * 70),
                        cv2.FONT_HERSHEY_SIMPLEX, scale,
                        (255, 255, 255) if i == 0 else (200, 200, 200), 2)
    elif state == "class_intro":
        text = f"NEXT: {cls}"
        size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.3, 3)[0]
        cv2.putText(canvas, text, ((W - size[0]) // 2, H // 2 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 180), 3)
    elif state == "prepare":
        text = "GET READY"
        size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
        cv2.putText(canvas, text, ((W - size[0]) // 2, H // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 220, 255), 3)
    elif state == "countdown":
        text = str(count)
        size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 3.0, 5)[0]
        cv2.putText(canvas, text, ((W - size[0]) // 2, H // 2 + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 255, 255), 5)
    elif state == "perform":
        text = "PERFORM"
        size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.3, 3)[0]
        cv2.putText(canvas, text, ((W - size[0]) // 2, H // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 80, 255), 3)
        cv2.circle(canvas, (W // 2 - size[0] // 2 - 40, H // 2 - 14),
                   12, (0, 0, 255), -1)
    elif state == "rest":
        text = "SAVED" if progress >= 1.0 else "REST"
        size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0]
        cv2.putText(canvas, text, ((W - size[0]) // 2, H // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (120, 255, 120), 2)

    if paused:
        text = "PAUSED  (p resume)"
        size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        cv2.putText(canvas, text, ((W - size[0]) // 2, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 120, 255), 2)
    if note:
        cv2.putText(canvas, note, (18, H - 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1)

    bar_w = W - 40
    cv2.rectangle(canvas, (20, H - 42), (20 + bar_w, H - 22), (60, 60, 60), 1)
    fill = int(bar_w * max(0.0, min(1.0, progress)))
    if fill:
        cv2.rectangle(canvas, (20, H - 42), (20 + fill, H - 22),
                      (0, 200, 255), -1)
    cv2.putText(canvas, "SPACE start | p pause | s skip class | q quit",
                (20, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (150, 150, 150), 1)
    return canvas


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--session", default="S1", choices=["S1", "S2", "S3"])
    p.add_argument("--classes", default=None,
                   help="comma-separated subset, e.g. P1F,P2F")
    p.add_argument("--reps", type=int, default=15)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--out-root", type=Path, default=ROOT / "data" / "self")
    p.add_argument("--monitor", default="auto")
    p.add_argument("--list-monitors", action="store_true")
    p.add_argument("--prepare", type=float, default=1.2)
    p.add_argument("--countdown", type=float, default=2.0)
    p.add_argument("--perform", type=float, default=2.0)
    p.add_argument("--rest", type=float, default=0.6)
    p.add_argument("--class-intro", type=float, default=2.0)
    p.add_argument("--notes", default="")
    p.add_argument("--no-flip", action="store_true")
    p.add_argument("--no-beep", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--headless", action="store_true")
    args = p.parse_args()

    if args.list_monitors:
        print_monitors()
        return 0
    if args.reps < 1:
        raise SystemExit("--reps must be >= 1")

    classes = CLASS_ORDER
    if args.classes:
        wanted = [c.strip() for c in args.classes.split(",") if c.strip()]
        classes = [c for c in CLASS_ORDER if c in wanted]
        if not classes:
            raise SystemExit("no valid classes")

    root = args.out_root / args.session
    root.mkdir(parents=True, exist_ok=True)
    labels_path = root / "labels.csv"
    session_path = root / "session.json"
    beeps = not args.no_beep and not args.headless

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    ok, first = cap.read()
    if not ok:
        raise SystemExit("camera read failed")
    if not args.no_flip:
        first = cv2.flip(first, 1)
    fh, fw = first.shape[:2]
    print(f"camera {fw}x{fh} | session {args.session} | "
          f"{len(classes)} classes x {args.reps} reps | out {root}")

    if not args.dry_run and not session_path.exists():
        session_path.write_text(json.dumps({
            "session": args.session,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "camera": args.camera,
            "width": fw, "height": fh, "fps": 30.0,
            "flip": not args.no_flip,
            "reps": args.reps,
            "classes": classes,
            "timings": {"prepare": args.prepare,
                        "countdown": args.countdown,
                        "perform": args.perform,
                        "rest": args.rest},
            "notes": args.notes,
        }, indent=2), encoding="utf-8")

    if not args.dry_run and not labels_path.exists():
        with labels_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                ["session", "class", "rep", "file", "started_at",
                 "width", "height", "fps", "flip"])

    if not args.headless:
        mon = select_monitor(args.monitor)
        print(f"window monitor {mon['width']}x{mon['height']} at "
              f"({mon['left']}, {mon['top']})")
        cv2.namedWindow("self-collect", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("self-collect", W, H)
        cv2.moveWindow("self-collect", mon["left"] + 40, mon["top"] + 40)
        if hasattr(cv2, "WND_PROP_TOPMOST"):
            try:
                cv2.setWindowProperty("self-collect", cv2.WND_PROP_TOPMOST, 1)
            except Exception:
                pass

    cls_i = 0
    rep = 1
    state = "intro"
    t_state = time.perf_counter()
    paused = False
    paused_at = 0.0
    writer = None
    clip_path = None
    clip_done = True
    count_shown = None
    note = ""
    n_done = 0
    total_reps = len(classes) * args.reps

    def clip_for(cls, r):
        return root / cls / f"{args.session}_{cls}_{r:03d}.mp4"

    def skip_existing():
        nonlocal rep, cls_i
        while cls_i < len(classes):
            while (rep <= args.reps and not args.overwrite
                   and clip_for(classes[cls_i], rep).exists()):
                rep += 1
            if rep <= args.reps:
                return True
            cls_i += 1
            rep = 1
        return False

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if not args.no_flip:
                frame = cv2.flip(frame, 1)
            now = time.perf_counter()
            key = 255 if args.headless else (cv2.waitKey(1) & 0xFF)

            if key in (27, ord("q")):
                break
            if key == ord("p") and state != "perform":
                if paused:
                    t_state += now - paused_at
                    paused = False
                else:
                    paused_at = now
                    paused = True
            if key == ord("s") and state != "perform" and cls_i < len(classes):
                cls_i += 1
                rep = 1
                if not skip_existing():
                    state = "done"
                    break
                state = "class_intro"
                t_state = now
                note = "class skipped"

            if paused:
                canvas = draw(frame, args.session, classes[cls_i], rep,
                              args.reps, state, 1, 0.0, True, note)
                if not args.headless:
                    cv2.imshow("self-collect", canvas)
                continue

            elapsed = now - t_state
            count = 1

            if state == "intro":
                if args.headless or key in (32, 13):
                    if not skip_existing():
                        state = "done"
                        break
                    state = "class_intro"
                    t_state = now
                canvas = draw(frame, args.session, classes[cls_i], rep,
                              args.reps, "intro", 1, 0.0, False, note)
                if not args.headless:
                    cv2.imshow("self-collect", canvas)
                continue

            if state == "class_intro":
                if elapsed >= args.class_intro:
                    state = "prepare"
                    t_state = now
            elif state == "prepare":
                if elapsed >= args.prepare:
                    state = "countdown"
                    t_state = now
                    count_shown = None
            elif state == "countdown":
                remain = args.countdown - elapsed
                count = max(1, int(math.ceil(remain)))
                if remain <= 0:
                    state = "perform"
                    t_state = now
                    count_shown = None
                    beep(1200, 100, beeps)
                    clip_path = clip_for(classes[cls_i], rep)
                    clip_path.parent.mkdir(parents=True, exist_ok=True)
                    clip_done = False
                    if not args.dry_run:
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(str(clip_path), fourcc, 30.0,
                                                 (fw, fh))
                        if not writer.isOpened():
                            raise SystemExit(f"cannot open writer {clip_path}")
                elif count != count_shown:
                    count_shown = count
                    beep(800, 70, beeps)
            elif state == "perform":
                if writer is not None:
                    writer.write(frame)
                if elapsed >= args.perform:
                    if writer is not None:
                        writer.release()
                        writer = None
                        with labels_path.open("a", newline="",
                                              encoding="utf-8") as f:
                            csv.writer(f).writerow([
                                args.session, classes[cls_i], rep,
                                str(clip_path.relative_to(args.out_root).as_posix()),
                                time.strftime("%Y-%m-%d %H:%M:%S"),
                                fw, fh, 30.0, int(not args.no_flip)])
                    n_done += 1
                    clip_done = True
                    beep(600, 90, beeps)
                    state = "rest"
                    t_state = now
            elif state == "rest":
                if elapsed >= args.rest:
                    rep += 1
                    if rep > args.reps:
                        cls_i += 1
                        rep = 1
                    if not skip_existing():
                        state = "done"
                        break
                    state = "class_intro"
                    t_state = now

            if state == "done":
                break

            if state == "countdown":
                progress = 0.0
            elif state == "perform":
                progress = min(1.0, elapsed / max(args.perform, 1e-6))
            else:
                progress = n_done / max(1, total_reps)

            canvas = draw(frame, args.session, classes[cls_i], rep,
                          args.reps, state,
                          count, progress, False, note)
            if not args.headless:
                cv2.imshow("self-collect", canvas)
    finally:
        if writer is not None:
            writer.release()
        if clip_path is not None and not clip_done:
            try:
                clip_path.unlink()
                print(f"removed partial clip {clip_path}")
            except OSError:
                pass
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()

    print(f"recorded {n_done} clips | labels {labels_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
