"""V1 + V2 live pipeline: YOLO-pose -> tracker -> features -> GRU ONNX.

Optional layers on top of the same pipeline:
  --mouse          geometric mouse (cursor / click / drag / scroll)
  --two-hand-mouse one hand points, the other clicks
  --demo hockey    two-hand air hockey
  --demo 3d        pinch-driven 3D object viewer
  --demo fruit     two-hand fruit slicing

Usage:
    python scripts/v1v2_live.py
    python scripts/v1v2_live.py --mouse --dry-run
    python scripts/v1v2_live.py --demo 3d --mouse
    python scripts/v1v2_live.py --headless --frames 90
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features.hand_features import TrackFeatureState  # noqa: E402
from src.features.rules import GestureRules, Stabilizer  # noqa: E402
from src.tracking.simple_tracker import HandObservation, SimpleHandTracker  # noqa: E402
from src.app.hockey import AirHockey  # noqa: E402
from src.app.manip3d import Manip3D  # noqa: E402
from src.app.fruit import FruitNinja  # noqa: E402

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]
COLORS = [(0, 255, 0), (0, 160, 255), (255, 128, 0), (255, 0, 200), (0, 255, 255)]


def plausible(box, kpts, kconf, min_box, min_kpt_conf, min_inside):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if w < min_box or h < min_box:
        return False
    ar = w / max(h, 1e-6)
    if ar < 0.30 or ar > 3.0:
        return False
    if float(kconf.mean()) < min_kpt_conf:
        return False
    inside = ((kpts[:, 0] >= x1) & (kpts[:, 0] <= x2) &
              (kpts[:, 1] >= y1) & (kpts[:, 1] <= y2)).mean()
    if inside < min_inside:
        return False
    palm = float(np.linalg.norm(kpts[0] - kpts[9]))
    return palm >= 0.10 * math.hypot(w, h)


def assign_sides(tracks, state=None, now=0.0):
    """Assign Left/Right; keep sides sticky once two hands are established."""
    if not tracks:
        return {}
    if state is None:
        if len(tracks) == 1:
            return {tracks[0].track_id: "Right"}
        ordered = sorted(tracks, key=lambda t: (t.box[0] + t.box[2]) / 2)
        return {ordered[0].track_id: "Left", ordered[-1].track_id: "Right"}

    present = {t.track_id for t in tracks}
    for tid in list(state):
        if tid not in present and now - state[tid][1] > 1.0:
            state.pop(tid)

    if len(tracks) >= 2:
        sides = [state.get(t.track_id, (None, 0.0))[0] for t in tracks[:2]]
        if None in sides or len(set(sides)) < 2:
            ordered = sorted(tracks, key=lambda t: (t.box[0] + t.box[2]) / 2)
            state[ordered[0].track_id] = ("Left", now)
            state[ordered[-1].track_id] = ("Right", now)

    for tr in tracks:
        if tr.track_id not in state:
            used = {s for s, _ in state.values()}
            if len(tracks) == 1 and not used:
                side = "Right"
            else:
                side = "Left" if "Left" not in used else "Right"
            state[tr.track_id] = (side, now)
        else:
            state[tr.track_id] = (state[tr.track_id][0], now)
    return {tr.track_id: state[tr.track_id][0] for tr in tracks}


def draw(frame, tracks, labels):
    for tr in tracks:
        color = COLORS[tr.track_id % len(COLORS)]
        x1, y1, x2, y2 = [int(v) for v in tr.box]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = labels.get(tr.track_id, f"#{tr.track_id}")
        cv2.putText(frame, text, (x1, max(20, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        pts = tr.kpts.astype(int)
        for a, b in CONNECTIONS:
            cv2.line(frame, tuple(pts[a]), tuple(pts[b]), color, 1)
        for p in pts:
            cv2.circle(frame, tuple(p), 2, (0, 0, 255), -1)


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=ROOT / "runs" / "pose" / "full" / "best.pt")
    p.add_argument("--onnx", type=Path,
                   default=ROOT / "runs" / "export" / "gesture_gru.onnx")
    p.add_argument("--meta", type=Path, default=ROOT / "data" / "gesture" / "meta.json")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--source", default=None,
                   help="camera index or video path; overrides --camera")
    p.add_argument("--loop", action="store_true", help="loop a video source")
    p.add_argument("--no-flip", action="store_true")
    p.add_argument("--snapshot", type=Path, default=None,
                   help="headless: save annotated frames to this directory")
    p.add_argument("--record", type=Path, default=None,
                   help="write annotated output video (mp4)")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--min-kpt-conf", type=float, default=0.30)
    p.add_argument("--min-box", type=float, default=30.0)
    p.add_argument("--min-inside", type=float, default=0.60)
    p.add_argument("--min-hits", type=int, default=2)
    p.add_argument("--max-age", type=float, default=1.0)
    p.add_argument("--max-tracks", type=int, default=2)
    p.add_argument("--kpt-alpha", type=float, default=0.65,
                   help="keypoint EMA alpha; higher = less lag")
    p.add_argument("--conf-gesture", type=float, default=0.50)
    p.add_argument("--device", default="0")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--frames", type=int, default=0)
    p.add_argument("--no-gru", action="store_true")
    # hybrid mouse layer
    p.add_argument("--mouse", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--active-x", type=float, nargs=2, default=(0.25, 0.75),
                   metavar=("X0", "X1"))
    p.add_argument("--active-y", type=float, nargs=2, default=(0.30, 0.70),
                   metavar=("Y0", "Y1"))
    p.add_argument("--calibration", type=Path, default=None,
                   help="5-point homography JSON from scripts/calibrate.py")
    p.add_argument("--mincutoff", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=0.012)
    p.add_argument("--deadzone", type=float, default=1.5)
    p.add_argument("--scroll-gain", type=float, default=0.25)
    p.add_argument("--scroll-deadzone", type=float, default=12.0)
    p.add_argument("--scroll-expo", type=float, default=1.5)
    p.add_argument("--scroll-max-speed", type=float, default=72.0)
    p.add_argument("--scroll-invert", action="store_true")
    p.add_argument("--pinch-latch", type=float, default=0.55)
    p.add_argument("--pinch-unlatch", type=float, default=0.65)
    p.add_argument("--two-hand-mouse", action="store_true",
                   help="one hand points, the other clicks")
    p.add_argument("--point-side", choices=["left", "right"], default="right")
    p.add_argument("--click-enter", type=float, default=0.40)
    p.add_argument("--click-exit", type=float, default=0.52)
    p.add_argument("--click-sep", type=float, default=0.04)
    p.add_argument("--drag-move", type=float, default=16.0)
    p.add_argument("--drag-gain", type=float, default=2.0)
    p.add_argument("--raw-pinch-enter", type=float, default=0.40)
    p.add_argument("--raw-pinch-exit", type=float, default=0.50)
    p.add_argument("--click-hold", type=float, default=0.04)
    p.add_argument("--click-context", type=float, default=0.8)
    p.add_argument("--pause-hold", type=float, default=0.4)
    p.add_argument("--resume-hold", type=float, default=0.8)
    p.add_argument("--cursor-source", choices=["tip", "mcp"], default="tip")
    p.add_argument("--stable-frames", type=int, default=3)
    p.add_argument("--min-hold", type=float, default=0.15)
    p.add_argument("--click-sensitivity", choices=["strict", "normal", "easy"],
                   default="normal",
                   help="preset for click thresholds; easy is more forgiving")
    p.add_argument("--preview-scale", type=float, default=1.0,
                   help="scale the camera preview window (0.5 = half size)")
    # two-hand demo / mode switching
    p.add_argument("--game", action="store_true",
                   help="alias for --demo hockey")
    p.add_argument("--demo", choices=["hockey", "3d", "fruit"], default=None)
    p.add_argument("--hockey-target", type=int, default=3)
    p.add_argument("--hockey-time", type=float, default=90.0)
    p.add_argument("--hockey-speed", type=float, default=200.0)
    p.add_argument("--fruit-lives", type=int, default=5)
    p.add_argument("--fruit-time", type=float, default=60.0)
    p.add_argument("--enter-hold", type=float, default=0.6)
    p.add_argument("--exit-hold", type=float, default=1.0)
    args = p.parse_args()

    if args.demo is None and args.game:
        args.demo = "hockey"
    args.game = args.demo is not None

    # A forgiving preset for demos / first-time use.  Explicit values passed
    # after this preset are intentionally overridden; use normal for tuning.
    if args.click_sensitivity == "easy":
        args.raw_pinch_enter = max(args.raw_pinch_enter, 0.48)
        args.raw_pinch_exit = max(args.raw_pinch_exit, 0.58)
        args.click_enter = max(args.click_enter, 0.48)
        args.click_exit = max(args.click_exit, 0.60)
        args.click_sep = min(args.click_sep, 0.03)
        args.pinch_latch = max(args.pinch_latch, 0.62)
        args.pinch_unlatch = max(args.pinch_unlatch, 0.75)
        args.click_context = max(args.click_context, 1.0)
        args.drag_move = max(args.drag_move, 22.0)
    elif args.click_sensitivity == "strict":
        args.raw_pinch_enter = min(args.raw_pinch_enter, 0.32)
        args.raw_pinch_exit = min(args.raw_pinch_exit, 0.42)
        args.click_enter = min(args.click_enter, 0.32)
        args.click_exit = min(args.click_exit, 0.44)
        args.click_sep = max(args.click_sep, 0.05)
        args.pinch_latch = min(args.pinch_latch, 0.45)
        args.pinch_unlatch = min(args.pinch_unlatch, 0.55)
        args.drag_move = min(args.drag_move, 12.0)

    if not args.model.exists():
        raise SystemExit(f"model not found: {args.model}")
    if not args.meta.exists():
        raise SystemExit(f"meta not found: {args.meta}")
    meta = json.loads(args.meta.read_text(encoding="utf-8"))
    classes = [meta["classes"][str(i)] for i in range(len(meta["classes"]))]
    T = int(meta["T"])

    use_gru = not args.no_gru and args.onnx.exists()
    if not args.no_gru and not args.onnx.exists():
        print(f"[warn] onnx not found: {args.onnx}; running detector only")
    sess = None
    in_name = out_name = None
    if use_gru:
        sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name

    src = args.source if args.source is not None else str(args.camera)
    try:
        src_id = int(src)
    except ValueError:
        src_id = src
    is_camera = isinstance(src_id, int)
    cap = cv2.VideoCapture(src_id)
    if not cap.isOpened():
        raise SystemExit(f"cannot open source {src_id}")
    if is_camera:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
    flip = is_camera and not args.no_flip

    model = YOLO(str(args.model))
    tracker = SimpleHandTracker(max_tracks=args.max_tracks,
                                min_hits=args.min_hits,
                                max_age=args.max_age,
                                iou_thr=0.12 if (args.game and not args.mouse) else 0.2,
                                alpha_kpt=0.90 if (args.game and not args.mouse) else args.kpt_alpha)

    if args.headless and args.mouse and not args.dry_run:
        raise SystemExit("--headless with --mouse requires --dry-run")
    mouse = None
    mapper = None
    if args.mouse:
        from src.control.cursor import FixedRegionMapper, HomographyMapper
        from src.control.mouse import MouseController
        mouse = MouseController(
            dry_run=args.dry_run,
            drag_move_px=args.drag_move,
            drag_gain=args.drag_gain,
            raw_pinch_enter=args.raw_pinch_enter,
            raw_pinch_exit=args.raw_pinch_exit,
            click_min_hold_s=args.click_hold,
            click_context_s=args.click_context,
            deadzone_px=args.deadzone,
            scroll_gain=args.scroll_gain,
            scroll_deadzone=args.scroll_deadzone,
            scroll_expo=args.scroll_expo,
            scroll_max_speed=args.scroll_max_speed,
            scroll_invert=args.scroll_invert,
            mincutoff=args.mincutoff,
            beta=args.beta,
            cursor_source=args.cursor_source,
            pinch_latch=args.pinch_latch,
            pinch_unlatch=args.pinch_unlatch,
        )
        mapper = FixedRegionMapper(tuple(args.active_x), tuple(args.active_y))
        if args.calibration is not None:
            try:
                mapper = HomographyMapper.from_file(args.calibration)
            except Exception as exc:
                raise SystemExit(f"cannot load calibration: {exc}")
            cal = json.loads(args.calibration.read_text(encoding="utf-8"))
            if cal.get("monitor"):
                mouse.set_screen_rect(cal["monitor"])
            print(f"calibration {args.calibration} | "
                  f"reproj {cal.get('reproj_mean_px', 0.0):.1f}px | "
                  f"screen {mouse.screen_w}x{mouse.screen_h} "
                  f"at ({mouse.screen_left}, {mouse.screen_top})")

    two = None
    if args.mouse and args.two_hand_mouse:
        from src.control.two_hand_mouse import TwoHandMouse
        two = TwoHandMouse(mouse, enter=args.click_enter, exit=args.click_exit,
                           sep=args.click_sep, drag_move_px=args.drag_move)
        print(f"two-hand mouse: point {args.point_side} | "
              f"pinch=left click, thumb-middle=right click")
    elif args.two_hand_mouse:
        print("[warn] --two-hand-mouse needs --mouse")

    rules = {}
    stabs = {}

    def stable_of(tid, feat, now):
        r = rules.get(tid)
        if r is None:
            r = rules[tid] = GestureRules()
        s = stabs.get(tid)
        if s is None:
            s = stabs[tid] = Stabilizer(enter_frames=args.stable_frames,
                                        exit_frames=args.stable_frames,
                                        min_hold_s=args.min_hold)
        if feat is None:
            return s.update("NONE", now)
        return s.update(r.update(feat), now)

    mouse_state = "RUNNING"
    demo = None
    mode = "DEMO" if (args.game and not args.mouse) else "MOUSE"
    need_hands = 2 if args.demo == "hockey" else 1
    demo_active = True
    demo_lost_since = None
    need_reset = True
    enter_since = None
    last_now = None

    states = {}
    last_label = {}
    side_state = {}
    times = deque(maxlen=30)
    infer_all = []
    proc_all = []
    t_first = None
    t_last = None
    n = 0
    writer = None

    def write_record(img):
        nonlocal writer
        if writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            if args.record.parent:
                args.record.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(args.record), fourcc, 30.0,
                                     (img.shape[1], img.shape[0]))
        writer.write(img)

    print(f"model {args.model.name} | gru {'on' if use_gru else 'off'} | T={T}")
    print(f"mouse {'on' if args.mouse else 'off'} | dry_run={args.dry_run} | "
          f"demo {args.demo or 'off'} | mode {mode}")
    if args.mouse:
        print(f"click sensitivity {args.click_sensitivity} | "
              f"raw pinch {args.raw_pinch_enter:.2f}/{args.raw_pinch_exit:.2f} | "
              f"click {args.click_enter:.2f}/{args.click_exit:.2f} | "
              f"drag move {args.drag_move:.0f}px")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if args.loop and not is_camera:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break
            if flip:
                frame = cv2.flip(frame, 1)
            t_proc = time.perf_counter()

            t0 = time.perf_counter()
            res = model.predict(frame, imgsz=640, conf=args.conf,
                                device=args.device, verbose=False)[0]
            infer_ms = (time.perf_counter() - t0) * 1000
            now = time.perf_counter()

            obs = []
            if res.boxes is not None and len(res.boxes) > 0:
                boxes = res.boxes.xyxy.cpu().numpy()
                scores = res.boxes.conf.cpu().numpy()
                kpts = (res.keypoints.xy.cpu().numpy()
                        if res.keypoints is not None else np.zeros((len(boxes), 21, 2)))
                kconfs = None
                if res.keypoints is not None:
                    kconfs = getattr(res.keypoints, "conf", None)
                    if kconfs is not None:
                        kconfs = kconfs.cpu().numpy()
                if kconfs is None or len(kconfs) != len(boxes):
                    kconfs = np.ones((len(boxes), 21), dtype=np.float32)
                for box, score, kp, kc in zip(boxes, scores, kpts, kconfs):
                    if plausible(box, kp, kc, args.min_box,
                                 args.min_kpt_conf, args.min_inside):
                        obs.append(HandObservation(box, kp, float(score)))

            tracks = tracker.update(obs, now)
            sides = assign_sides(tracks, side_state, now)
            gru_ms = 0.0
            feats = {}

            for tr in tracks:
                side = sides.get(tr.track_id, "Right")
                st = states.get(tr.track_id)
                if st is None:
                    st = TrackFeatureState(T=T)
                    states[tr.track_id] = st

                observed = (now - tr.last_t) < 1e-3
                if not observed:
                    if now - st.last_t > 0.30:
                        last_label[tr.track_id] = f"#{tr.track_id} LOST"
                    continue

                if now - st.last_t > 0.10:
                    st.reset()
                    if tr.track_id in rules:
                        rules[tr.track_id].reset()
                    if tr.track_id in stabs:
                        stabs[tr.track_id].reset()
                feat = st.update(tr.kpts, side, now)
                if feat is not None:
                    feats[tr.track_id] = feat

                if use_gru and st.ready():
                    t1 = time.perf_counter()
                    logits = sess.run([out_name], {in_name: st.batch()})[0][0]
                    gru_ms = (time.perf_counter() - t1) * 1000
                    prob = softmax(logits)
                    idx = int(prob.argmax())
                    conf = float(prob[idx])
                    name = classes[idx]
                    if conf < args.conf_gesture:
                        name = "low"
                    st.label, st.conf = name, conf
                    last_label[tr.track_id] = f"#{tr.track_id} {name} {conf:.2f} {side[0]}"
                elif use_gru:
                    last_label[tr.track_id] = f"#{tr.track_id} warmup"
                else:
                    last_label[tr.track_id] = f"#{tr.track_id} {side[0]}"

            geoms = {tr.track_id: stable_of(tr.track_id, feats.get(tr.track_id), now)
                     for tr in tracks}

            if args.game and demo is None:
                fw, fh = frame.shape[1], frame.shape[0]
                if args.demo == "hockey":
                    demo = AirHockey(fw, fh, target=args.hockey_target,
                                     duration=args.hockey_time,
                                     base_speed=args.hockey_speed)
                elif args.demo == "3d":
                    demo = Manip3D(fw, fh)
                else:
                    demo = FruitNinja(fw, fh, duration=args.fruit_time,
                                      lives=args.fruit_lives)
                need_reset = True

            primary = max(tracks, key=lambda t: (t.box[0] + t.box[2]) / 2) if tracks else None
            pfeat = feats.get(primary.track_id) if primary is not None else None
            geom = geoms.get(primary.track_id, "NONE") if primary is not None else "NONE"
            th_point = None
            th_click = None
            th_stable = "NONE"
            th_point_side = "?"
            th_click_side = "?"

            # single-hand mouse <-> two-hand demo
            if args.game:
                if mode == "MOUSE":
                    open_hands = sum(1 for g in geoms.values() if g == "OPEN")
                    ready = (two is None and len(feats) >= 2 and open_hands >= 2)
                    if ready:
                        if enter_since is None:
                            enter_since = now
                        if now - enter_since >= args.enter_hold:
                            mode = "DEMO"
                            need_reset = True
                            enter_since = None
                            demo_lost_since = None
                            tracker.alpha_kpt = 0.90
                            tracker.iou_thr = 0.12
                            if mouse is not None:
                                mouse.on_hand_lost()
                                mouse_state = "RUNNING"
                            if two is not None:
                                two.reset()
                    else:
                        enter_since = None
                else:
                    fist_out = any(
                        g == "FIST" and stabs[tid].held(now) >= args.exit_hold
                        for tid, g in geoms.items())
                    if fist_out:
                        mode = "MOUSE"
                        tracker.alpha_kpt = args.kpt_alpha
                        tracker.iou_thr = 0.2
                        if mouse is not None:
                            mouse.on_hand_lost()
                            mouse_state = "RUNNING"
                        if two is not None:
                            two.reset()

            if mode == "DEMO":
                if need_reset:
                    demo.reset(now)
                    need_reset = False
                demo_active = len(feats) >= need_hands
                if demo_active:
                    demo_lost_since = None
                else:
                    if demo_lost_since is None:
                        demo_lost_since = now
                    demo_active = (now - demo_lost_since) < 0.5
                if demo_active:
                    inputs = {}
                    for tid, f in feats.items():
                        side = sides.get(tid)
                        if side is None:
                            continue
                        px = f.palm[0] / max(frame.shape[1], 1)
                        py = f.palm[1] / max(frame.shape[0], 1)
                        if side == "Left":
                            u = 2.0 * px
                        else:
                            u = 2.0 * (px - 0.5)
                        v = py
                        inputs[side] = {"u": u, "v": v, "tip": f.tip,
                                        "palm": f.palm, "pinch": float(f.pinch),
                                        "geom": geoms.get(tid, "NONE")}
                    if inputs:
                        demo.set_inputs(inputs, now)
                    dt = 0.0 if last_now is None else now - last_now
                    demo.update(now, dt)
                    last_now = now
                else:
                    demo.set_inputs({}, now)
                    last_now = None
            elif mouse is not None and two is not None:
                point_tid = next(
                    (tid for tid, side in sides.items()
                     if side.lower() == args.point_side), None)
                click_tid = next((tid for tid in sides if tid != point_tid), None)
                th_point = feats.get(point_tid) if point_tid is not None else None
                th_click = feats.get(click_tid) if click_tid is not None else None
                th_stable = (geoms.get(point_tid, "NONE")
                             if point_tid is not None else "NONE")
                th_point_side = sides.get(point_tid, "?")
                th_click_side = sides.get(click_tid, "?")
                if th_point is None:
                    mouse.on_hand_lost()
                    two.reset()
                elif mouse_state == "RUNNING":
                    if (th_stable == "FIST"
                            and stabs[point_tid].held(now) >= args.pause_hold):
                        mouse.pause()
                        two.reset()
                        mouse_state = "PAUSED"
                    else:
                        two.update(th_stable, th_point, th_click, mapper,
                                   frame.shape[1], frame.shape[0], now)
                elif (th_stable == "OPEN"
                      and stabs[point_tid].held(now) >= args.resume_hold):
                    mouse.resume()
                    two.reset()
                    mouse_state = "RUNNING"
            elif mouse is not None:
                if pfeat is None:
                    mouse.on_hand_lost()
                if mouse_state == "RUNNING":
                    if geom == "FIST" and stabs[primary.track_id].held(now) >= args.pause_hold:
                        mouse.pause()
                        mouse_state = "PAUSED"
                    else:
                        mouse.update(geom, pfeat, mapper,
                                     frame.shape[1], frame.shape[0], now)
                elif geom == "OPEN" and stabs[primary.track_id].held(now) >= args.resume_hold:
                    mouse.resume()
                    mouse_state = "RUNNING"

            # clean stale per-track states
            for tid in list(states):
                if tid not in sides and now - states[tid].last_t > 2.0:
                    states.pop(tid, None)
                    last_label.pop(tid, None)
                    rules.pop(tid, None)
                    stabs.pop(tid, None)

            if t_first is None:
                t_first = now
            t_last = now
            times.append(now)
            infer_all.append(infer_ms)
            proc_all.append((time.perf_counter() - t_proc) * 1000.0)
            fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.0
            n += 1

            if args.headless:
                if n % 30 == 0:
                    lab = ", ".join(last_label.get(t.track_id, f"#{t.track_id}") for t in tracks)
                    act = (two.status()
                           if (two is not None and mode == "MOUSE")
                           else mouse.current_action(now, geom)
                           if mouse is not None and mode == "MOUSE" else "-")
                    gs = (f" {args.demo} {demo.status()}"
                          if demo is not None and mode == "DEMO" else "")
                    if mode == "DEMO" and not demo_active:
                        gs += " HANDS-LOST"
                    print(f"frame {n:4d} | fps {fps:5.1f} | infer {infer_ms:4.1f} ms | "
                          f"gru {gru_ms:4.2f} ms | tracks {len(tracks)} | {lab} | "
                          f"{mode}{gs} | {mouse_state} {act}")
                if args.snapshot is not None and n % 30 == 0 or args.record is not None:
                    shot = frame.copy()
                    if mode == "DEMO" and demo is not None:
                        demo.draw_world(shot)
                        demo.draw_hud(shot, now)
                    else:
                        draw(shot, tracks, last_label)
                    if args.snapshot is not None and n % 30 == 0:
                        args.snapshot.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(args.snapshot / f"f{n:05d}.jpg"), shot)
                    if args.record is not None:
                        write_record(shot)
            else:
                if mode == "DEMO":
                    demo.draw_world(frame)
                    demo.draw_hud(frame, now)
                    if not demo_active:
                        msg = ("SHOW BOTH HANDS" if need_hands == 2
                               else "SHOW HAND")
                        size = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX,
                                               0.8, 2)[0]
                        cv2.putText(frame, msg,
                                    ((frame.shape[1] - size[0]) // 2,
                                     frame.shape[0] // 2 - 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                    (0, 0, 0), 5)
                        cv2.putText(frame, msg,
                                    ((frame.shape[1] - size[0]) // 2,
                                     frame.shape[0] // 2 - 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                    (0, 180, 255), 2)
                    cv2.putText(frame, f"FPS {fps:5.1f}  infer {infer_ms:4.1f} ms",
                                (frame.shape[1] - 250, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
                    hint = demo.hint
                else:
                    draw(frame, tracks, last_label)
                    cv2.putText(frame,
                                f"FPS {fps:5.1f}  infer {infer_ms:4.1f} ms  "
                                f"gru {gru_ms:4.2f} ms  tracks {len(tracks)}",
                                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
                    extra = f"geom {geom}"
                    if two is not None:
                        extra = (f"2H P:{th_point_side} C:{th_click_side} "
                                 f"{th_stable} | {two.status()}")
                        if th_point is None:
                            extra += " | SHOW POINT HAND"
                        elif th_stable != "POINT":
                            extra += " | extend index"
                        if th_click is None:
                            extra += " | SHOW CLICK HAND"
                        if mouse.cursor is not None:
                            extra += (f" | {int(mouse.cursor[0])},"
                                      f"{int(mouse.cursor[1])}")
                    elif mouse is not None:
                        extra += f" | {mouse_state} {mouse.current_action(now, geom)}"
                        if mouse.cursor is not None:
                            extra += f" | {int(mouse.cursor[0])},{int(mouse.cursor[1])}"
                    cv2.putText(frame, extra, (10, 58),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2)
                    if two is not None and th_click is not None:
                        cv2.putText(frame,
                                    f"click pinch {th_click.pinch:.2f} "
                                    f"mid {th_click.pinch_mid:.2f}",
                                    (10, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                    (220, 220, 220), 1)
                    elif pfeat is not None:
                        bits = "".join("1" if f else "0" for f in pfeat.fingers)
                        cv2.putText(frame,
                                    f"pinch {pfeat.pinch:.2f} dKn {pfeat.d_knuckle:.2f} "
                                    f"aIdx {pfeat.angles[1]:3.0f} {bits}",
                                    (10, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                    (220, 220, 220), 1)
                    if two is not None:
                        hint = ("two-hand: index pinch left | middle pinch right | "
                                "hold + move = drag | q quit")
                    else:
                        hint = "Esc/q quit | p pause | r resume"
                        if args.game:
                            hint += f" | both hands open = {args.demo}"
                    if args.game and enter_since is not None:
                        remain = max(0.0, args.enter_hold - (now - enter_since))
                        cv2.putText(frame, f"{args.demo.upper()} in {remain:.1f}s",
                                    (10, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                                    (0, 200, 255), 2)
                hint_y = frame.shape[0] - 34 if mode == "DEMO" else frame.shape[0] - 12
                cv2.putText(frame, hint, (10, hint_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                if args.record is not None:
                    write_record(frame)
                disp = frame
                if args.preview_scale and abs(args.preview_scale - 1.0) > 1e-6:
                    disp = cv2.resize(
                        frame, None, fx=args.preview_scale, fy=args.preview_scale,
                        interpolation=cv2.INTER_AREA)
                cv2.imshow("V1+V2 live", disp)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if args.game and key == ord("g"):
                    mode = "MOUSE" if mode == "DEMO" else "DEMO"
                    need_reset = True
                    enter_since = None
                    demo_lost_since = None
                    tracker.alpha_kpt = 0.90 if mode == "DEMO" else args.kpt_alpha
                    tracker.iou_thr = 0.12 if mode == "DEMO" else 0.2
                    if mouse is not None:
                        mouse.on_hand_lost()
                        mouse_state = "RUNNING"
                    if two is not None:
                        two.reset()
                if mouse is not None and key == ord("p"):
                    mouse.pause()
                    mouse_state = "PAUSED"
                    if two is not None:
                        two.reset()
                if args.game and mode == "DEMO" and key == ord("r"):
                    demo.reset(now)
                    demo_lost_since = None
                elif mouse is not None and key == ord("r"):
                    mouse.resume()
                    mouse_state = "RUNNING"
                    if two is not None:
                        two.reset()

            if args.frames and n >= args.frames:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if writer is not None:
            writer.release()

    if n and t_first is not None and t_last is not None and t_last > t_first:
        print(f"frames {n} | avg fps {(n - 1) / (t_last - t_first):5.1f}")
    if infer_all:
        vals = infer_all[5:] or infer_all
        print(f"infer  p50 {np.percentile(vals, 50):5.2f} ms | "
              f"p95 {np.percentile(vals, 95):5.2f} ms")
    if proc_all:
        vals = proc_all[5:] or proc_all
        print(f"process p50 {np.percentile(vals, 50):5.2f} ms | "
              f"p95 {np.percentile(vals, 95):5.2f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
