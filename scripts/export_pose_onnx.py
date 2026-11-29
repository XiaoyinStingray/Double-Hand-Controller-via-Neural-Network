"""Export the YOLO11n-pose detector to ONNX and benchmark CPU inference.

The live demo uses PyTorch on the GPU; this ONNX file is the deployment
fallback and the latency reference for the report.

Usage:
    python scripts/export_pose_onnx.py
    python scripts/export_pose_onnx.py --out runs/export/hand_pose.onnx
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path,
                   default=ROOT / "runs" / "pose" / "full" / "best.pt")
    p.add_argument("--out", type=Path,
                   default=ROOT / "runs" / "export" / "hand_pose.onnx")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--runs", type=int, default=50)
    p.add_argument("--provider", default="CPUExecutionProvider")
    args = p.parse_args()

    if not args.model.exists():
        raise SystemExit(f"model not found: {args.model}")

    print(f"exporting {args.model} at {args.imgsz} ...")
    t0 = time.perf_counter()
    exported = Path(YOLO(str(args.model)).export(
        format="onnx", imgsz=args.imgsz, opset=args.opset,
        simplify=False, dynamic=False))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if exported.resolve() != args.out.resolve():
        shutil.copy2(exported, args.out)
    print(f"onnx {args.out} | {args.out.stat().st_size / 1e6:.1f} MB | "
          f"export {time.perf_counter() - t0:.1f}s")

    sess = ort.InferenceSession(str(args.out), providers=[args.provider])
    inp = sess.get_inputs()[0]
    shape = [int(v) if isinstance(v, int) else 1 for v in inp.shape]
    print(f"input {inp.name} {shape} | outputs {len(sess.get_outputs())}")
    dummy = np.random.randn(*shape).astype(np.float32)
    for _ in range(5):
        sess.run(None, {inp.name: dummy})
    ts = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        sess.run(None, {inp.name: dummy})
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts = np.asarray(ts)
    stats = {
        "model": str(args.out),
        "imgsz": args.imgsz,
        "provider": args.provider,
        "runs": args.runs,
        "p50_ms": float(np.percentile(ts, 50)),
        "p95_ms": float(np.percentile(ts, 95)),
        "mean_ms": float(ts.mean()),
    }
    print(f"onnx cpu p50 {stats['p50_ms']:.2f} ms | "
          f"p95 {stats['p95_ms']:.2f} ms")
    meta = args.out.with_suffix(".json")
    meta.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"saved {meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
