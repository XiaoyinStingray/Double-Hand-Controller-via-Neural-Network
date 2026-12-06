"""Build a ~110 s final demo from the edited clips and two title cards."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FFMPEG = next((ROOT / "tools" / "ffmpeg").rglob("ffmpeg.exe"))
FIG = ROOT / "docs" / "report" / "figures"


def main():
    clips = [
        ("title", FIG / "demo_title.png", 4, 0, None),
        ("single", ROOT / "demo_edit_single.mp4", 35, 15, None),
        ("twohand", ROOT / "demo_edit_twohand_v2.mp4", 25, 15, None),
        ("hockey", ROOT / "demo_edit_hockey.mp4", 15, 15, None),
        ("3d", ROOT / "demo_edit_3d.mp4", 15, 15, None),
        ("fruit", ROOT / "demo_edit_fruit.mp4", 15, 10, None),
        ("metrics", FIG / "demo_metrics.png", 5, 0, None),
    ]
    for name, path, _, _, _ in clips:
        if not path.exists():
            raise SystemExit(f"missing {name}: {path}")

    cmd = [str(FFMPEG), "-y", "-v", "warning"]
    for name, path, dur, _, _ in clips:
        if path.suffix.lower() == ".png":
            cmd += ["-loop", "1", "-t", str(dur), "-i", str(path)]
        else:
            cmd += ["-i", str(path)]

    filters = []
    for i, (name, path, dur, start, _) in enumerate(clips):
        if path.suffix.lower() == ".png":
            filters.append(
                f"[{i}:v]scale=1920:1080,fps=30,trim=duration={dur},"
                f"setpts=PTS-STARTPTS[v{i}]")
        else:
            filters.append(
                f"[{i}:v]trim=start={start}:duration={dur},setpts=PTS-STARTPTS,"
                f"scale=1920:1080:force_original_aspect_ratio=decrease,"
                f"pad=1920:1080:(ow-iw)/2:(oh-ih)/2,fps=30[v{i}]")
    filters.append("".join(f"[v{i}]" for i in range(len(clips))) +
                   f"concat=n={len(clips)}:v=1:a=0,format=yuv420p[v]")
    filter_complex = ";".join(filters)

    out = ROOT / "demo_final_draft.mp4"
    cmd += ["-filter_complex", filter_complex, "-map", "[v]",
            "-c:v", "libx264", "-crf", "20", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(out)]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
