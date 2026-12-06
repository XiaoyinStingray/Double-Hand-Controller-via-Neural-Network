"""Build the ~4:45 final demo with title, five 4 s intro cards and metrics."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FFMPEG = next((ROOT / "tools" / "ffmpeg").rglob("ffmpeg.exe"))
FIG = ROOT / "docs" / "report" / "figures"


def main():
    # (label, file, duration, start, is_card)
    clips = [
        ("title", FIG / "demo_title.png", 6, 0, True),
        ("intro01", FIG / "demo_intro_01.png", 4, 0, True),
        ("single", ROOT / "demo_edit_single.mp4", 55, 20, False),
        ("intro02", FIG / "demo_intro_02.png", 4, 0, True),
        ("twohand", ROOT / "demo_edit_twohand_v2.mp4", 60, 15, False),
        ("intro03", FIG / "demo_intro_03.png", 4, 0, True),
        ("hockey", ROOT / "demo_edit_hockey.mp4", 33, 8, False),
        ("intro04", FIG / "demo_intro_04.png", 4, 0, True),
        ("3d", ROOT / "demo_edit_3d.mp4", 48, 8, False),
        ("intro05", FIG / "demo_intro_05.png", 4, 0, True),
        ("fruit", ROOT / "demo_edit_fruit.mp4", 28, 8, False),
        ("metrics", FIG / "demo_metrics.png", 8, 0, True),
    ]
    for name, path, _, _, _ in clips:
        if not path.exists():
            raise SystemExit(f"missing {name}: {path}")

    cmd = [str(FFMPEG), "-y", "-v", "warning"]
    for name, path, dur, _, is_card in clips:
        if is_card:
            cmd += ["-loop", "1", "-t", str(dur), "-i", str(path)]
        else:
            cmd += ["-i", str(path)]

    filters = []
    for i, (name, path, dur, start, is_card) in enumerate(clips):
        if is_card:
            fade = ""
            if name.startswith("intro"):
                fade = (f",fade=t=in:st=0:d=0.4,"
                        f"fade=t=out:st={dur - 0.4}:d=0.4")
            filters.append(
                f"[{i}:v]scale=1920:1080,fps=30,trim=duration={dur},"
                f"setpts=PTS-STARTPTS{fade}[v{i}]")
        else:
            filters.append(
                f"[{i}:v]trim=start={start}:duration={dur},setpts=PTS-STARTPTS,"
                f"scale=1920:1080:force_original_aspect_ratio=decrease,"
                f"pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=0xf4efe5,fps=30[v{i}]")
    filters.append("".join(f"[v{i}]" for i in range(len(clips))) +
                   f"concat=n={len(clips)}:v=1:a=0,format=yuv420p[v]")
    filter_complex = ";".join(filters)

    out = ROOT / "demo_final_4min.mp4"
    cmd += ["-filter_complex", filter_complex, "-map", "[v]",
            "-c:v", "libx264", "-crf", "20", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(out)]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
