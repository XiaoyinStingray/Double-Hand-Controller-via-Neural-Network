"""Generate editorial-style title, part-intro and metrics cards for the demo.

Uses HTML/CSS rendered by headless Chrome so the typography and spacing are
easy to tune.  No gradients / glow / generic AI visuals: paper, ink and one
deep-teal accent.
"""

from __future__ import annotations

import base64
import subprocess
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "report" / "figures"
CARDS = ROOT / "docs" / "demo_cards"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

PAPER = "#f4efe5"
INK = "#1d1c1a"
MUTED = "#6b6458"
ACCENT = "#0d5c56"
LINE = "#d6cdbd"


def grab(video: Path, sec: float) -> "cv2.Mat":
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000.0)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read {video} at {sec}s")
    return frame


def data_uri(path: Path) -> str:
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def base_css() -> str:
    return f"""
    * {{ box-sizing: border-box; }}
    html, body {{ margin:0; width:1920px; height:1080px; overflow:hidden; }}
    body {{ background:{PAPER}; color:{INK};
            font-family:"Microsoft YaHei","PingFang SC",sans-serif; }}
    .card {{ width:1920px; height:1080px; padding:104px 132px; position:relative; }}
    .kicker {{ font-size:21px; letter-spacing:5px; color:{MUTED}; }}
    .serif {{ font-family:"STZhongsong","Noto Serif SC","SimSun",serif; }}
    .rule {{ width:112px; height:4px; background:{ACCENT}; margin:34px 0; }}
    .footer {{ position:absolute; left:132px; bottom:78px; font-size:24px;
               color:{MUTED}; letter-spacing:1px; }}
    .panel {{ position:absolute; right:132px; top:120px; width:600px;
              border:1px solid {LINE}; padding:14px; background:#fffdf8; }}
    .panel img {{ width:100%; height:720px; object-fit:cover; display:block;
                  filter:grayscale(1) contrast(1.04); }}
    .panel .cap {{ font-size:20px; color:{MUTED}; padding:10px 2px 2px; }}
    .thin {{ position:absolute; left:0; top:0; width:14px; height:1080px;
             background:{ACCENT}; }}
    """


def write_card(name: str, body: str):
    CARDS.mkdir(parents=True, exist_ok=True)
    html = f"<!doctype html><meta charset='utf-8'><style>{base_css()}</style>{body}"
    path = CARDS / f"{name}.html"
    path.write_text(html, encoding="utf-8")
    out = FIG / f"{name}.png"
    subprocess.run([
        str(CHROME), "--headless=new", "--disable-gpu", "--hide-scrollbars",
        "--no-first-run", "--user-data-dir="
        + str(Path.home() / "AppData" / "Local" / "Temp" / "opencode" / "chrome-cards"),
        "--force-device-scale-factor=1", "--window-size=1920,1080",
        "--virtual-time-budget=1500", f"--screenshot={out}", path.as_uri(),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"saved {out}")


def hand_svg() -> str:
    """A restrained 21-keypoint hand diagram in the accent colour."""
    pts = [
        (0.00, 0.00),
        (-0.28, 0.12), (-0.46, 0.32), (-0.58, 0.52), (-0.66, 0.70),
        (-0.26, 0.58), (-0.28, 0.93), (-0.29, 1.16), (-0.30, 1.36),
        (0.00, 0.64), (0.00, 1.05), (0.00, 1.31), (0.00, 1.54),
        (0.24, 0.60), (0.27, 0.97), (0.29, 1.20), (0.30, 1.38),
        (0.45, 0.50), (0.50, 0.80), (0.53, 0.98), (0.55, 1.14),
    ]
    links = [(0, 1), (1, 2), (2, 3), (3, 4),
             (0, 5), (5, 6), (6, 7), (7, 8),
             (5, 9), (9, 10), (10, 11), (11, 12),
             (9, 13), (13, 14), (14, 15), (15, 16),
             (13, 17), (17, 18), (18, 19), (19, 20),
             (0, 17)]
    w, h = 520, 700
    xmin, xmax = -0.78, 0.68
    ymin, ymax = -0.10, 1.64

    def xy(p):
        x = (p[0] - xmin) / (xmax - xmin) * w
        # flip vertically: wrist at the bottom, fingertips up
        y = h - (p[1] - ymin) / (ymax - ymin) * h
        return x, y

    lines = "".join(
        f'<line x1="{xy(pts[a])[0]:.1f}" y1="{xy(pts[a])[1]:.1f}" '
        f'x2="{xy(pts[b])[0]:.1f}" y2="{xy(pts[b])[1]:.1f}"/>'
        for a, b in links)
    dots = "".join(
        f'<circle cx="{xy(p)[0]:.1f}" cy="{xy(p)[1]:.1f}" r="{5 if i == 0 else 3.2}"/>'
        for i, p in enumerate(pts))
    tips = {4: "T", 8: "I", 12: "M", 16: "R", 20: "P"}
    labels = "".join(
        f'<text x="{xy(pts[i])[0] + 13:.1f}" y="{xy(pts[i])[1] + 5:.1f}">{t}</text>'
        for i, t in tips.items())
    return f"""
    <svg width="{w}" height="{h}" viewBox="0 0 {w} {h}"
         xmlns="http://www.w3.org/2000/svg">
      <g stroke="{ACCENT}" stroke-width="2.0" stroke-linecap="round"
         stroke-linejoin="round" opacity="0.92">{lines}</g>
      <g fill="{PAPER}" stroke="{ACCENT}" stroke-width="2.0">{dots}</g>
      <g fill="{MUTED}" font-family="Consolas, monospace" font-size="15">{labels}</g>
    </svg>"""


def title_card():
    body = f"""
    <div class="card">
      <div class="thin"></div>
      <div class="kicker">深度学习实践 · 大作业</div>
      <div class="serif" style="font-size:88px; line-height:1.22; margin-top:46px;
           width:1050px;">手势控制的鼠标<br>与双手小游戏</div>
      <div class="rule"></div>
      <div style="font-size:38px; color:{MUTED}; line-height:1.55; width:980px;">
        一台摄像头，一只或两只手。
      </div>
      <div style="margin-top:26px; font-size:30px; color:{MUTED}; width:980px;
           line-height:1.6;">
        YOLO11n-pose 负责找手，BiGRU 负责认手势，几何规则负责点击和滚动。
      </div>
      <div style="margin-top:58px; font-size:25px; color:{MUTED};">
        单手鼠标、双手鼠标，以及三个小游戏。
      </div>
      <div style="position:absolute; right:150px; top:220px; width:540px;">
        {hand_svg()}
        <div style="text-align:center; font-size:21px; color:{MUTED};
             letter-spacing:1px;">21 个关键点</div>
      </div>
      <div class="footer">赵俊宇 · PB24061271 · 中国科学技术大学信息科学技术学院</div>
    </div>"""
    write_card("demo_title", body)


def intro_card(num: str, title: str, sub: str, image: Path, note: str):
    img = data_uri(image)
    body = f"""
    <div class="card">
      <div class="thin"></div>
      <div class="kicker">{num} / 05</div>
      <div class="serif" style="font-size:178px; line-height:1; color:{ACCENT};
           margin-top:38px;">{num}</div>
      <div class="serif" style="font-size:82px; line-height:1.2; margin-top:8px;
           width:980px;">{title}</div>
      <div class="rule"></div>
      <div style="font-size:36px; color:{MUTED}; line-height:1.65; width:960px;">
        {sub}
      </div>
      <div style="position:absolute; left:132px; bottom:150px; font-size:22px;
           color:{MUTED};">{note}</div>
      <div class="panel" style="top:220px;">
        <img src="{img}" style="height:520px;">
        <div class="cap">{title}</div>
      </div>
    </div>"""
    write_card(f"demo_intro_{num}", body)


def metrics_card():
    rows = [
        ("V1 检测 / 姿态", "test bbox mAP50", "0.992", "pose mAP50", "0.877"),
        ("V2 手势分类", "GRU macro-F1 (val)", "0.642", "(test)", "0.601"),
        ("连续评估", "micro-F1 (val)", "0.726", "(test)", "0.656"),
        ("自采 S1", "5 折 macro-F1", "0.443", "IPN-only", "0.086"),
        ("实时系统", "FPS", "24–30", "ONNX CPU", "21 ms"),
    ]
    html_rows = []
    for name, k1, v1, k2, v2 in rows:
        html_rows.append(f"""
        <div style="display:flex; align-items:baseline; padding:22px 0;
             border-bottom:1px solid {LINE};">
          <div style="width:330px; font-size:29px; color:{ACCENT};">{name}</div>
          <div style="width:360px; font-size:24px; color:{MUTED};">{k1}</div>
          <div class="serif" style="width:300px; font-size:50px;">{v1}</div>
          <div style="width:250px; font-size:23px; color:{MUTED};">{k2}</div>
          <div class="serif" style="font-size:40px; color:{MUTED};">{v2}</div>
        </div>""")
    body = f"""
    <div class="card">
      <div class="thin"></div>
      <div class="kicker">结果</div>
      <div class="serif" style="font-size:76px; margin-top:28px;">几组数字</div>
      <div class="rule"></div>
      <div style="width:1650px;">{''.join(html_rows)}</div>
      <div class="footer">IPN HandS · RTX 4060 Laptop<br>
        val 用于调参，test 只跑一次；自采 S1 为同一会话 held-out。</div>
    </div>"""
    write_card("demo_metrics", body)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    CARDS.mkdir(parents=True, exist_ok=True)

    clips = {
        "01": ("demo_edit_single.mp4", 30.0, "单手鼠标",
               "食指指向哪里，光标就到哪里。捏一下是点击，按住再移动就是拖拽。",
               "单手 · 640×480 · 约 30 FPS"),
        "02": ("demo_edit_twohand_full.mp4", 30.0, "双手鼠标",
               "一只手负责移动，另一只手负责点按。拇指和食指捏是左键，拇指和中指捏是右键。",
               "双手分工，互不抢光标"),
        "03": ("demo_edit_hockey.mp4", 20.0, "空气曲棍球",
               "手掌就是挡板。手往哪边移，挡板就往哪边走，球撞上来会被弹回去。",
               "先到 3 分"),
        "04": ("demo_edit_3d.mp4", 25.0, "3D 操控",
               "捏住转一转，球就跟着转；两只手一起捏，可以缩放和移动。",
               "松手后还有一点惯性"),
        "05": ("demo_edit_fruit.mp4", 15.0, "切水果",
               "食指划过水果就算切中，连续切有连击；碰到炸弹会扣命。",
               "60 秒一轮 · 5 条命"),
    }
    for num, (file, sec, title, sub, note) in clips.items():
        frame = grab(ROOT / file, sec)
        path = CARDS / f"intro_{num}.png"
        cv2.imwrite(str(path), frame)
        intro_card(num, title, sub, path, note)

    title_card()
    metrics_card()
    print("done")


if __name__ == "__main__":
    main()
