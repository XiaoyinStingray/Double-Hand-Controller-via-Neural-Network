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


def title_card(hand_img: Path):
    img = data_uri(hand_img)
    body = f"""
    <div class="card">
      <div class="thin"></div>
      <div class="kicker">深度学习实践 · 大作业</div>
      <div class="serif" style="font-size:88px; line-height:1.22; margin-top:46px;
           width:1050px;">手势控制的鼠标<br>与双手小游戏</div>
      <div class="rule"></div>
      <div style="font-size:36px; color:{MUTED}; line-height:1.5; width:980px;">
        YOLO11n-pose 关键点检测 · BiGRU 时序手势分类 · 几何与语义混合交互
      </div>
      <div style="margin-top:44px; font-size:27px; color:{MUTED};">
        单手鼠标 · 双手鼠标 · 空气曲棍球 · 3D 操控 · 切水果
      </div>
      <div class="panel">
        <img src="{img}">
        <div class="cap">S1 自采 · 单手 P1F · 640×480 / 30 fps</div>
      </div>
      <div class="footer">赵俊宇 · PB24061271 · 中国科学技术大学信息科学技术学院</div>
    </div>"""
    write_card("demo_title", body)


def intro_card(num: str, title: str, sub: str, image: Path, note: str):
    img = data_uri(image)
    body = f"""
    <div class="card">
      <div class="thin"></div>
      <div class="kicker">PART {num} / 05</div>
      <div class="serif" style="font-size:208px; line-height:1; color:{ACCENT};
           margin-top:32px;">{num}</div>
      <div class="serif" style="font-size:84px; line-height:1.2; margin-top:6px;
           width:980px;">{title}</div>
      <div class="rule"></div>
      <div style="font-size:31px; color:{MUTED}; line-height:1.65; width:960px;">
        {sub}
      </div>
      <div style="position:absolute; left:132px; bottom:160px; font-size:23px;
           color:{MUTED};">{note}</div>
      <div class="panel" style="top:220px;">
        <img src="{img}" style="height:520px;">
        <div class="cap">{title} · 真实运行画面</div>
      </div>
      <div class="footer">基于目标检测与关键点序列的手势操控系统</div>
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
      <div class="kicker">SUMMARY</div>
      <div class="serif" style="font-size:76px; margin-top:28px;">主要结果</div>
      <div class="rule"></div>
      <div style="width:1650px;">{''.join(html_rows)}</div>
      <div class="footer">IPN HandS val / test · RTX 4060 Laptop · 自采 S1 同一会话</div>
    </div>"""
    write_card("demo_metrics", body)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    CARDS.mkdir(parents=True, exist_ok=True)

    hand = grab(ROOT / "data" / "self" / "S1" / "P1F" / "S1_P1F_001.mp4", 1.2)
    hand = hand[0:480, 140:520]
    hand_path = CARDS / "hand.png"
    cv2.imwrite(str(hand_path), hand)

    clips = {
        "01": ("demo_edit_single.mp4", 30.0, "单手鼠标",
               "食指指向移动光标；拇指-食指捏合点击，按住并移动进入拖拽；张开手掌滚动，握拳暂停。",
               "实时手势鼠标 · 640×480 · 约 30 FPS"),
        "02": ("demo_edit_twohand_v2.mp4", 30.0, "双手鼠标",
               "一只手负责定位，另一只手拇指-食指捏合为左键、拇指-中指捏合为右键；按住左键移动定位手完成拖拽。",
               "双手协同 · 固定定位手/点击手 · 安全释放"),
        "03": ("demo_edit_hockey.mp4", 20.0, "空气曲棍球",
               "左右手掌心分别控制两个挡板，挡板速度会给冰球加力；先到 3 分，展示双手 2D 连续控制。",
               "双挡板 · 碰撞与比分 · 双手连续控制"),
        "04": ("demo_edit_3d.mp4", 25.0, "3D 操控",
               "单手捏合旋转低多边形球体，双手捏合平移/缩放，松手保留惯性；展示捏合手势与双手协同。",
               "旋转 / 平移 / 缩放 · 松手惯性"),
        "05": ("demo_edit_fruit.mp4", 15.0, "切水果",
               "食指指尖轨迹作为刀锋，快速划过水果得分；短时前瞻补偿 27 FPS 的显示延迟，炸弹扣命。",
               "指尖轨迹 · 连击计分 · 短时前瞻"),
    }
    for num, (file, sec, title, sub, note) in clips.items():
        frame = grab(ROOT / file, sec)
        path = CARDS / f"intro_{num}.png"
        cv2.imwrite(str(path), frame)
        intro_card(num, title, sub, path, note)

    title_card(hand_path)
    metrics_card()
    print("done")


if __name__ == "__main__":
    main()
