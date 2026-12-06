# 手势控制的鼠标与双手小游戏

《深度学习实践》大作业，进阶题 1：基于目标检测的手势操控。

用摄像头实时检测手部、识别手势，单手控制鼠标，双手控制小游戏：
空气曲棍球、3D 操控台和切水果。已完成 V0 规则鼠标、V1 手部检测/关键点、
V2 手势分类、V1+V2 实时管线、S1 自采域适应、ONNX 导出、5 点校准和双手鼠标；
IPN 官方 test 已在模型冻结后评估一次。

## 目标管线

```
摄像头 → YOLO11n-pose（手框 + 21 关键点）→ IoU 跟踪
       → 关键点特征 / 滑窗 → GRU 手势分类
       → 几何规则（指向/捏合/滚轮/握拳）
       → 鼠标控制 / 双手游戏
```

## 目前结果

| 模块 | 数据 | 指标 |
| --- | --- | --- |
| V1 手部检测 | IPN HandS val，1500 图 / 1318 只手 | bbox mAP50 0.979，mAP50-95 0.822 |
| V1 关键点 | 同上 | pose mAP50 0.824，mAP50-95 0.578；PCK@0.2 0.979 |
| V1 手部检测/关键点 | IPN HandS test，5200 图 / 4719 只手 | bbox mAP50 0.992；pose mAP50 0.877；PCK@0.2 0.984 |
| V1 检测延迟 | 640，4060 | PyTorch p50 11.8 / p95 19.7 ms；ONNX CPU 21.0 / 22.2 ms |
| V2 手势分类（GRU） | IPN HandS val，30 fps 关键点 | GT macro-F1 0.642，MediaPipe 0.591 |
| V2 手势分类（GRU） | IPN HandS test，105,962 窗 | GT macro-F1 0.601，MediaPipe 0.579 |
| V2 连续评估（GRU） | val，smooth 9 / min_len 20 | micro-F1 0.726，误触发 2.46 次/分钟 |
| V2 连续评估（GRU） | test，smooth 9 / min_len 20 | micro-F1 0.656（conf 0.3）/ 0.663（conf 0.4） |
| S1 域适应（5 折） | 本人摄像头 225 段 | S1 macro-F1 0.086→0.443；IPN val 0.642→0.619 |
| V0 规则鼠标 | 本机摄像头 640×480 | 约 30 FPS（单独运行） |
| GRU ONNX | batch=1，CPU | 0.38 ms |

更完整的模型对比、GT→MediaPipe 掉点、连续指标和复现命令见 [`RESULTS.md`](RESULTS.md)。

## 验收对照

| 验收要求 | 本项目实现 | 证据 |
| --- | --- | --- |
| 摄像头实时采集 | 30 FPS 采集 + V1+V2 实时管线 | `scripts/v1v2_live.py`，演示视频 |
| 目标检测识别手势 | YOLO11n-pose 手框/21 点 + GRU 时序分类 | `RESULTS.md` 的 V1/V2 val/test 表 |
| 手势指令操控 | 单手鼠标、双手鼠标、三个双手游戏 | `README` 运行说明，演示视频 |
| 部署推理 | 检测器/GRU ONNX 导出与 CPU 延迟 | `scripts/export_*_onnx.py`，`RESULTS.md` 延迟表 |
| 本人演示 Demo | 90--120 s 演示视频 | 随课程报告附件提交 |
| 文档 | LaTeX 实验报告 | 随课程报告附件提交 |

代码和可复现结果在仓库；报告 PDF 与演示视频作为课程附件提交，避免把大文件放进 git。

## 目录

```
src/
  datasets/   IPN HandS 关键点、滑窗数据集
  models/     GRU / Transformer / TCN / MLP
  tracking/   IoU 跟踪 + EMA
  control/    光标映射、One-Euro、鼠标动作
  app/        双手演示：空气曲棍球、3D 操控、切水果
scripts/      数据下载、抽帧、标签转换、训练、评估、预览、集群
```

数据和模型权重不进仓库。

## 环境

Python 3.9 + torch 2.3.0 (cu121)。Windows 本地：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1
conda activate hand
python scripts/check_env.py --require-app
```

Linux 训练：

```bash
bash scripts/setup_env.sh hand
```

## 数据

- [IPN Hand](https://gibranbenitez.github.io/IPN_Hand/)：200 段视频、50 人、13 类手势，CC BY 4.0
- [IPN HandS](https://github.com/GibranBenitez/IPN-hand/blob/master/README_HandS.md)：逐帧人工校正 21 点关键点 + 时序标注

```bash
python scripts/download_data.py
python scripts/audit_ipn.py --landmarks data/raw/IPN_HandS_landmarks_GT
python scripts/extract_frames.py --split train --stride 3
python scripts/build_gesture_dataset.py
python scripts/build_pose_dataset.py
```

`ffmpeg` 建议放在 `tools/ffmpeg/`（已忽略），或在 `PATH` 中。

自采（本机摄像头，写入 `data/self/`，不入库；S1 已完成，S2 本次采集，S3 视时间）：

```bash
python scripts/record_self.py --session S1
```

多显示器用 `--list-monitors` 选屏，再加 `--monitor N`。

录完后的提取与微调：

```bash
python scripts/build_self_dataset.py --session S1 --out data/self/gesture_s1
python scripts/train_gesture.py --data data/gesture \
    --extra-data data/self/gesture_s1 --init runs/gesture_gru/best.pt \
    --model gru --epochs 15 --lr 3e-4 --extra-repeat 10 --out runs/gesture_gru_s1
```

5 折按重复次数交叉验证（报告主表）：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\train_s1_folds.ps1
```

S2 用于跨会话验证（本次采集）；S3 视时间决定是否封存。S1 的 held-out 只代表同一会话内的域适应。

S2 录完后的跨会话评估：

```bash
python scripts/build_self_dataset.py --session S2 --split-name val \
    --out data/self/gesture_s2
python scripts/eval_cross_session.py --data data/self/gesture_s2 --tag s2
```

会同时评估 IPN-only、S1 full 和 5 折 S1 模型，输出
`runs/eval/cross_s2/summary.md`、`summary.tex` 和 `docs/report/figures/s2_domain.pdf`。

## 运行

规则鼠标（先 dry-run，确认手势后再实际控制）：

```bash
python scripts/v0_handmouse.py --dry-run
python scripts/v0_handmouse.py
```

V1 手部检测/关键点预览：

```bash
python scripts/preview_pose.py
```

V1+V2 实时管线（YOLO-pose → 跟踪 → GRU，再接几何鼠标）：

```bash
python scripts/v1v2_live.py --mouse --dry-run   # 先 dry-run
python scripts/v1v2_live.py --mouse             # 实际控制鼠标
python scripts/v1v2_live.py --demo hockey --mouse   # 双手空气曲棍球
python scripts/v1v2_live.py --demo 3d --mouse       # 双手 3D 操控
python scripts/v1v2_live.py --demo fruit --mouse    # 双手切水果
```

双手鼠标（一只手定位、一只手点按）：

```bash
python scripts/v1v2_live.py --mouse --two-hand-mouse --dry-run
python scripts/v1v2_live.py --mouse --two-hand-mouse --calibration configs\calibration.json
```

默认**右手定位、左手点击**：定位手食指指向前方移动光标；点击手拇指-食指捏合 =
左键，拇指-中指捏合 = 右键，按住左键捏合并移动定位手 = 拖拽。定位手张开 = 滚轮，
握拳 = 暂停。`--point-side left` 可交换。双手鼠标模式下自动进 demo 关闭，用 `g` 进。
点击阈值：`--click-sensitivity easy`（更松）/ `strict`（更紧）；单手也可手动调
`--raw-pinch-enter 0.48 --raw-pinch-exit 0.58`。摄像头窗口太大用
`--preview-scale 0.6`。E2E 页面只是统计工具；演示视频用真实浏览器，不需要录它。

5 点校准（推荐先做）：

```bash
python scripts/calibrate.py
python scripts/v1v2_live.py --mouse --dry-run --calibration configs/calibration.json
```

全屏显示**镜像相机预览 + 5 个目标点**。用食指指向绿色点，确认画面里的
`FINGERTIP` 标记跟随你的手指，按 **空格** 采集（保持约 0.8 s，进度条走完）。
节奏完全由你控制；`r` 重做当前点，`Esc/q` 取消。

多显示器：

```bash
python scripts/calibrate.py --list-monitors
python scripts/calibrate.py --monitor 1   # 按上面列表的编号
```

默认 `--monitor auto` 选**当前鼠标所在的显示器**；窗口会无边框地放到该屏。
校准文件会记录显示器位置和尺寸，之后 `--calibration` 的鼠标会直接控制这块屏，
不需要再传显示器参数。重投影误差建议 < 80 px，否则重标。换摄像头、分辨率或显示缩放后需要重新校准。

离线跑视频（不接摄像头）：

```bash
python scripts/v1v2_live.py --source path/to/video.avi --demo 3d --headless
```

一键录“屏幕 + 摄像头预览”（推荐，不需要 OBS）：

```powershell
# 单手鼠标 + 真实浏览器，录 120 s
powershell -ExecutionPolicy Bypass -File scripts\record_demo_full.ps1 -Mode single -Seconds 120

# 双手鼠标
powershell -ExecutionPolicy Bypass -File scripts\record_demo_full.ps1 -Mode twohand -Seconds 120

# 游戏：hockey / 3d / fruit
powershell -ExecutionPolicy Bypass -File scripts\record_demo_full.ps1 -Mode hockey -Seconds 90
```

脚本会启动手势程序、打开真实浏览器、倒数 5 秒后录整个桌面；摄像头预览窗口
必须留在角落，这样画面和手会一起录进去。录制期间最小化终端，结束后自动停止。

只录“相机 + 叠加层”（不含桌面）：

```bash
python scripts/v1v2_live.py --demo 3d --record demo_3d.mp4
python scripts/v1v2_live.py --source path/to/video.avi --demo fruit --headless --record demo_fruit.mp4
```

端到端任务页（可选，未纳入最终统计；演示视频用真实浏览器）：

```powershell
start apps\browser_task.html
# 或者一键启动手势鼠标 + 任务页：
powershell -ExecutionPolicy Bypass -File scripts\start_e2e.ps1 -Mode hand
# 鼠标基线：
powershell -ExecutionPolicy Bypass -File scripts\start_e2e.ps1 -Mode mouse
```

完成 5 个目标、1 次拖拽、滚动到底部后，右下方会显示总耗时，并可下载 CSV。
页面顶部可选择“手控/鼠标”和“第几次”；如果以后要做正式统计，建议手控 10 次、
鼠标 10 次，CSV 以 `e2e_<condition>_<trial>_*.csv` 命名，放到
`runs/eval/e2e/` 后运行 `python scripts/summarize_e2e.py --csv-dir runs/eval/e2e`。
最终报告**未纳入**这组 10$\times$2 统计；演示视频用真实浏览器完成，任务页和脚本
只作为后续复现工具保留。

`--game` 是 `--demo hockey` 的别名。带 `--mouse` 时双手张开 0.6 s 进入演示；
不带 `--mouse` 时启动即进入。握拳 1.0 s 退出，`g` 手动切换，`r` 重置当前
演示，`q` 退出。演示中丢手只暂停并提示，不会自动切回鼠标。

- 空气曲棍球：掌心控制挡板，先到 3 分；挡板速度会给冰球加力。
- 3D 操控：单手捏合旋转，双手捏合移动/缩放，松手保留惯性。
- 切水果：食指快速划过水果，连击加分；炸弹扣命，5 条命、60 s 一轮。

训练 / 评估：

```bash
python scripts/train_gesture.py --model gru --epochs 40
python scripts/eval_gesture.py --checkpoint runs/gesture_gru/best.pt --data data/gesture --split val
python scripts/eval_continuous.py --preds runs/eval/gru_gt_val/preds.npz --data data/gesture --split val

# 官方 test（模型冻结后只跑一次）
python scripts/build_pose_dataset.py --out data/pose --splits test
python scripts/eval_pose.py --split test
python scripts/eval_gesture.py --checkpoint runs/gesture_gru/best.pt --data data/gesture --split test
python scripts/eval_continuous.py --preds runs/eval/gru_gt_test/preds.npz --data data/gesture --split test
```

一键复现全部 test 指标（V1 + 四个 V2 模型 + 连续评估）：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\eval_test_all.ps1
```

检测器 ONNX 导出与 CPU 延迟：

```bash
python scripts/export_pose_onnx.py
```

V1 训练命令和集群脚本见 `scripts/cluster/`。

## 已知问题

- V1 在 IPN（第三人称、他人拍摄）上训练，本人摄像头存在域差；S1 同会话域适应已完成；S2 用于跨会话验证，S3 视时间决定是否封存。
- V2 的 15 类是 IPN 手势，不含“捏合/开掌/握拳”；鼠标点击/滚轮目前用几何规则，属于 hybrid 方案。
- 手心/手背朝向相反时，关键点语义可能镜像；跟踪能压位置抖动，压不了语义。
- 5 点校准已实现；校准文件是本机生成的 `configs/calibration.json`（已忽略），换摄像头/分辨率/显示缩放后需重标。
- 演示模式约 27 FPS，快速动作仍有一到两帧延迟；切水果用短时前瞻补偿。
- 双手演示丢手时会暂停并提示，不会自动退出；按 `r` 重开、`g` 回鼠标。
- IPN test 已在模型冻结后评估一次（未用于调参）；S1 结果仍是同一会话 held-out，不能当作跨会话测试。

## 许可

代码 MIT。IPN Hand / IPN HandS 数据遵循 CC BY 4.0，引用见论文。
