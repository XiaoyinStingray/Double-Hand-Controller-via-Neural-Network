# 基于目标检测与关键点序列的手势操控系统

《深度学习实践》课程大作业 · 进阶题 1：基于目标检测的手势操控  
赵俊宇 · PB24061271 · 中国科学技术大学信息科学技术学院

用普通摄像头实时检测手部、估计 21 个关键点、识别时序手势，进而完成
**单手鼠标控制**、**双手鼠标** 和 **三个双手交互演示**（空气曲棍球、3D 操控、切水果）。
系统覆盖检测、跟踪、序列分类、交互控制和端侧部署的完整链路，并在 IPN HandS
官方 val / test 上给出检测、姿态、分类、连续评估和延迟指标。

---

## 项目亮点

- **两阶段感知**：YOLO11n-pose 同时输出手框和 21 个关键点，IoU 跟踪维持多手身份；
  GRU 对 $T=16$ 的关键点序列做 15 类手势分类。检测负责“手在哪”，序列模型负责“在做什么”。
- **语义 + 几何混合交互**：IPN 手势类别不含“捏合/开掌/握拳”，因此点击、拖拽、滚轮、
  急停由几何规则完成，挥手/缩放等语义交给 GRU；精度和低延迟兼得。
- **单手/双手统一管线**：同一套检测、跟踪、特征和分类管线驱动 OS 鼠标、双手鼠标和三个游戏；
  固定“定位手/点击手”，丢手只暂停、不自动退出，降低误操作。
- **完整量化评测**：val 用于模型选择，IPN 官方 test 在模型冻结后只评估一次；
  另有 GT→MediaPipe 掉点、受控退化、S1 5 折域适应、ONNX 延迟和实时 FPS。
- **端侧可部署**：检测器和 GRU 均导出 ONNX，给出 PyTorch CUDA 与 ONNX CPU 的 p50/p95
  延迟，提供无 GPU 环境的回退路径。

### 主要结果

| 任务 | 数据 | 指标 |
| --- | --- | --- |
| V1 手部检测 | IPN HandS val，1,500 图 / 1,318 只手 | bbox mAP50 **0.979**，mAP50-95 0.822 |
| V1 姿态 | 同上 | pose mAP50 **0.824**，PCK@0.2 **0.979** |
| V1 检测/姿态 | IPN HandS test，5,200 图 / 4,719 只手 | bbox mAP50 **0.992**，pose mAP50 **0.877**，PCK@0.2 **0.984** |
| V2 手势分类（GRU） | val，30,269 窗 | macro-F1 **0.642**（GT）/ **0.591**（MediaPipe） |
| V2 手势分类（GRU） | test，105,962 窗 | macro-F1 **0.601**（GT）/ **0.579**（MediaPipe） |
| V2 连续评估（GRU） | val，smooth 9 / min_len 20 | micro-F1 **0.726**，误触发 2.46 次/分钟 |
| V2 连续评估（GRU） | test，smooth 9 / min_len 20 | micro-F1 **0.656**（conf 0.3）/ **0.663**（conf 0.4） |
| S1 域适应（5 折） | 本人摄像头 225 段 | S1 macro-F1 **0.086→0.443**；IPN val 0.642→0.619 |
| 实时系统 | RTX 4060 Laptop | 单手约 30 FPS，双手演示 24–27 FPS |
| 端侧 | ONNX CPU | V1 21.0 ms，GRU 0.38 ms |

更完整的模型对比、逐类指标、GT→MediaPipe 掉点、鲁棒性和复现命令见
[`RESULTS.md`](RESULTS.md)。

---

## 系统架构

```mermaid
flowchart LR
    cam[Camera<br/>640×480 @30fps] --> det[YOLO11n-pose<br/>bbox + 21 keypoints]
    det --> trk[IoU tracker<br/>EMA + ID recovery]
    trk --> feat[Feature builder<br/>wrist-normalize + velocity<br/>T=16 sliding window]
    feat --> gru[BiGRU<br/>15 gesture classes]
    gru --> hybrid[Hybrid layer<br/>semantics + geometry]
    det --> hybrid
    hybrid --> mouse[OS mouse<br/>cursor / click / drag / scroll]
    hybrid --> demo[Two-hand demos<br/>hockey / 3D / fruit]
    cal[5-point homography] --> mouse
```

**为什么分两阶段？** 单帧检测无法区分“指向”“点击”“挥动”等动态手势；
纯关键点序列又缺少显式的目标检测环节。YOLO-pose 负责手在哪里，GRU 负责在做什么，
几何层负责需要精确、低延迟的连续控制。

---

## 快速开始

### 1. 环境

Python 3.9 + PyTorch 2.3.0 (cu121)。Windows 本地：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1
conda activate hand
python scripts/check_env.py --require-app
```

Linux 训练环境：

```bash
bash scripts/setup_env.sh hand
```

### 2. 数据

使用 [IPN Hand](https://gibranbenitez.github.io/IPN_Hand/) 和
[IPN HandS](https://github.com/GibranBenitez/IPN-hand/blob/master/README_HandS.md)：

- IPN Hand：200 段 640×480 @30fps 视频，50 人，13 类手势，CC BY 4.0；
- IPN HandS：逐帧人工校正的 21 点关键点 + 时序标注，官方 148/52 视频划分。

```bash
python scripts/download_data.py
python scripts/audit_ipn.py --landmarks data/raw/IPN_HandS_landmarks_GT
python scripts/extract_frames.py --split train --stride 3
python scripts/build_gesture_dataset.py
python scripts/build_pose_dataset.py
```

数据和模型权重不进入仓库；`ffmpeg` 建议放在 `tools/ffmpeg/` 或加入 `PATH`。

### 3. 校准与运行

先做 5 点校准（推荐）：

```bash
python scripts/calibrate.py --monitor 1
python scripts/v1v2_live.py --mouse --dry-run --calibration configs/calibration.json
```

目标点显示在屏幕内侧，但四个外点会映射到**屏幕边缘**，所以手不用伸到摄像头画面外
也能碰到任务栏和屏幕底部。用食指指向绿色点、确认 `FINGERTIP` 跟随，按空格采集；
`r` 重做当前点，`Esc/q` 取消。换摄像头、分辨率或显示缩放后需要重标。

单手鼠标（食指指向移动光标，拇指-食指捏合点击，开掌滚动，握拳暂停）：

```bash
python scripts/v1v2_live.py --mouse --calibration configs/calibration.json \
    --click-sensitivity easy --preview-scale 0.62
```

双手鼠标（一只手定位、另一只手点击）：

```bash
python scripts/v1v2_live.py --mouse --two-hand-mouse --calibration configs/calibration.json \
    --click-sensitivity easy --preview-scale 0.62
```

三个双手演示：

```bash
python scripts/v1v2_live.py --demo hockey    # 空气曲棍球
python scripts/v1v2_live.py --demo 3d        # 3D 操控
python scripts/v1v2_live.py --demo fruit     # 切水果
```

演示中双手张开 0.6 s 进入，握拳 1.0 s 退出；`g` 手动切换，`r` 重置，`q` 退出。
点击阈值可用 `--click-sensitivity easy|normal|strict` 调整；摄像头窗口太大用
`--preview-scale 0.6`。

### 4. 录制演示

一条命令录“屏幕 + 摄像头预览”（不需要 OBS）：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\record_demo_full.ps1 -Mode single -Seconds 120
powershell -ExecutionPolicy Bypass -File scripts\record_demo_full.ps1 -Mode twohand -Seconds 120
powershell -ExecutionPolicy Bypass -File scripts\record_demo_full.ps1 -Mode hockey -Seconds 90
```

脚本会启动手势程序、打开真实浏览器、倒数 5 秒后录整个桌面；摄像头预览窗口留在角落，
画面和手会一起录进去。只录相机叠加层可用 `v1v2_live.py --record demo.mp4`。

录完后可裁掉终端/IDE 并生成最终演示（标题卡 + 单手/双手 + 三个游戏 + 指标卡）：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\edit_demo.ps1 -Mode single
python scripts\make_demo_cards.py
python scripts\build_final_demo.py
```

输出 `demo_final_4min.mp4`（约 4 分 14 秒，1920×1080），包含标题页、5 个 4 s
分段介绍页、单手/双手鼠标、三个游戏和指标页。介绍页用 HTML/CSS + headless Chrome
生成，采用纸张色、深青强调色和衬线标题的编辑设计，避免模板化的科技渐变风。

---

## 训练与评估

### V2 手势分类

```bash
python scripts/train_gesture.py --model gru --epochs 40
python scripts/eval_gesture.py --checkpoint runs/gesture_gru/best.pt \
    --data data/gesture --split val
python scripts/eval_continuous.py --preds runs/eval/gru_gt_val/preds.npz \
    --data data/gesture --split val --min-len 20 --smooth 9 --conf 0.3
```

对照模型包括 MLP-frame、TCN、Transformer 和 GRU；GRU 在 val/test 上 macro-F1 均最高。

### V1 检测与姿态

```bash
python scripts/build_pose_dataset.py --out data/pose
python scripts/train_pose.py --data data/pose/pose.yaml --epochs 100 --batch 16
python scripts/export_pose_onnx.py
```

V1 训练使用 2080Ti、100 epoch、640 输入、batch 16、AMP；本地 `model.val` 可复现集群结果。

### 官方 test（一次性）

模型和超参冻结后只评估一次，未用于调参：

```bash
powershell -ExecutionPolicy Bypass -File scripts\eval_test_all.ps1
```

该脚本覆盖 V1 bbox/pose/PCK、V2 四个模型、GT/MediaPipe 和连续评估。

### S1 自采域适应

S1 采用 5 折按重复次数交叉验证，避免单次划分方差：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\train_s1_folds.ps1
```

结果：IPN-only 在 S1 held-out 上 macro-F1 `0.086±0.023`，S1 微调后
`0.443±0.026`；IPN val 从 0.642 降到 `0.619±0.001`。

### S2 跨会话验证

```bash
python scripts/build_self_dataset.py --session S2 --split-name val \
    --out data/self/gesture_s2
python scripts/eval_cross_session.py --data data/self/gesture_s2 --tag s2
```

会同时评估 IPN-only、S1 full 和 5 折 S1 模型，输出跨会话表和图。

---

## 项目结构

```text
src/
  datasets/   IPN HandS 关键点、滑窗数据集
  models/     GRU / Transformer / TCN / MLP
  tracking/   IoU 跟踪 + EMA + ID 回收
  control/    光标映射、One-Euro、鼠标动作、双手鼠标
  features/   85 维关键点特征与几何规则
  app/        空气曲棍球、3D 操控、切水果
scripts/      数据、训练、评估、校准、实时管线、演示录制
  analysis/   报告图表与离线分析
  cluster/    PBS / 集群训练脚本
```

---

## 已知局限

- V1/V2 在 IPN 第三人称视频上训练，本人摄像头存在距离、光照、背景和手型差异；
  S1 同会话域适应有效，跨会话泛化仍需 S2/S3 数据。
- IPN 的 15 类手势不含“捏合/开掌/握拳”，鼠标点击/滚轮由几何规则完成，属于 hybrid 方案。
- 手心/手背朝向相反时关键点语义可能镜像；跟踪能压位置抖动，压不了语义。
- 动态手势（C1F/C2F、挥动）F1 明显低于静态类，27 FPS 下的时序分辨率和关键点噪声是主因。
- TensorRT/ORT-GPU 未纳入本轮实验，ONNX CPU 作为无 GPU 回退。
- IPN test 在模型冻结后只评估一次；S1 结果仍是同一会话 held-out，不能当作跨会话测试。

---

## 数据与许可

代码使用 MIT License，见 [`LICENSE`](LICENSE)。  
IPN Hand / IPN HandS 数据遵循 CC BY 4.0，使用时请引用：

- G. Benitez-Garcia et al., *IPN Hand: A Video Dataset and Benchmark for Real-Time Continuous Hand Gesture Recognition*, ICPR 2021.
- G. Benitez-Garcia et al., *IPN HandS: manually corrected 21-keypoint landmarks and temporal annotations*.

模型、数据和自采视频不进入仓库；报告 PDF 与演示视频作为课程附件提交。
