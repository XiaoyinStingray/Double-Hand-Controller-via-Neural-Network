# 基于目标检测与关键点序列的手势操控系统

**《深度学习实践》课程大作业 · 进阶题 1：基于目标检测的手势操控**

赵俊宇 · PB24061271 · 中国科学技术大学信息科学技术学院

用普通摄像头完成 **手部检测 → 21 点关键点 → 时序手势分类 → 交互控制** 的完整链路：单手鼠标、双手鼠标，以及空气曲棍球、3D 操控、切水果三个双手交互演示。检测回答“手在哪”，序列模型回答“在做什么”，几何层负责稳定、低延迟的连续控制。

![实机运行](assets/ui_grid.jpg)

*实时关键点、单手鼠标、双手鼠标、空气曲棍球、3D 操控、切水果——同一台机器、同一套管线。*

---

## 目录

- [设计要点](#设计要点)
- [系统架构](#系统架构)
- [主要结果](#主要结果)
- [快速开始](#快速开始)
- [训练与评估](#训练与评估)
- [项目结构](#项目结构)
- [已知局限](#已知局限)
- [数据与许可](#数据与许可)

---

## 设计要点

- **两阶段感知**：YOLO11n-pose 同时输出手框和 21 个关键点，交并比跟踪维持多手身份；门控循环网络对 16 帧关键点序列做 15 类分类。
- **语义 + 几何混合交互**：IPN 手势类别不含“捏合 / 开掌 / 握拳”，因此点击、拖拽、滚轮、急停由几何规则完成，挥手、缩放等语义交给序列模型。
- **单手 / 双手统一管线**：同一套检测、跟踪、特征和分类管线驱动系统鼠标、双手鼠标和三个游戏；固定“定位手 / 点击手”，丢手只暂停、不自动退出。
- **完整量化评测**：验证集用于模型选择，IPN 官方测试集在模型冻结后只评估一次；另有 GT→MediaPipe 掉点、受控退化、自采手势集五折域适应、ONNX 延迟和实时帧率。
- **端侧可部署**：检测器和分类器均导出 ONNX，给出 PyTorch CUDA 与 ONNX CPU 的 p50 / p95 延迟，提供无 GPU 环境的回退路径。

---

## 系统架构

![系统总体管线](assets/arch.png)

- **感知**：摄像头 640×480 / 30 fps → YOLO11n-pose 输出手框与 21 个关键点 → 交并比匹配 + 指数平滑维持身份。
- **理解**：每只手维护滑动窗口，单帧特征 85 维（归一化坐标 42 维 + 速度 42 维 + 可见性 1 维），窗口 16 帧约 0.53 s，双向门控循环网络输出 15 类概率。
- **交互**：稳定几何标签与序列语义共同驱动输出；五点校准把相机坐标映射到屏幕，鼠标动作与三个双手演示共用同一决策层。

**为什么分两阶段？** 单帧检测无法区分“指向”“点击”“挥动”等动态手势；纯关键点序列又缺少显式的目标检测环节。检测负责手在哪里，序列模型负责在做什么，几何层负责需要精确、低延迟的连续控制。

---

## 主要结果

**检测与姿态（IPN HandS）**

| 划分 | 图像 / 只手 | bbox mAP50 | pose mAP50 | PCK@0.2 |
| :-- | --: | --: | --: | --: |
| val | 1,500 / 1,318 | 0.979 | 0.824 | 0.979 |
| test | 5,200 / 4,719 | **0.992** | **0.877** | **0.984** |

**手势分类与连续识别（门控循环网络）**

| 任务 | 划分 | 输入 | 指标 |
| :-- | :-- | :-- | :-- |
| 滑窗分类 | val | GT / MediaPipe | macro-F1 **0.642** / 0.591 |
| 滑窗分类 | test | GT / MediaPipe | macro-F1 **0.601** / 0.579 |
| 连续识别 | val | smooth 9 · min_len 20 | micro-F1 **0.726**，误触发 2.46 次/分 |
| 连续识别 | test | smooth 9 · min_len 20 | micro-F1 **0.656**（conf 0.3）/ 0.663（conf 0.4） |

**实时性与域适应**

| 项目 | 条件 | 结果 |
| :-- | :-- | :-- |
| 实时帧率 | RTX 4060 Laptop | 单手约 30 FPS，双手演示 24–27 FPS |
| 端侧延迟 | ONNX CPU | 检测器 21.0 ms，分类器 0.38 ms |
| 自采手势集域适应 | 225 段，五折 | macro-F1 0.086 → **0.443**；IPN val 0.642 → 0.619 |

更细的模型对比、逐类指标、GT→MediaPipe 掉点、鲁棒性曲线与复现命令见 [`RESULTS.md`](RESULTS.md)。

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

使用 [IPN Hand](https://gibranbenitez.github.io/IPN_Hand/) 与 [IPN HandS](https://github.com/GibranBenitez/IPN-hand/blob/master/README_HandS.md)：

- IPN Hand：200 段 640×480 / 30 fps 视频，50 名受试者，13 类手势，CC BY 4.0；
- IPN HandS：逐帧人工校正的 21 点关键点与时序标注，官方 148 / 52 视频划分。

```bash
python scripts/download_data.py
python scripts/audit_ipn.py --landmarks data/raw/IPN_HandS_landmarks_GT
python scripts/extract_frames.py --split train --stride 3
python scripts/build_gesture_dataset.py
python scripts/build_pose_dataset.py
```

数据与模型权重不进入仓库；`ffmpeg` 建议放在 `tools/ffmpeg/` 或加入 `PATH`。

### 3. 校准与运行

先做五点校准：

```bash
python scripts/calibrate.py --monitor 0
python scripts/v1v2_live.py --mouse --dry-run --calibration configs/calibration.json
```

目标点显示在屏幕内侧，但四个外点会映射到屏幕边缘，所以手不用伸到摄像头画面之外也能碰到任务栏和屏幕底部。用食指指向绿点、确认光标跟随，按空格采集；`r` 重做当前点，`Esc` / `q` 取消。换摄像头、分辨率或显示缩放后需要重标。

单手鼠标（食指指向移动光标，拇指、食指捏合点击，开掌滚动，握拳暂停）：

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

演示中双手张开 0.6 s 进入，握拳 1.0 s 退出；`g` 手动切换，`r` 重置，`q` 退出。点击阈值可用 `--click-sensitivity easy|normal|strict` 调整，摄像头窗口过大时用 `--preview-scale 0.6`。

### 4. 录制演示

一条命令录“屏幕 + 摄像头预览”，不需要额外录制软件：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\record_demo_full.ps1 -Mode single  -Seconds 120
powershell -ExecutionPolicy Bypass -File scripts\record_demo_full.ps1 -Mode twohand -Seconds 120
powershell -ExecutionPolicy Bypass -File scripts\record_demo_full.ps1 -Mode hockey  -Seconds 90
```

脚本会启动手势程序、打开浏览器、倒数 5 秒后录制整个桌面，摄像头预览窗口留在角落。只录相机叠加层可用 `v1v2_live.py --record demo.mp4`。

录完后可裁掉终端与 IDE，生成最终演示（标题卡 + 单手 / 双手 + 三个游戏 + 指标卡）：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\edit_demo.ps1 -Mode single
python scripts\make_demo_cards.py
python scripts\build_final_demo.py
```

输出 `demo_final_4min.mp4`（约 4 分 14 秒，1920×1080），包含标题页、5 个 4 s 分段介绍页、单手 / 双手鼠标、三个游戏和指标页。

---

## 训练与评估

### 手势分类

```bash
python scripts/train_gesture.py --model gru --epochs 40
python scripts/eval_gesture.py --checkpoint runs/gesture_gru/best.pt \
    --data data/gesture --split val
python scripts/eval_continuous.py --preds runs/eval/gru_gt_val/preds.npz \
    --data data/gesture --split val --min-len 20 --smooth 9 --conf 0.3
```

对照模型包括逐帧 MLP、TCN、Transformer 和 GRU；GRU 在 val / test 上 macro-F1 均最高。

### 检测与姿态

```bash
python scripts/build_pose_dataset.py --out data/pose
python scripts/train_pose.py --data data/pose/pose.yaml --epochs 100 --batch 16
python scripts/export_pose_onnx.py
```

检测器训练使用 2080Ti、100 轮、640 输入、batch 16、AMP；本地 `model.val` 可复现集群结果。

### 官方测试集（一次性）

模型与超参冻结后只评估一次，未用于调参：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\eval_test_all.ps1
```

该脚本覆盖检测与姿态指标、四个手势分类模型、GT / MediaPipe 和连续评估。

### 自采手势集域适应

采用五折按重复次数交叉验证，避免单次划分方差：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\train_s1_folds.ps1
```

结果：仅用 IPN 时，自采留出集上的宏平均 F1 为 0.086 ± 0.023；自采微调后为 0.443 ± 0.026。IPN 验证集宏平均 F1 从 0.642 降到 0.619 ± 0.001。跨会话自采数据尚未采集，作为后续工作。

---

## 项目结构

```text
src/
  datasets/   IPN HandS 关键点、滑窗数据集
  models/     GRU / Transformer / TCN / MLP
  tracking/   交并比跟踪 + 指数平滑 + ID 回收
  control/    光标映射、One-Euro 滤波、鼠标动作、双手鼠标
  features/   85 维关键点特征与几何规则
  app/        空气曲棍球、3D 操控、切水果
scripts/      数据、训练、评估、校准、实时管线、演示录制
  analysis/   报告图表与离线分析
  cluster/    PBS 集群训练脚本
assets/       README 配图
```

---

## 已知局限

- 检测与分类模型在 IPN 第三人称视频上训练，本人摄像头存在距离、光照、背景和手型差异；自采手势集的同会话域适应有效，跨会话数据尚未采集。
- IPN 的 15 类手势不含“捏合 / 开掌 / 握拳”，点击与滚轮由几何规则完成，属于混合方案。
- 手心与手背朝向相反时关键点语义可能镜像；跟踪能压位置抖动，压不了语义。
- 动态手势（单指顺时针 / 逆时针、挥动）F1 明显低于静态类，27 FPS 下的时序分辨率与关键点噪声是主因。
- IPN 测试集在模型冻结后只评估一次；自采手势集结果仍是同一会话留出，不能当作跨会话测试。

---

## 数据与许可

代码使用 MIT License，见 [`LICENSE`](LICENSE)。  
IPN Hand / IPN HandS 数据遵循 CC BY 4.0，使用时请引用：

- G. Benitez-Garcia et al., *IPN Hand: A Video Dataset and Benchmark for Real-Time Continuous Hand Gesture Recognition*, ICPR 2021.
- G. Benitez-Garcia et al., *IPN HandS: manually corrected 21-keypoint landmarks and temporal annotations*.

模型、数据和自采视频不进入仓库；实验报告 PDF 与演示视频作为课程附件提交。
