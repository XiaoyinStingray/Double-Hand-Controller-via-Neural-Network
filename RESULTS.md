# 实验结果

最后更新：2026-12-03。val 用于模型选择；IPN HandS 官方 test 在模型冻结后评估一次，
未参与调参。S2/S3 跨会话自采尚未采集，相关结论仍作为局限。

## 硬件

| 用途 | 配置 |
| --- | --- |
| 本地训练/推理 | RTX 4060 Laptop 8 GB，Python 3.9，torch 2.3.0+cu121 |
| 集群训练 | 2080Ti 11 GB（PBS 单卡），torch 2.7.0+cu118 |

## 数据

| 项 | 值 |
| --- | --- |
| IPN HandS | 200 视频，50 人，801,476 帧，15 类（14 手势 + 非手势） |
| 划分 | 148 train / 52 test（视频级）；训练时再从 train 划 133 / 15 做 train/val |
| 类别分布 | NOG 32.8%，P1F 27.7%，P2F 28.1%，其余 11 类合计 11.4% |
| 检测/姿态抽帧 | 10 fps（stride 3 on 30 fps），26,600 train / 1,500 val / 5,200 test |
| 序号分类窗口 | T=16，stride 2，399,287 train / 30,269 val / 105,962 test |

## V1：YOLO11n-pose

训练：100 epochs，imgsz 640，batch 16，AMP，2080Ti，约 6.4 小时。

| 指标 | bbox | pose |
| --- | ---: | ---: |
| Precision | 0.968 | 0.907 |
| Recall | 0.931 | 0.805 |
| mAP50 | 0.979 | 0.824 |
| mAP50-95 | 0.822 | 0.578 |

- 本地 `model.val` 复现集群结果，误差 < 0.001。
- 4060、640、PyTorch FP32：摄像头单帧 infer p50 11.8 / p95 19.7 ms（240 帧，无手）；带手视频 p50 12.8 / p95 19.7 ms。
- 权重：`runs/pose/full/best.pt`（6 MB）。

关键点 PCK（1500 图，conf 0.01，IoU 0.5 匹配，按 GT 手框对角线归一化）：

| 指标 | 值 |
| --- | ---: |
| 匹配召回 | 0.976（1287/1318） |
| PCK@0.1 | 0.922 |
| PCK@0.2 | 0.979 |
| PCK@0.3 | 0.992 |

### IPN test（模型冻结后评估一次）

| 指标 | bbox | pose |
| --- | ---: | ---: |
| Precision | 0.984 | 0.933 |
| Recall | 0.972 | 0.863 |
| mAP50 | 0.992 | 0.877 |
| mAP50-95 | 0.849 | 0.620 |

test 共 5,200 图 / 4,719 只手；PCK 在 conf 0.01、IoU 0.5 下匹配 4,663 只
（召回 0.988），PCK@0.1/0.2/0.3 分别为 0.942/0.984/0.995，平均归一化 RMSE 0.058。
test 指标高于 val，说明 val 的 15 个视频划分偏保守；两者都保留在报告中。

受控退化（同一 val，PCK 条件于匹配手）：

| 条件 | 检测召回 | PCK@0.1 | PCK@0.2 |
| --- | ---: | ---: | ---: |
| clean | 0.976 | 0.922 | 0.979 |
| dark (×0.5) | 0.976 | 0.923 | 0.980 |
| bright (×1.6) | 0.982 | 0.910 | 0.977 |
| blur (5×5) | 0.979 | 0.918 | 0.978 |
| noise (σ=15) | 0.451 | 0.871 | 0.969 |
| lowres (320→640) | 0.978 | 0.919 | 0.979 |

光照/模糊/低分辨率基本稳定；强高斯噪声下检测召回减半，条件 PCK 反而偏高（只剩易检样本），需与召回联合解读。

### 检测器部署（640，batch 1）

| 后端 | 大小 | p50 | p95 |
| --- | ---: | ---: | ---: |
| PyTorch FP32，4060 | 6.2 MB | 11.8 ms | 19.7 ms |
| ONNX Runtime CPU | 12.2 MB | 21.0 ms | 22.2 ms |

ONNX 导出与 CPU 延迟脚本：`python scripts/export_pose_onnx.py`。本机未装 ORT-GPU/TensorRT，正式实时演示仍用 PyTorch CUDA；检测器 ONNX 也可直接用
`python scripts/v1v2_live.py --model runs/export/hand_pose.onnx ...` 跑完整管线（CPU p50 22.1 / p95 24.3 ms）。

## V2：手势分类

输入：每帧 85 维（21×2 位置 + 21×2 速度 + presence），腕原点/掌长归一化，左手镜像。

### 模型对比（val，GT 关键点）

| 模型 | 参数量 | acc | macro-F1 | MediaPipe acc | MediaPipe F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP-frame | ~29 K | 0.816 | 0.523 | 0.749 | 0.460 |
| TCN | 211 K | 0.886 | 0.629 | 0.845 | 0.579 |
| Transformer | 286 K | 0.891 | 0.622 | 0.867 | 0.583 |
| **GRU** | 510 K | **0.900** | **0.642** | **0.864** | **0.591** |

### 模型对比（test，GT / MediaPipe）

| 模型 | test acc | test macro-F1 | MP test acc | MP test macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| MLP-frame | 0.776 | 0.488 | 0.733 | 0.446 |
| TCN | 0.849 | 0.574 | 0.823 | 0.546 |
| Transformer | 0.864 | 0.585 | 0.845 | 0.563 |
| **GRU** | **0.875** | **0.601** | **0.848** | **0.579** |

test 共 105,962 个窗口。四个模型的排序与 val 一致，GRU 仍最好；test
macro-F1 比 val 低约 0.04，符合“val 只有 15 个视频”的预期。

### 连续评估（min_len 20，smooth 9）

| 模型 | conf | precision | recall | micro-F1 | FP/分钟 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP | 0.3 | 0.493 | 0.625 | 0.551 | 7.23 |
| Transformer | 0.3 | 0.692 | 0.681 | 0.686 | 3.41 |
| Transformer | 0.4 | 0.713 | 0.668 | 0.689 | 3.02 |
| **GRU** | 0.3 | 0.760 | 0.694 | **0.726** | 2.46 |
| **GRU** | 0.4 | 0.837 | 0.623 | 0.714 | **1.36** |

test 连续评估（GRU，test 共 212,681 帧 / 118.2 分钟）：

| 模型 | conf | precision | recall | micro-F1 | FP/分钟 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **GRU** | 0.3 | 0.683 | 0.631 | 0.656 | 3.42 |
| **GRU** | 0.4 | 0.770 | 0.583 | **0.663** | **2.03** |
| Transformer | 0.3 | 0.649 | 0.634 | 0.642 | 4.00 |

test 上 conf 0.4 的 micro-F1 反而略高于 0.3，说明 test 的片段边界和类别分布
与 val 不同；实时层仍采用较高阈值以压低误触发。

### ONNX（batch=1，CPU，200 次）

| 模型 | 大小 | max abs diff | p50 | p95 |
| --- | ---: | ---: | ---: | ---: |
| MLP | 0.12 MB | 1.4e-6 | 0.059 ms | 0.063 ms |
| Transformer | 1.20 MB | 2.4e-6 | 0.428 ms | 0.452 ms |
| GRU | 2.04 MB | 1.7e-6 | 0.383 ms | 0.618 ms |

### S1 自采域适应（同一会话，5 折按重复次数交叉验证）

S1：15 类 × 15 次 = 225 段，640×480/30 fps。5 折每折留出 3 个 repetition
（45 段、约 1,024 窗），其余 12 个（180 段、约 4,095 窗）训练；5 折均从同一
IPN 预训练 GRU 初始化（repeat 10、15 epoch、lr 3e-4）。

| 模型 | S1 acc | S1 macro-F1 | IPN val macro-F1 |
| --- | ---: | ---: | ---: |
| IPN-only | 0.135±0.033 | 0.086±0.023 | **0.642** |
| S1 fine-tuned | **0.442±0.018** | **0.443±0.026** | 0.619±0.001 |

单次 reps 14–15 划分的结果为 IPN-only 0.157/0.111、微调 0.470/0.462，
与 5 折中 fold 4（reps 13–15，macro-F1 0.450）一致。更强 S1 权重（repeat 20）
可把 IPN val 拉回 0.628，但单次 held-out 降到 0.446。

注意：S1 的 held-out 与训练集来自**同一会话**，只能作为本人摄像头域适应的
in-domain upper bound，不等价于跨会话泛化。S2/S3 未采集，跨会话仍是本项目的
主要局限；IPN 官方 test 提供了跨受试者证据，但不能替代跨会话自采测试。

## 复现

```bash
# 手势分类
python scripts/build_gesture_dataset.py
python scripts/train_gesture.py --model gru --epochs 40
python scripts/eval_gesture.py --checkpoint runs/gesture_gru/best.pt \
    --data data/gesture --split val
python scripts/eval_continuous.py --preds runs/eval/gru_gt_val/preds.npz \
    --data data/gesture --split val --min-len 20 --smooth 9 --conf 0.3
python scripts/export_gesture_onnx.py --checkpoint runs/gesture_gru/best.pt

# S1 自采域适应（reps 1-13 训练 / 14-15 held-out）
python scripts/build_self_dataset.py --session S1_train --split-name train \
    --out data/self/gesture_s1_train
python scripts/build_self_dataset.py --session S1_val --split-name val \
    --out data/self/gesture_s1_val
python scripts/train_gesture.py --data data/gesture \
    --extra-data data/self/gesture_s1_train \
    --init runs/gesture_gru/best.pt --model gru --epochs 15 --lr 3e-4 \
    --extra-repeat 10 --out runs/gesture_gru_s1_holdout
python scripts/eval_gesture.py --checkpoint runs/gesture_gru_s1_holdout/best.pt \
    --data data/self/gesture_s1_val --split val \
    --out runs/eval/gru_s1_val_ft

# S1 5 折按重复次数交叉验证（报告主表）
powershell -ExecutionPolicy Bypass -File scripts\train_s1_folds.ps1

# 检测/姿态
python scripts/build_pose_dataset.py --out data/pose
python scripts/train_pose.py --data data/pose/pose.yaml --epochs 100 --batch 16
python scripts/export_pose_onnx.py

# IPN 官方 test（模型冻结后只跑一次）
python scripts/build_pose_dataset.py --out data/pose --splits test
python scripts/export_pose_bundle.py --skip-tar
python scripts/eval_pose.py --split test --out runs/eval/pose_test
python scripts/analysis/v1_pose_metrics.py --split test --tag test \
    --conf 0.01 --qualitative 0 --out docs/report/figures
python scripts/eval_gesture.py --checkpoint runs/gesture_gru/best.pt \
    --data data/gesture --split test --out runs/eval/gru_gt_test
python scripts/eval_continuous.py --preds runs/eval/gru_gt_test/preds.npz \
    --data data/gesture --split test --min-len 20 --smooth 9 --conf 0.3 \
    --out runs/eval/gru_gt_test_cont03

# 报告图表/离线分析（输出到 docs/report/figures，本地忽略）
python scripts/analysis/v1_pose_metrics.py
python scripts/analysis/v1_robustness.py
python scripts/analysis/v1_training.py
python scripts/analysis/v2_figures.py
python scripts/analysis/v2_test_compare.py
python scripts/analysis/s1_figures.py
python scripts/analysis/s1_folds_figure.py
python scripts/analysis/ui_figures.py
```

## 说明

- 类别不平衡明显，训练使用类别加权 CE；评估用 macro-F1 和每类指标，不只报 accuracy。
- 4 个 IPN 视频的 AVI 流有损坏，10 fps 抽帧尾部少 3–4 帧，已单独标记，不影响关键点序列。
- IPN HandS 的 MediaPipe Hands 文件在 Google Drive 已 404，改用 MP Holistic 的 hand_landmarks 作为噪声基线。
- 实时系统：V0 规则鼠标约 30 FPS；V1+V2 摄像头约 27–30 FPS，处理阶段 p50 10.8 ms（无手）/18.7 ms（曲棍球）。规则鼠标、hybrid、校准和三个演示已实现，交互说明见 README。
- S1 自采数据已采集并用于同会话域适应；S2/S3 跨会话未采集，端到端浏览器任务和游戏得分尚未纳入本表。
- IPN test 已在模型冻结后评估一次，未用于调参；test 的 V1/V2/连续指标见上文。
