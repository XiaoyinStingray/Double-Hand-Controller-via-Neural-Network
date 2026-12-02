# Reproduce the one-shot IPN test evaluation.
# Usage: conda activate hand; powershell -ExecutionPolicy Bypass -File scripts\eval_test_all.ps1

$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"

Write-Host "[1/6] build test pose labels"
python scripts/build_pose_dataset.py --out data/pose --splits test

Write-Host "[2/6] refresh pose bundle (train/val/test)"
python scripts/export_pose_bundle.py --skip-tar

Write-Host "[3/6] YOLO-pose test metrics"
python scripts/eval_pose.py --split test --out runs/eval/pose_test
python scripts/analysis/v1_pose_metrics.py --split test --tag test `
    --conf 0.01 --qualitative 0 --out docs/report/figures

Write-Host "[4/6] gesture models on test (GT + MediaPipe)"
foreach ($m in @("mlp", "tcn", "transformer", "gru")) {
    python scripts/eval_gesture.py --checkpoint "runs/gesture_$m/best.pt" `
        --data data/gesture --split test --out "runs/eval/${m}_gt_test"
    python scripts/eval_gesture.py --checkpoint "runs/gesture_$m/best.pt" `
        --data data/gesture_mpholistic --split test --out "runs/eval/${m}_mph_test"
}

Write-Host "[5/6] continuous evaluation"
python scripts/eval_continuous.py --preds runs/eval/gru_gt_test/preds.npz `
    --data data/gesture --split test --min-len 20 --smooth 9 --conf 0.3 `
    --out runs/eval/gru_gt_test_cont03
python scripts/eval_continuous.py --preds runs/eval/gru_gt_test/preds.npz `
    --data data/gesture --split test --min-len 20 --smooth 9 --conf 0.4 `
    --out runs/eval/gru_gt_test_cont04

Write-Host "[6/6] test comparison figure"
python scripts/analysis/v2_test_compare.py

Write-Host "done. See runs/eval/*_test and docs/report/figures/v2_test_comparison.pdf"
