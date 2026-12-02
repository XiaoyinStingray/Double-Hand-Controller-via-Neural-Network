# Reproduce the S1 5-fold by-repetition domain-adaptation experiment.
# Usage: conda activate hand; powershell -ExecutionPolicy Bypass -File scripts\train_s1_folds.ps1

$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"

Write-Host "[1/4] build 5 repetition folds"
python scripts/make_s1_folds.py

Write-Host "[2/4] train + evaluate each fold"
foreach ($f in 0..4) {
    python scripts/train_gesture.py --data data/gesture `
        --extra-data "data/self/s1_fold$f" `
        --init runs/gesture_gru/best.pt --model gru --epochs 15 --lr 3e-4 `
        --extra-repeat 10 --out "runs/gesture_gru_s1_fold$f"
    python scripts/eval_gesture.py --checkpoint "runs/gesture_gru_s1_fold$f/best.pt" `
        --data "data/self/s1_fold$f" --split val --out "runs/eval/gru_s1_fold$f"
    python scripts/eval_gesture.py --checkpoint runs/gesture_gru/best.pt `
        --data "data/self/s1_fold$f" --split val --out "runs/eval/gru_s1_fold${f}_base"
}

Write-Host "[3/4] figure + JSON summary"
python scripts/analysis/s1_folds_figure.py

Write-Host "done. See runs/eval/gru_s1_fold* and docs/report/figures/s1_domain_cv.pdf"
