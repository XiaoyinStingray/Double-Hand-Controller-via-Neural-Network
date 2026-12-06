# Start the end-to-end task page with the right input mode.
# Usage:
#   conda activate hand
#   powershell -ExecutionPolicy Bypass -File scripts\start_e2e.ps1 -Mode hand
#   powershell -ExecutionPolicy Bypass -File scripts\start_e2e.ps1 -Mode mouse
#   powershell -ExecutionPolicy Bypass -File scripts\start_e2e.ps1 -Mode calibrate

param(
    [ValidateSet("hand", "mouse", "calibrate")]
    [string]$Mode = "hand",
    [string]$Monitor = "1"
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
New-Item -ItemType Directory -Force -Path "runs\eval\e2e" | Out-Null

if ($Mode -eq "calibrate") {
    python scripts\calibrate.py --monitor $Monitor
    exit $LASTEXITCODE
}

if ($Mode -eq "hand") {
    if (-not (Test-Path "configs\calibration.json")) {
        Write-Host "没有校准文件，先运行 5 点校准..."
        python scripts\calibrate.py --monitor $Monitor
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    Write-Host "启动手势鼠标窗口。看到摄像头后，用食指移动光标、捏合点击。"
    Start-Process powershell -ArgumentList @(
        "-NoExit", "-Command",
        "Set-Location '$root'; python scripts\v1v2_live.py --mouse --calibration configs\calibration.json"
    )
    Start-Sleep -Seconds 2
    Start-Process (Join-Path $root "apps\browser_task.html")
    Write-Host "任务页已打开：条件选“手控（手势鼠标）”，第 1-10 次。"
    Write-Host "完成后点“下载 CSV”，把文件放到 runs\eval\e2e\。"
}

if ($Mode -eq "mouse") {
    Write-Host "鼠标基线组：不要启动手势鼠标，直接用真实鼠标操作任务页。"
    Start-Process (Join-Path $root "apps\browser_task.html")
    Write-Host "任务页已打开：条件选“鼠标（真实鼠标基线）”，第 1-10 次。"
    Write-Host "完成后点“下载 CSV”，把文件放到 runs\eval\e2e\。"
}
