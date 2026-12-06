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

$py = "python"
if ($env:CONDA_PREFIX -and (Test-Path (Join-Path $env:CONDA_PREFIX "python.exe"))) {
    $py = Join-Path $env:CONDA_PREFIX "python.exe"
}

if ($Mode -eq "calibrate") {
    & $py scripts\calibrate.py --monitor $Monitor
    exit $LASTEXITCODE
}

if ($Mode -eq "hand") {
    if (-not (Test-Path "configs\calibration.json")) {
        Write-Host "没有校准文件，先运行 5 点校准..."
        & $py scripts\calibrate.py --monitor $Monitor
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    Write-Host "启动手势鼠标窗口。看到摄像头后，用食指移动光标、捏合点击。"
    $cmd = "Set-Location '$root'; & '$py' scripts\v1v2_live.py --mouse --calibration configs\calibration.json --click-sensitivity easy --preview-scale 0.62"
    Start-Process powershell -ArgumentList @("-NoExit", "-Command", $cmd)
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
