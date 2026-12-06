# One command: start hand mouse + open browser + record the whole desktop
# (screen and camera preview together) for a fixed duration.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\record_demo_full.ps1 -Mode single
#   powershell -ExecutionPolicy Bypass -File scripts\record_demo_full.ps1 -Mode twohand
#   powershell -ExecutionPolicy Bypass -File scripts\record_demo_full.ps1 -Mode hockey -Seconds 90
#
# After the countdown, minimize this terminal. The camera preview window must
# stay visible in a corner; it is part of the recording.

param(
    [ValidateSet("single", "twohand", "hockey", "3d", "fruit")]
    [string]$Mode = "single",
    [int]$Seconds = 120,
    [string]$Out = "",
    [string]$Url = "https://zh.wikipedia.org/wiki/中国科学技术大学",
    [string]$Calibration = "configs\calibration.json"
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if (-not $Out) { $Out = "demo_full_$Mode.mp4" }

$py = "python"
if ($env:CONDA_PREFIX -and (Test-Path (Join-Path $env:CONDA_PREFIX "python.exe"))) {
    $py = Join-Path $env:CONDA_PREFIX "python.exe"
}

if ($Mode -ne "hockey" -and $Mode -ne "3d" -and $Mode -ne "fruit") {
    if (-not (Test-Path $Calibration)) {
        Write-Host "没有校准文件，先做 5 点校准..."
        & $py scripts\calibrate.py --monitor 1
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}

$mouseArgs = ""
switch ($Mode) {
    "single" {
        $mouseArgs = "--mouse --calibration $Calibration --click-sensitivity easy --preview-scale 0.62"
    }
    "twohand" {
        $mouseArgs = "--mouse --two-hand-mouse --calibration $Calibration --click-sensitivity easy --preview-scale 0.90"
    }
    default {
        $mouseArgs = "--demo $Mode --preview-scale 1.5"
    }
}

Write-Host "启动手势程序（模式：$Mode）..."
$cmd = "Set-Location '$root'; & '$py' scripts\v1v2_live.py $mouseArgs"
Start-Process powershell -ArgumentList @("-NoExit", "-Command", $cmd)

if ($Mode -eq "single" -or $Mode -eq "twohand") {
    Start-Sleep -Seconds 3
    Write-Host "打开真实浏览器：$Url"
    Start-Process $Url
}

Write-Host ""
Write-Host "请把浏览器放到全屏，把摄像头预览窗口放到右下角。"
if ($Mode -eq "twohand") {
    Write-Host "双手模式：坐远一点，确认两只手都在摄像头画面里，别只露半只手。"
}
Write-Host "倒数 5 秒后开始录制 ${Seconds}s；录制期间请最小化本终端（Win+下）。"
for ($i = 5; $i -gt 0; $i--) {
    Write-Host "  $i..."
    Start-Sleep -Seconds 1
}
Write-Host "开始录制：$Out"
Write-Host "需要提前停止：Alt+Tab 回这个终端，按 q，等出现“录制完成”再关窗口。"
Write-Host "不要直接关终端或 Ctrl+C，否则 mp4 可能损坏。"
& powershell -ExecutionPolicy Bypass -File scripts\record_screen.ps1 `
    -Out $Out -Duration $Seconds -Countdown 0
Write-Host "录制完成：$Out"
Write-Host "手势程序窗口还开着；不需要时在摄像头窗口按 q 关闭。"
