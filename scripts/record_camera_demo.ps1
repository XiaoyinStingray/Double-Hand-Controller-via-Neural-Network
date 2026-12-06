# Record the camera + demo overlay only (no desktop). Press q in the preview window to stop.
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\record_camera_demo.ps1 -Mode hockey
#   powershell -ExecutionPolicy Bypass -File scripts\record_camera_demo.ps1 -Mode mouse
#   powershell -ExecutionPolicy Bypass -File scripts\record_camera_demo.ps1 -Mode two-hand-mouse

param(
    [ValidateSet("mouse", "two-hand-mouse", "hockey", "3d", "fruit")]
    [string]$Mode = "hockey",
    [string]$Out = "",
    [string]$Calibration = "configs\calibration.json"
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if (-not $Out) { $Out = "demo_cam_$Mode.mp4" }

$py = "python"
if ($env:CONDA_PREFIX -and (Test-Path (Join-Path $env:CONDA_PREFIX "python.exe"))) {
    $py = Join-Path $env:CONDA_PREFIX "python.exe"
}

$args = @("scripts\v1v2_live.py", "--record", $Out)
switch ($Mode) {
    "mouse" {
        $args += @("--mouse")
        if (Test-Path $Calibration) { $args += @("--calibration", $Calibration) }
    }
    "two-hand-mouse" {
        $args += @("--mouse", "--two-hand-mouse")
        if (Test-Path $Calibration) { $args += @("--calibration", $Calibration) }
    }
    default {
        $args += @("--demo", $Mode)
    }
}

Write-Host "录制相机叠加层：$Out"
Write-Host "预览窗口里按 q 停止。"
& $py @args
Write-Host "已保存 $Out"
