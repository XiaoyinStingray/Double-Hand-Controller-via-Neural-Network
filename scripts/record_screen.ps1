# Record the whole desktop with the bundled ffmpeg. Press q in the console to stop.
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\record_screen.ps1 -Out demo_screen.mp4
#   powershell -ExecutionPolicy Bypass -File scripts\record_screen.ps1 -Out demo_screen.mp4 -Duration 120

param(
    [string]$Out = "demo_screen.mp4",
    [int]$Fps = 30,
    [int]$Duration = 0,
    [int]$Countdown = 3
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$ffmpeg = Get-ChildItem "tools\ffmpeg" -Recurse -Filter ffmpeg.exe -ErrorAction SilentlyContinue |
    Select-Object -First 1
if (-not $ffmpeg) {
    throw "找不到 tools\ffmpeg\...\ffmpeg.exe；请确认 ffmpeg 已放在 tools\ffmpeg\ 下。"
}

Write-Host "窗口建议：浏览器全屏，摄像头预览放在右下角，不要把终端录进去。"
for ($i = $Countdown; $i -gt 0; $i--) {
    Write-Host "  $i..."
    Start-Sleep -Seconds 1
}
Write-Host "开始录制：$Out"
Write-Host "提前停止：切回这个窗口按 q，等出现“已保存”再关窗口。"
Write-Host "不要直接关闭终端或 Ctrl+C，否则 mp4 可能没有写完。"

$args = @(
    "-y",
    "-f", "gdigrab",
    "-framerate", "$Fps",
    "-i", "desktop",
    "-c:v", "libx264",
    "-preset", "ultrafast",
    "-crf", "20",
    "-pix_fmt", "yuv420p"
)
if ($Duration -gt 0) { $args += @("-t", "$Duration") }
$args += $Out

& $ffmpeg.FullName @args
Write-Host "已保存 $Out"
