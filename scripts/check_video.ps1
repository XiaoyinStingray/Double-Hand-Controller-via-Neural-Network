# Check that an mp4 finished writing and can be decoded.
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\check_video.ps1 -Path demo_full_single.mp4

param(
    [Parameter(Mandatory = $true)]
    [string]$Path
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not (Test-Path $Path)) { throw "找不到文件：$Path" }

$ffprobe = Get-ChildItem "tools\ffmpeg" -Recurse -Filter ffprobe.exe |
    Select-Object -First 1
$ffmpeg = Get-ChildItem "tools\ffmpeg" -Recurse -Filter ffmpeg.exe |
    Select-Object -First 1
if (-not $ffprobe -or -not $ffmpeg) { throw "找不到 tools\ffmpeg 下的 ffprobe/ffmpeg" }

Write-Host "文件：$Path"
& $ffprobe.FullName -v error -show_entries format=duration,size -of default=nw=1 $Path
Write-Host "解码检查（无输出即正常）..."
& $ffmpeg.FullName -v error -i $Path -f null -
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK：文件完整，可以播放。"
} else {
    Write-Host "文件可能损坏；建议重新录制。"
}
