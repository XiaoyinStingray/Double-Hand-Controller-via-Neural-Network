# Light edit: crop out the terminal/IDE, keep browser + camera or the game window.
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\edit_demo.ps1 -Mode single
#   powershell -ExecutionPolicy Bypass -File scripts\edit_demo.ps1 -Mode hockey

param(
    [ValidateSet("single", "twohand", "twohandfull", "hockey", "3d", "fruit")]
    [string]$Mode = "single",
    [string]$Out = ""
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$ffmpeg = Get-ChildItem "tools\ffmpeg" -Recurse -Filter ffmpeg.exe |
    Select-Object -First 1
if (-not $ffmpeg) { throw "找不到 tools\ffmpeg 下的 ffmpeg.exe" }

if (-not $Out) { $Out = "demo_edit_$Mode.mp4" }

switch ($Mode) {
    "single" {
        $inputFile = "demo_full_single_v2.mp4"
        $filter = "[0:v]crop=1660:1560:900:0,scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=0xf4efe5[bg];" +
                  "[0:v]crop=430:330:0:0,scale=480:-1[cam];[bg][cam]overlay=20:20[v]"
        $extra = @("-ss", "15", "-t", "75")
    }
    "twohand" {
        $inputFile = "demo_full_twohand_v2.mp4"
        $filter = "[0:v]crop=1640:1120:300:60,scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=0xf4efe5[bg];" +
                  "[0:v]crop=620:300:1940:0,scale=480:-1[cam];[bg][cam]overlay=W-w-20:20[v]"
        $extra = @("-ss", "10", "-t", "75")
    }
    "twohandfull" {
        # Keep the whole browser frame; enlarge the camera inset so the hands
        # are clearly visible without re-recording.
        $inputFile = "demo_full_twohand_v2.mp4"
        $filter = "[0:v]scale=1920:1080:force_original_aspect_ratio=decrease," +
                  "pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=0xf4efe5[bg];" +
                  "[0:v]crop=620:300:1940:0,scale=700:-2[cam];" +
                  "[bg][cam]overlay=W-w-20:20[v]"
        $extra = @("-ss", "10", "-t", "70")
    }
    default {
        $inputFile = "demo_full_$Mode.mp4"
        $filter = "crop=975:755:0:0,scale=1280:-2"
        $extra = @()
    }
}

if (-not (Test-Path $inputFile)) { throw "找不到输入视频：$inputFile" }

$args = @("-y", "-v", "warning") + $extra + @(
    "-i", $inputFile,
    "-filter_complex", $filter,
    "-map", "[v]",
    "-c:v", "libx264", "-crf", "20", "-preset", "veryfast",
    "-pix_fmt", "yuv420p", "-movflags", "+faststart",
    "-an", $Out
)
if ($Mode -eq "single" -or $Mode -eq "twohand" -or $Mode -eq "twohandfull") {
    # filter_complex is used; -filter_complex is already in $args
} else {
    # replace the graph form with a simple -vf for game clips
    $args = @("-y", "-v", "warning") + $extra + @(
        "-i", $inputFile, "-vf", $filter,
        "-c:v", "libx264", "-crf", "20", "-preset", "veryfast",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-an", $Out
    )
}

Write-Host "编辑：$inputFile -> $Out"
& $ffmpeg.FullName @args
if ($LASTEXITCODE -ne 0) { throw "ffmpeg 失败" }
Write-Host "完成：$Out"
