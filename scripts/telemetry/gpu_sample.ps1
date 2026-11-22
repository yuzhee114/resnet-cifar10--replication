# Append one GPU sample line every -IntervalSec seconds.
#
#   powershell -ExecutionPolicy Bypass -File scripts/gpu_sample.ps1
#
# Written as a PowerShell loop because the sandbox blocks a Python process from
# capturing another program's piped stdout, which made monitor.py stall after a
# handful of samples. nvidia-smi is called directly here, so no pipe is needed.
param(
    [string]$Out = "王梓嫣2260031827progress\2026-11-14-resnet56-a\results\gpu_samples.csv",
    [int]$IntervalSec = 30
)

$ErrorActionPreference = "Continue"

if (-not (Test-Path $Out)) {
    New-Item -ItemType Directory -Force -Path (Split-Path $Out) | Out-Null
    Add-Content -Path $Out -Value "timestamp,sm_clock_mhz,util_pct,power_w,temp_c,mem_used_mb"
}

while ($true) {
    $vals = nvidia-smi --query-gpu=clocks.sm,utilization.gpu,power.draw,temperature.gpu,memory.used --format=csv,noheader,nounits 2>$null
    $stamp = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    if ($vals) {
        Add-Content -Path $Out -Value "$stamp,$($vals.Trim())"
    }
    Start-Sleep -Seconds $IntervalSec
}
