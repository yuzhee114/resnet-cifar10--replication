# ResNet-56 depth experiment — 3 seeds on the group trainer.
#
# Mirrors the artefact layout used by the ResNet-20 run in this repository:
#
#   <ExpDir>/seed<S>/config.json           resolved configuration
#   <ExpDir>/seed<S>/epoch_metrics.csv     one row per epoch
#   <ExpDir>/seed<S>/final_evaluation.txt  tail of the console log (test set)
#   <ExpDir>/seed<S>/run_metrics.csv       one row per finished run
#   <ExpDir>/seed<S>/status.log            wall-clock start/finish
#
# The trainer expects ./data next to its working directory, so a directory
# junction to the shared CIFAR-10 copy is created inside every seed folder and
# removed again when the run is packaged.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts/run_resnet56_seeds.ps1 -Seeds 0
#   powershell -ExecutionPolicy Bypass -File scripts/run_resnet56_seeds.ps1 -Seeds 1,2
param(
    # comma separated, because "powershell -File script.ps1 -Seeds 1,2" hands
    # the whole "1,2" over as a single string anyway
    [string]$Seeds = "0,1,2",
    [string]$ExpDir = "王梓嫣2260031827progress/2026-11-14-resnet56-a",
    [string]$CodeDir = "work",
    [int]$Epochs = 164,
    [string]$Milestones = "82,123",
    # DataLoader worker processes need named pipes, which some sandboxes refuse;
    # 0 keeps everything in the main process and is what the ResNet-20 artefacts
    # in this repository were produced with.
    [int]$Workers = 0,
    [string]$Python = ".venv\Scripts\python.exe"
)

$seedList = @($Seeds -split '[,;\s]+' | Where-Object { $_ -ne '' } | ForEach-Object { [int]$_ })

$ErrorActionPreference = "Stop"
$root = (Get-Location).Path
$code = Join-Path $root $CodeDir
$exp = Join-Path $root $ExpDir
$data = Join-Path $code "data"

if (-not (Test-Path (Join-Path $data "cifar-10-batches-py"))) {
    throw "CIFAR-10 not found at $data - run the download step first"
}

foreach ($seed in $seedList) {
    $dir = Join-Path $exp "seed$seed"
    New-Item -ItemType Directory -Force -Path $dir | Out-Null

    # one row per epoch is already a complete run -> skip
    $csv = Join-Path $dir "epoch_metrics.csv"
    if (Test-Path $csv) {
        $done = (Get-Content $csv | Measure-Object -Line).Lines - 1
        if ($done -ge $Epochs) {
            Write-Host "[skip] seed=$seed already has $done epochs" -ForegroundColor Yellow
            continue
        }
    }

    # trainer.py hardcodes root='./data', so give the seed folder its own view
    $link = Join-Path $dir "data"
    if (-not (Test-Path $link)) {
        cmd /c mklink /J "$link" "$data" | Out-Null
    }

    $stamp = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss") + " CST"
    Add-Content -Path (Join-Path $dir "status.log") -Value "$stamp Starting seed $seed"

    $console = Join-Path $code "logs\resnet56_seed$seed.console.log"
    New-Item -ItemType Directory -Force -Path (Split-Path $console) | Out-Null

    Write-Host "[run ] seed=$seed epochs=$Epochs" -ForegroundColor Cyan
    Push-Location $dir
    try {
        & (Join-Path $root $Python) -u (Join-Path $code "trainer.py") `
            --arch=resnet56 `
            --epochs=$Epochs `
            --lr-milestones=$Milestones `
            --warmup-iters=0 `
            --seed=$seed `
            --val-split=5000 `
            --batch-size=128 `
            -j $Workers `
            --save-dir=checkpoints `
            --log-csv=epoch_metrics.csv `
            --config-out=config.json `
            --run-csv=run_metrics.csv 2>&1 | Tee-Object -FilePath $console
        $code_ = $LASTEXITCODE
    }
    finally {
        Pop-Location
    }

    if ($code_ -ne 0) {
        $stamp = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss") + " CST"
        Add-Content -Path (Join-Path $dir "status.log") -Value "$stamp FAILED seed $seed (exit $code_)"
        throw "seed $seed exited with $code_"
    }

    $stamp = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss") + " CST"
    Add-Content -Path (Join-Path $dir "status.log") -Value "$stamp Finished seed $seed"

    # keep only the final-evaluation tail, as in the ResNet-20 artefacts
    & (Join-Path $root $Python) (Join-Path $code "scripts\extract_final_eval.py") `
        $console (Join-Path $dir "final_evaluation.txt")
}

Write-Host "done: $($Seeds -join ', ')" -ForegroundColor Green
