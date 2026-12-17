$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:PYTHONIOENCODING = 'utf-8'
$root = 'outputs/colorization_weighted_l1'
function Status([string]$message) {
    $line = '{0:yyyy-MM-dd HH:mm:ss} {1}' -f (Get-Date), $message
    Add-Content -LiteralPath "$root/status.txt" -Value $line -Encoding utf8
    Write-Output $line
}
function Run-CLI {
    & '.\.venv\Scripts\python.exe' -u -m src.cli @args
    if ($LASTEXITCODE -ne 0) { throw "Colorization CLI failed with exit code $LASTEXITCODE" }
}
try {
    foreach ($trial in @(@{name='scratch'; config='scratch'}, @{name='efficientnet'; config='transfer'})) {
        $name = "$($trial.name)_weighted_l1"
        $config = "configs/color_$($trial.config).yaml"
        Status "Training $name from Milestone 1 encoder"
        Run-CLI train --config $config device=cuda "paths.output_dir=$root" "run_name=$name" train.color_weighted_l1=true train.progress=false train.upload_checkpoint=false
        $run = Get-ChildItem -LiteralPath $root -Directory -Filter "${name}_2*" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
        $checkpoint = Join-Path $run.FullName 'best.pt'
        Status "Evaluating $name on validation"
        Run-CLI evaluate --config $config --ckpt $checkpoint --split val device=cuda "paths.output_dir=$root" "run_name=$name" train.progress=false tracker.name=local
        Status "Finished $name"
    }
    Status 'Completed both GPU runs and validation evaluations'
} catch {
    Status $_.Exception.Message
    exit 1
}
