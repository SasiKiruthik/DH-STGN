# One-shot fresh replication. All child processes run synchronously.
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
$logs = (New-Item -ItemType Directory -Path artifacts\results\task15c\production).FullName
function Write-Stage($message) {
    Add-Content "$logs\status.log" "$(Get-Date -Format o) $message"
}
function Invoke-Stage($name, $arguments) {
    Write-Stage "Starting $name"
    $p = Start-Process -FilePath $python -ArgumentList "-X utf8 -u -B -m $arguments" -PassThru -Wait -WindowStyle Hidden -RedirectStandardOutput "$logs\$name.out" -RedirectStandardError "$logs\$name.err"
    if ($p.ExitCode -ne 0) { throw "$name failed with exit $($p.ExitCode)" }
    Write-Stage "Passed $name"
}
try {
    foreach ($seed in 123,2026) {
        if (Test-Path "artifacts\checkpoints\production\seed$seed") { throw "Existing seed$seed" }
    }
    Invoke-Stage preflight 'scripts.audit15c'
    Invoke-Stage tests "pytest -q tests --tb=short -p no:cacheprovider --basetemp=$logs\pytest"
    foreach ($seed in 123,2026) {
        nvidia-smi *> "$logs\gpu$seed.txt"
        if ($LASTEXITCODE -ne 0) { throw 'GPU query failed' }
        if (Get-Process -Name python,pythonw -ErrorAction SilentlyContinue) { throw 'Other Python process detected' }
        Invoke-Stage "train$seed" "scripts.train_dhstgn --run seed$seed --seed $seed --epochs 50 --prime --batch-size 1 --checkpoint-every 10"
        Invoke-Stage "audit$seed" "scripts.audit15c $seed"
    }
    Write-Stage 'Both runs audited'
} catch {
    Write-Stage "STOP $_"
    exit 1
}
