# Run once after training or wait for an existing launcher process.
param([int]$TrainerId = 0)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
if ($TrainerId -gt 0) {
    $trainer = Get-Process -Id $TrainerId -ErrorAction SilentlyContinue
    if ($trainer) { $trainer.WaitForExit() }
}
$root = 'artifacts/results/task15f'
foreach ($variant in 'A1','A3','A8','A9','A10') {
    foreach ($seed in 42,123,2026) {
        if (!(Test-Path -LiteralPath "$root/$variant/$seed/complete.json")) {
            throw "Incomplete training for $variant seed $seed"
        }
    }
}
foreach ($module in 'scripts.evaluate15f','scripts.report15f') {
    & .\.venv\Scripts\python.exe -X utf8 -u -B -m $module
    if ($LASTEXITCODE -ne 0) { throw "Failed $module with code $LASTEXITCODE" }
}
