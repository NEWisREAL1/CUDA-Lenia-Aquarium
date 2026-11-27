# Run several experiment files in order (from the repo root).
#   .\scripts\bench_all.ps1 experiments\baseline_verify.json experiments\baseline_sweep.json
# Binary: $env:LENIA, else build\win-release\lenia.exe.
param([Parameter(Mandatory = $true, ValueFromRemainingArguments = $true)][string[]]$Experiments)

$lenia = if ($env:LENIA) { $env:LENIA } else { Join-Path $PSScriptRoot "..\build\win-release\lenia.exe" }
if (-not (Test-Path $lenia)) { Write-Error "lenia binary not found: $lenia (build first or set `$env:LENIA)"; exit 2 }

$failed = @()
foreach ($e in $Experiments) {
    Write-Host "=== $e" -ForegroundColor Cyan
    & $lenia run $e
    if ($LASTEXITCODE -ne 0) { $failed += "$e (exit $LASTEXITCODE)" }
}
if ($failed.Count -gt 0) { Write-Host "FAILED:`n  $($failed -join "`n  ")" -ForegroundColor Red; exit 1 }
Write-Host "all experiments finished OK"
