# Nsight Compute kernel report for one experiment run (use a SMALL experiment, e.g. smoke.json).
#   .\scripts\profile_ncu.ps1 experiments\smoke.json [-Kernel conv] [-Count 3] [-Set full]
# Needs GPU performance-counter access (Windows: run as admin, or enable "Allow access to the
# GPU performance counters to all users" in the NVIDIA Control Panel > Developer).
param([Parameter(Mandatory = $true)][string]$Experiment, [string]$Kernel = "conv", [int]$Count = 3,
      [string]$Set = "full")

$lenia = if ($env:LENIA) { $env:LENIA } else { Join-Path $PSScriptRoot "..\build\win-release\lenia.exe" }
$ncu = (Get-Command ncu -ErrorAction SilentlyContinue).Source
if (-not $ncu) {
    $ncu = Get-ChildItem "C:\Program Files\NVIDIA Corporation\Nsight Compute*\ncu.bat" -ErrorAction SilentlyContinue |
        Sort-Object FullName | Select-Object -Last 1 -ExpandProperty FullName
}
if (-not $ncu) { Write-Error "ncu not found (install Nsight Compute or add it to PATH)"; exit 2 }

$name = [IO.Path]::GetFileNameWithoutExtension($Experiment)
$stamp = (Get-Date).ToString("yyyyMMdd-HHmmss", [Globalization.CultureInfo]::InvariantCulture)  # Gregorian in any locale
$out = "results\scratch\ncu_${name}_$stamp"
New-Item -ItemType Directory -Force $out | Out-Null
$log = & $ncu --set $Set --import-source yes --kernel-name "regex:$Kernel" --launch-count $Count --nvtx `
    --force-overwrite -o "$out\report" $lenia run $Experiment --out "$out\run" 2>&1
$log | Tee-Object "$out\ncu_log.txt"
if ($log -match "ERR_NVGPUCTRPERM") {
    Write-Host "`nERR_NVGPUCTRPERM: no access to GPU performance counters." -ForegroundColor Yellow
    Write-Host "Fix: run this shell as Administrator, or NVIDIA Control Panel > Desktop > Enable Developer Settings >"
    Write-Host "     Developer > Manage GPU Performance Counters > 'Allow access to all users'."
    Write-Host "Fallback evidence without counters: scripts\profile_nsys.ps1"
    exit 3
}
if (Test-Path "$out\report.ncu-rep") {
    & $ncu --import "$out\report.ncu-rep" --page details --print-summary per-kernel | Tee-Object "$out\summary.txt"
    Write-Host "report: $out\report.ncu-rep (open in Nsight Compute), summary: $out\summary.txt"
}
