# Nsight Systems timeline (CUDA API + NVTX ranges) of one experiment run. No admin rights needed.
#   .\scripts\profile_nsys.ps1 experiments\smoke.json
# Writes results\scratch\nsys_<name>_<timestamp>\{profile.nsys-rep, stats.txt, run\...}
# Commit stats.txt / screenshots, not the .nsys-rep (git-ignored).
param([Parameter(Mandatory = $true)][string]$Experiment)

$lenia = if ($env:LENIA) { $env:LENIA } else { Join-Path $PSScriptRoot "..\build\win-release\lenia.exe" }
$nsys = (Get-Command nsys -ErrorAction SilentlyContinue).Source
if (-not $nsys) {
    $nsys = Get-ChildItem "C:\Program Files\NVIDIA Corporation\Nsight Systems*\target-windows-x64\nsys.exe" -ErrorAction SilentlyContinue |
        Sort-Object FullName | Select-Object -Last 1 -ExpandProperty FullName
}
if (-not $nsys) { Write-Error "nsys not found (install Nsight Systems or add it to PATH)"; exit 2 }

$name = [IO.Path]::GetFileNameWithoutExtension($Experiment)
$stamp = (Get-Date).ToString("yyyyMMdd-HHmmss", [Globalization.CultureInfo]::InvariantCulture)  # Gregorian in any locale
$out = "results\scratch\nsys_${name}_$stamp"
New-Item -ItemType Directory -Force $out | Out-Null
# (osrt tracing is Linux-only)
& $nsys profile --trace=cuda,nvtx --sample=none --force-overwrite=true -o "$out\profile" $lenia run $Experiment --out "$out\run"
if (-not (Test-Path "$out\profile.nsys-rep")) { Write-Error "nsys profile failed"; exit 1 }
& $nsys stats --report nvtx_sum,cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum "$out\profile.nsys-rep" | Tee-Object "$out\stats.txt"
Write-Host "timeline: $out\profile.nsys-rep (open in Nsight Systems), summary: $out\stats.txt"
