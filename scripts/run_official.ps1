<#
Official benchmark run for the report: build + test, then every experiment, profile and render the
report needs, collected into ONE folder plus ONE zip to send back for analysis.
(Bash version: scripts/run_official.sh.) Plan and report mapping: docs/benchmark_plan.md.

Run from anywhere (the script cd's to the repo root). Works in Windows PowerShell 5.1 and pwsh 7:

  powershell -ExecutionPolicy Bypass -File scripts\run_official.ps1 -Clean              # everything, clean slate
  powershell -ExecutionPolicy Bypass -File scripts\run_official.ps1 -DryRun             # print the plan only
  powershell -ExecutionPolicy Bypass -File scripts\run_official.ps1 -Phases verify,headline
  powershell -ExecutionPolicy Bypass -File scripts\run_official.ps1 -Resume results\official\<machine>\<stamp>

Phases (in order): build, verify, headline, render, profile, ablation   (= "all", the default)
                   extra (not in "all"): baseline_sweep (subset of all_defaults), crosscheck_chakazul
  build     configure + build Release (finds MSVC itself via vswhere if not in a dev prompt), ctest
  verify    baseline_verify, tolerance_calibration, fft_accuracy, precision_accuracy
  headline  all_defaults (cpu_ref + every GPU impl, 128^2..4096^2)  <- longest, CPU-bound
  render    demo_render, render_gallery (PNG/GIF/dumps for the report and the demo)
  profile   nsys timeline + ncu --set full of the conv kernels for every implementation
  ablation  all_combined, resident, coalesced, tiled, zeroskip, fft, precision, block_sweep

Before running: commit + push, pull on the lab machine, close other GPU apps, AC power and the
"High performance" power plan. Expect roughly 1.5-3 h for everything. -Resume <dir> skips
experiments already finished in that folder (e.g. after the lab session was cut short).
-Clean moves this machine's previous runs and zips to results\scratch\old_runs\<time>\ (git-ignored)
and deletes build\win-release so the binary is rebuilt from scratch.
ncu needs GPU counter access: run as Administrator (or enable it for all users in the NVIDIA
Control Panel > Developer > Manage GPU Performance Counters).

Output: results\official\<machine>\<stamp>\{env,runs,profile}\ + SUMMARY.md + run_official.log,
and results\scratch\official_<machine>_<stamp>.zip (no .nsys-rep/.ncu-rep/.sqlite) to send back.
#>
param(
    [string]$Machine = "",      # label for results\official\<machine>; default lab-<gpu name>
    [string]$Phases = "all",    # comma-separated list, see above
    [string]$Resume = "",       # existing output folder to continue
    [string]$Lenia = "",        # lenia.exe to use (default: the one this script builds)
    [switch]$SkipBuild,
    [switch]$DryRun,
    [switch]$NoZip,
    [switch]$Clean              # move this machine's old runs/zips to results\scratch\old_runs\, delete build\win-release
)
if ($Clean -and $Resume) { Write-Error "-Clean and -Resume cannot be combined"; exit 2 }

$ErrorActionPreference = "Continue"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot
$Inv = [Globalization.CultureInfo]::InvariantCulture
$StartTime = Get-Date

# ------------------------------------------------------------------------------------------------
# Phases and what runs in each
# ------------------------------------------------------------------------------------------------
$AllPhases = @("build", "verify", "headline", "render", "profile", "ablation")
$KnownPhases = $AllPhases + @("extra")
$PhaseExperiments = @{
    "verify"   = @("baseline_verify", "tolerance_calibration", "fft_accuracy", "precision_accuracy")
    "headline" = @("all_defaults")
    "render"   = @("demo_render", "render_gallery")
    "ablation" = @("all_combined", "resident", "coalesced", "tiled", "zeroskip", "fft", "precision", "block_sweep")
    "extra"    = @("baseline_sweep", "crosscheck_chakazul")
}
# Nsight targets. ncu profiles the first <Count> matching launches inside the NVTX "conv" range
# (init work such as the FFT kernel bake is excluded) = one step's conv kernels; the first step is
# the warm-up step, same work. Base "demangled" matches template arguments.
$ProfileTargets = @(
    @{ Tag = "naive";     Exp = "profile_naive";     Kernel = "conv_naive";                 Count = 15; Base = "function" },
    @{ Tag = "resident";  Exp = "profile_resident";  Kernel = "conv_naive";                 Count = 15; Base = "function" },
    @{ Tag = "coalesced"; Exp = "profile_coalesced"; Kernel = "conv_soa|pack_halo_soa";     Count = 16; Base = "function" },
    @{ Tag = "tiled";     Exp = "profile_tiled";     Kernel = "conv_tiled";                 Count = 3;  Base = "function" },
    @{ Tag = "zeroskip";  Exp = "profile_zeroskip";  Kernel = "conv_zeroskip";              Count = 15; Base = "function" },
    # one step = R2C (2 kernels) + spectral_mul + C2R (2 kernels); 10 = two steps
    @{ Tag = "fft";       Exp = "profile_fft";       Kernel = "fft|spectral_mul";           Count = 10; Base = "function" },
    @{ Tag = "fp32";      Exp = "profile_precision"; Kernel = "conv_pair_fp32";             Count = 15; Base = "function" },
    @{ Tag = "fp16";      Exp = "profile_precision"; Kernel = "conv_pair_lowp<__half2";     Count = 15; Base = "demangled" },
    @{ Tag = "fp8";       Exp = "profile_precision"; Kernel = "conv_pair_lowp<__nv_fp8x2";  Count = 15; Base = "demangled" },
    @{ Tag = "fp4";       Exp = "profile_precision"; Kernel = "conv_pair_lowp<__nv_fp4x2";  Count = 15; Base = "demangled" },
    # gpu_all: the custom kernels of each variant (its cuFFT kernels are in the nsys timeline)
    @{ Tag = "all_fft32";     Exp = "profile_all"; Kernel = "all_spectral_mul<float2";  Count = 2; Base = "demangled" },
    @{ Tag = "all_fft16";     Exp = "profile_all"; Kernel = "all_spectral_mul<__half2"; Count = 2; Base = "demangled" },
    @{ Tag = "all_spatial32"; Exp = "profile_all"; Kernel = "all_conv_spatial_fp32";   Count = 3; Base = "function" },
    @{ Tag = "all_spatial16"; Exp = "profile_all"; Kernel = "all_conv_spatial_fp16";   Count = 3; Base = "function" }
)
$RequiredImpls = @("cpu_ref", "gpu_naive", "gpu_resident", "gpu_coalesced", "gpu_tiled", "gpu_zeroskip",
                   "gpu_fft", "gpu_fp32", "gpu_fp16", "gpu_fp8", "gpu_fp4", "gpu_all")

$Selected = @()
foreach ($p in ($Phases -split "[,;\s]+")) {
    if (-not $p) { continue }
    $p = $p.ToLower()
    if ($p -eq "all") { $Selected += $AllPhases; continue }
    if ($KnownPhases -notcontains $p) { Write-Error "unknown phase '$p' (known: all, $($KnownPhases -join ', '))"; exit 2 }
    $Selected += $p
}
if ($SkipBuild) { $Selected = @($Selected | Where-Object { $_ -ne "build" }) }
$Selected = @($KnownPhases | Where-Object { $Selected -contains $_ })  # canonical order, no duplicates

# ------------------------------------------------------------------------------------------------
# Output folder, logging, result table
# ------------------------------------------------------------------------------------------------
function Get-GpuName {
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { return "" }
    $n = & nvidia-smi --query-gpu=name --format=csv,noheader 2>$null | Select-Object -First 1
    if ($n) { return "$n".Trim() } else { return "" }
}
$GpuName = Get-GpuName

if ($Resume) {
    if (-not (Test-Path $Resume)) { Write-Error "resume folder not found: $Resume"; exit 2 }
    $Root = (Resolve-Path $Resume).Path
    $Stamp = Split-Path $Root -Leaf
    if (-not $Machine) { $Machine = Split-Path (Split-Path $Root -Parent) -Leaf }
} else {
    if (-not $Machine) {
        $slug = (($GpuName.ToLower() -replace "nvidia|geforce|laptop gpu", "") -replace "[^a-z0-9]+", "-").Trim("-")
        if (-not $slug) { $slug = "unknown-gpu" }
        $Machine = "lab-$slug"
    }
    $Stamp = (Get-Date).ToString("yyyyMMdd-HHmmss", $Inv)
    $Root = Join-Path $RepoRoot "results\official\$Machine\$Stamp"
}

# -Clean: set old results aside (never deletes data) and force a from-scratch build.
$CleanNote = ""
if ($Clean) {
    $old = Join-Path $RepoRoot "results\scratch\old_runs\$Stamp"
    $prev = Join-Path $RepoRoot "results\official\$Machine"
    $zips = @(Get-ChildItem (Join-Path $RepoRoot "results\scratch\official_${Machine}_*") -ErrorAction SilentlyContinue)
    if ((Test-Path $prev) -or $zips.Count -gt 0) {
        if ($DryRun) { $CleanNote = "would move results\official\$Machine and old zips to results\scratch\old_runs\$Stamp" }
        else {
            New-Item -ItemType Directory -Force $old | Out-Null
            try {
                if (Test-Path $prev) { Move-Item $prev $old -ErrorAction Stop }
                foreach ($z in $zips) { Move-Item $z.FullName $old -ErrorAction Stop }
            } catch { Write-Error "-Clean: cannot move old results ($_). Close programs using them and retry."; exit 1 }
            $CleanNote = "moved previous runs/zips of $Machine to results\scratch\old_runs\$Stamp"
        }
    }
    $bdir = Join-Path $RepoRoot "build\win-release"
    if ($Selected -contains "build" -and (Test-Path $bdir)) {
        if ($DryRun) { $CleanNote += "; would delete build\win-release" }
        else {
            try { Remove-Item -Recurse -Force $bdir -ErrorAction Stop } catch { Write-Error "-Clean: cannot delete build\win-release ($_)"; exit 1 }
            $CleanNote += "; deleted build\win-release (fresh build)"
        }
    }
}
foreach ($d in @($Root, "$Root\env", "$Root\runs", "$Root\profile")) { New-Item -ItemType Directory -Force $d | Out-Null }
$LogFile = Join-Path $Root "run_official.log"
$Results = New-Object System.Collections.ArrayList

function Log([string]$msg, [string]$color = "Gray") {
    $line = "[{0}] {1}" -f (Get-Date).ToString("HH:mm:ss", $Inv), $msg
    Write-Host $line -ForegroundColor $color
    Add-Content -Path $LogFile -Value $line -Encoding UTF8
}
function Add-Result([string]$phase, [string]$step, [string]$status, $code, [double]$secs, [string]$path, [string]$note = "") {
    [void]$Results.Add([pscustomobject]@{ Phase = $phase; Step = $step; Status = $status; Exit = $code;
        Minutes = [math]::Round($secs / 60.0, 1); Path = $path; Note = $note })
    $c = "Green"; if ($status -notmatch "^(OK|SKIPPED|DRYRUN)") { $c = "Yellow" }
    Log ("  -> {0} {1}: {2} (exit {3}, {4:N1} min) {5}" -f $phase, $step, $status, $code, ($secs / 60.0), $note) $c
    Write-Summary
}
function Rel([string]$p) { if ($p.StartsWith($RepoRoot)) { return $p.Substring($RepoRoot.Length + 1) } return $p }

$ZipPath = Join-Path $RepoRoot "results\scratch\official_${Machine}_$Stamp.zip"
function Write-Summary {
    $elapsed = ((Get-Date) - $StartTime).TotalMinutes
    $lines = @("# Official run summary", "",
        "- machine label: ``$Machine``", "- GPU: $GpuName", "- started: $($StartTime.ToString('yyyy-MM-dd HH:mm:ss', $Inv)), elapsed: $([math]::Round($elapsed, 1)) min",
        "- git: $script:GitHead $script:GitDirtyNote", "- lenia: ``$(Rel $script:LeniaExe)``", "- phases: $($Selected -join ', ')", "",
        "| Phase | Step | Status | Exit | Minutes | Output | Note |", "|---|---|---|---|---|---|---|")
    foreach ($r in $Results) { $lines += "| $($r.Phase) | $($r.Step) | $($r.Status) | $($r.Exit) | $($r.Minutes) | ``$(Rel $r.Path)`` | $($r.Note) |" }
    $lines += @("", "Status: OK = exit 0. FAILURES = the run finished but a verify check failed or a task aborted (see its log.txt).",
        "UNSUPPORTED/OOM_SKIPPED rows inside bench.csv are expected on GPUs without FP8/FP4 or with little memory.",
        "", "Send back: ``$(Rel $ZipPath)`` (or this whole folder).")
    $lines | Set-Content -Path (Join-Path $Root "SUMMARY.md") -Encoding UTF8
}

# Native stderr lines arrive as ErrorRecords (an empty one prints as its type name): plain text.
function ConvertTo-Line($o) {
    $s = "$o"
    if ($s -eq "System.Management.Automation.RemoteException") { return "" }
    return $s
}
# Run a native command, show its output and save it to a UTF-8 file. Returns the exit code.
function Invoke-Logged([string]$file, [string]$exe, [string[]]$argList) {
    Log ("  $ " + $exe + " " + ($argList -join " "))
    if ($DryRun) { return 0 }
    $w = New-Object IO.StreamWriter($file, $false, (New-Object Text.UTF8Encoding($false)))
    try { & $exe @argList 2>&1 | ForEach-Object { $s = ConvertTo-Line $_; $w.WriteLine($s); Write-Host $s } }
    finally { $w.Close() }
    return $LASTEXITCODE
}
# Same, but only to the file (for long, uninteresting output).
function Invoke-Quiet([string]$file, [string]$exe, [string[]]$argList) {
    if ($DryRun) { return 0 }
    $w = New-Object IO.StreamWriter($file, $false, (New-Object Text.UTF8Encoding($false)))
    try { & $exe @argList 2>&1 | ForEach-Object { $w.WriteLine((ConvertTo-Line $_)) } }
    finally { $w.Close() }
    return $LASTEXITCODE
}

# ------------------------------------------------------------------------------------------------
# Tools
# ------------------------------------------------------------------------------------------------
function Find-Tool([string]$name, [string[]]$globs) {
    $c = Get-Command $name -ErrorAction SilentlyContinue
    if ($c) { return $c.Source }
    foreach ($g in $globs) {
        $f = Get-ChildItem $g -ErrorAction SilentlyContinue | Sort-Object FullName | Select-Object -Last 1
        if ($f) { return $f.FullName }
    }
    return $null
}
# ncu.bat would hand the kernel regex (| and <) to cmd.exe: call the real ncu.exe next to it.
function Resolve-NcuExe([string]$path) {
    if (-not $path) { return $null }
    if ($path -match "\.bat$") {
        $exe = Get-ChildItem (Join-Path (Split-Path $path -Parent) "target\*\ncu.exe") -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($exe) { return $exe.FullName }
    }
    return $path
}

# Put MSVC (cl.exe, and VS's bundled ninja/cmake) on PATH if we are not in a developer prompt.
# Also records the matching CMake Visual Studio generator for the fallback build.
$script:VsGenerator = ""
function Import-VsDevEnv {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    $vs = $null
    if (Test-Path $vswhere) {
        $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        $ver = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationVersion
        $year = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property catalog_productLineVersion
        if ($ver -and $year) { $script:VsGenerator = "Visual Studio $(("$ver" -split '\.')[0]) $("$year".Trim())" }
    }
    # cl.exe on PATH is not enough (INCLUDE/LIB may be missing); a dev prompt also sets VCToolsInstallDir.
    if ((Get-Command cl.exe -ErrorAction SilentlyContinue) -and $env:VCToolsInstallDir) { return $true }
    if (-not $vs) { return $false }
    $vcvars = Join-Path "$vs".Trim() "VC\Auxiliary\Build\vcvars64.bat"
    if (-not (Test-Path $vcvars)) { return $false }
    Log "importing the MSVC environment from $vcvars"
    $bat = Join-Path ([IO.Path]::GetTempPath()) ("lenia_vcvars_{0}.bat" -f $PID)
    Set-Content -Path $bat -Encoding ASCII -Value @("@echo off", "call `"$vcvars`" >nul 2>&1", "set")
    $envLines = & cmd.exe /c $bat
    Remove-Item $bat -ErrorAction SilentlyContinue
    foreach ($l in $envLines) {
        if ($l -match "^([^=]+)=(.*)$") {
            try { [Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process") } catch { }
        }
    }
    return [bool]((Get-Command cl.exe -ErrorAction SilentlyContinue) -and $env:VCToolsInstallDir)
}

$script:LeniaExe = ""
function Resolve-Lenia {
    # an explicitly given binary must exist: never silently fall back to another one
    foreach ($c in @($Lenia, $env:LENIA)) {
        if ($c) { if (Test-Path $c) { return (Resolve-Path $c).Path } else { return $c } }
    }
    foreach ($c in @("build\win-release\lenia.exe", "build\vs\Release\lenia.exe")) {
        if ($c -and (Test-Path $c)) { return (Resolve-Path $c).Path }
    }
    return ""
}

# ------------------------------------------------------------------------------------------------
# Steps
# ------------------------------------------------------------------------------------------------
function Save-Environment {
    Log "=== environment" Cyan
    $e = "$Root\env"
    $script:GitHead = (& git rev-parse --short HEAD 2>$null)
    $dirty = (& git status --porcelain --untracked-files=no 2>$null)
    $script:GitDirtyNote = ""
    if ($dirty) {
        $script:GitDirtyNote = "(DIRTY: uncommitted changes)"
        Log "WARNING: uncommitted changes in tracked files. Commit first so the git hash in env.json identifies the code." Yellow
    }
    if ($DryRun) { return }
    & git log -1 --format="%H%n%an %ad%n%s" 2>&1 | Set-Content "$e\git.txt" -Encoding UTF8
    & git status --short 2>&1 | Add-Content "$e\git.txt" -Encoding UTF8
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        [void](Invoke-Quiet "$e\nvidia-smi.txt" "nvidia-smi" @())
        [void](Invoke-Quiet "$e\nvidia-smi-q.txt" "nvidia-smi" @("-q"))
        [void](Invoke-Quiet "$e\nvidia-smi-L.txt" "nvidia-smi" @("-L"))
        [void](Invoke-Quiet "$e\gpu.csv" "nvidia-smi" @("--query-gpu=name,pci.bus_id,driver_version,memory.total,clocks.max.sm,clocks.max.mem,power.limit,pcie.link.gen.max,pcie.link.width.max,compute_cap", "--format=csv"))
    } else { Log "WARNING: nvidia-smi not found" Yellow }
    foreach ($t in @(@("nvcc", "--version"), @("cmake", "--version"))) {
        if (Get-Command $t[0] -ErrorAction SilentlyContinue) { [void](Invoke-Quiet "$e\$($t[0])-version.txt" $t[0] @($t[1])) }
    }
    try {
        $cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
        $os = Get-CimInstance Win32_OperatingSystem
        $cs = Get-CimInstance Win32_ComputerSystem
        @("CPU: $($cpu.Name)", "Cores/threads: $($cpu.NumberOfCores)/$($cpu.NumberOfLogicalProcessors)",
          "Max clock MHz: $($cpu.MaxClockSpeed)", "RAM GB: $([math]::Round($cs.TotalPhysicalMemory / 1GB, 1))",
          "OS: $($os.Caption) $($os.Version) build $($os.BuildNumber)", "PowerShell: $($PSVersionTable.PSVersion)") |
            Set-Content "$e\host.txt" -Encoding UTF8
    } catch { Log "could not query CPU/OS info: $_" Yellow }
    $plan = (& powercfg /getactivescheme 2>&1) -join " "
    Add-Content "$e\host.txt" "Power plan: $plan"
    if ($plan -notmatch "High performance|Ultimate|Bitsum|Max") { Log "NOTE: power plan is not 'High performance': $plan" Yellow }
}

function Invoke-Build {
    Log "=== [build] configure + build (Release) + ctest" Cyan
    $sw = [Diagnostics.Stopwatch]::StartNew()
    if (-not $DryRun -and -not (Import-VsDevEnv)) {
        Log "MSVC not found. Install 'Desktop development with C++' (VS 2022/2026) or run from an x64 Native Tools prompt." Red
        Add-Result "build" "msvc" "ERROR" -1 $sw.Elapsed.TotalSeconds "" "cl.exe not found"
        return $false
    }
    $e = "$Root\env"
    $code = Invoke-Logged "$e\build_configure.txt" "cmake" @("--preset", "win-release")
    if ($code -ne 0) {
        Log "configure failed; retrying with a fresh cache (stale build\win-release?)" Yellow
        $code = Invoke-Logged "$e\build_configure_fresh.txt" "cmake" @("--preset", "win-release", "--fresh")
    }
    if ($code -eq 0) { $code = Invoke-Logged "$e\build.txt" "cmake" @("--build", "--preset", "win-release") }
    $ctestArgs = @("--preset", "win-release")
    $exe = "build\win-release\lenia.exe"
    if ($code -ne 0) {
        Log "preset build failed (no Ninja?); falling back to the Visual Studio generator in build\vs" Yellow
        $gen = @()
        if ($script:VsGenerator) { $gen = @("-G", $script:VsGenerator) }
        $code = Invoke-Logged "$e\build_configure_vs.txt" "cmake" (@("-S", ".", "-B", "build\vs") + $gen + @("-A", "x64", "--fresh"))
        if ($code -eq 0) { $code = Invoke-Logged "$e\build_vs.txt" "cmake" @("--build", "build\vs", "--config", "Release", "--parallel") }
        $ctestArgs = @("--test-dir", "build\vs", "-C", "Release", "--output-on-failure")
        $exe = "build\vs\Release\lenia.exe"
    }
    if ($code -ne 0) {
        Add-Result "build" "cmake" "ERROR" $code $sw.Elapsed.TotalSeconds "$e" "build failed, see env\build*.txt"
        return $false
    }
    Add-Result "build" "cmake" "OK" 0 $sw.Elapsed.TotalSeconds "$e"
    if (-not $Lenia -and -not $DryRun) { $script:LeniaExe = (Resolve-Path $exe).Path }
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $code = Invoke-Logged "$e\ctest.txt" "ctest" $ctestArgs
    $st = "OK"; if ($code -ne 0) { $st = "FAILURES" }
    Add-Result "build" "ctest" $st $code $sw.Elapsed.TotalSeconds "$e\ctest.txt"
    return $true
}

function Test-Lenia {
    if ($DryRun) { return $true }
    if (-not $script:LeniaExe -or -not (Test-Path $script:LeniaExe)) {
        Log "lenia binary not found (build first, or pass -Lenia <path>)" Red
        return $false
    }
    [void](Invoke-Quiet "$Root\env\lenia_list.txt" $script:LeniaExe @("list"))
    [void](Invoke-Quiet "$Root\env\lenia_info.txt" $script:LeniaExe @("info"))
    $list = Get-Content "$Root\env\lenia_list.txt" -Raw
    $missing = @($RequiredImpls | Where-Object { $list -notmatch "(?m)^$_\s" })
    if ($missing.Count -gt 0) {
        Log "lenia binary $script:LeniaExe is stale: missing $($missing -join ', '). Rebuild (drop -SkipBuild)." Red
        return $false
    }
    Log "lenia: $script:LeniaExe (all $($RequiredImpls.Count) implementations registered)"
    return $true
}

$script:GpuMon = $null
function Start-GpuMonitor {
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if (-not $smi -or $DryRun) { return }
    $file = Join-Path $Root ("env\gpu_monitor_{0}.csv" -f (Get-Date).ToString("HHmmss", $Inv))
    $q = "--query-gpu=timestamp,index,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,memory.used,clocks_throttle_reasons.active"
    $script:GpuMon = Start-Process -FilePath $smi.Source -ArgumentList @($q, "--format=csv", "-l", "1", "-f", "`"$file`"") `
        -WindowStyle Hidden -PassThru
    Log "GPU monitor (clocks/temp/power every 1 s) -> $(Rel $file)"
}
function Stop-GpuMonitor {
    if ($script:GpuMon -and -not $script:GpuMon.HasExited) { Stop-Process -Id $script:GpuMon.Id -Force -ErrorAction SilentlyContinue }
    $script:GpuMon = $null
}

function Invoke-Experiment([string]$phase, [string]$name) {
    $exp = "experiments\$name.json"
    $out = Join-Path $Root "runs\$name"
    if (Test-Path "$out\.done") { Add-Result $phase $name "SKIPPED" "" 0 $out "already done ($((Get-Content "$out\.done") -join ' '))"; return }
    if (-not (Test-Path $exp)) { Add-Result $phase $name "MISSING" "" 0 $exp "experiment file not found"; return }
    Log "=== [$phase] $name" Cyan
    Log "  $ $(Rel $script:LeniaExe) run $exp --out $(Rel $out)"
    if ($DryRun) { Add-Result $phase $name "DRYRUN" "" 0 $out; return }
    $sw = [Diagnostics.Stopwatch]::StartNew()
    & $script:LeniaExe run $exp --out $out
    $code = $LASTEXITCODE
    $status = "ERROR"; if ($code -eq 0) { $status = "OK" } elseif ($code -eq 1) { $status = "FAILURES" }
    if ($code -eq 0 -or $code -eq 1) { Set-Content "$out\.done" "exit=$code" }
    Add-Result $phase $name $status $code $sw.Elapsed.TotalSeconds $out
}

$script:NcuBlocked = $false
function Invoke-Profiles {
    $nsys = Find-Tool "nsys" @("C:\Program Files\NVIDIA Corporation\Nsight Systems*\target-windows-x64\nsys.exe")
    $ncu = Resolve-NcuExe (Find-Tool "ncu" @("C:\Program Files\NVIDIA Corporation\Nsight Compute*\ncu.bat"))
    if (-not $nsys) { Log "nsys not found: skipping timelines (install Nsight Systems)" Yellow }
    if (-not $ncu) { Log "ncu not found: skipping kernel metrics (install Nsight Compute)" Yellow }
    if (-not $DryRun -and $ncu) { [void](Invoke-Quiet "$Root\env\ncu-version.txt" $ncu @("--version")) }
    if (-not $DryRun -and $nsys) { [void](Invoke-Quiet "$Root\env\nsys-version.txt" $nsys @("--version")) }

    # nsys: one timeline per profile experiment
    if ($nsys) {
        foreach ($exp in @($ProfileTargets | ForEach-Object { $_.Exp } | Select-Object -Unique)) {
            $dir = Join-Path $Root "profile\nsys_$exp"
            if (Test-Path "$dir\.done") { Add-Result "profile" "nsys $exp" "SKIPPED" "" 0 $dir "already done"; continue }
            New-Item -ItemType Directory -Force $dir | Out-Null
            Log "=== [profile] nsys $exp" Cyan
            $sw = [Diagnostics.Stopwatch]::StartNew()
            $code = Invoke-Logged "$dir\nsys_log.txt" $nsys @("profile", "--trace=cuda,nvtx", "--sample=none",
                "--force-overwrite=true", "-o", "$dir\profile", $script:LeniaExe, "run", "experiments\$exp.json", "--out", "$dir\run")
            if ($DryRun) { Add-Result "profile" "nsys $exp" "DRYRUN" "" 0 $dir; continue }
            if (-not (Test-Path "$dir\profile.nsys-rep")) {
                Add-Result "profile" "nsys $exp" "ERROR" $code $sw.Elapsed.TotalSeconds $dir "no .nsys-rep produced"; continue
            }
            $reports = "nvtx_sum,cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum"
            [void](Invoke-Quiet "$dir\stats.txt" $nsys @("stats", "--force-export=true", "--report", $reports, "$dir\profile.nsys-rep"))
            [void](Invoke-Quiet "$dir\stats_csv_log.txt" $nsys @("stats", "--report", $reports, "--format", "csv",
                "--output", "$dir\stats", "$dir\profile.nsys-rep"))
            if (-not $DryRun) { Set-Content "$dir\.done" "exit=$code" }
            Add-Result "profile" "nsys $exp" "OK" $code $sw.Elapsed.TotalSeconds $dir
        }
    }

    # ncu: --set full on one step's conv kernels per implementation
    if ($ncu) {
        foreach ($t in $ProfileTargets) {
            $dir = Join-Path $Root "profile\ncu_$($t.Tag)"
            if (Test-Path "$dir\.done") { Add-Result "profile" "ncu $($t.Tag)" "SKIPPED" "" 0 $dir "already done"; continue }
            if ($script:NcuBlocked) { Add-Result "profile" "ncu $($t.Tag)" "NO_PERMISSION" "" 0 $dir "GPU counters blocked"; continue }
            New-Item -ItemType Directory -Force $dir | Out-Null
            Log "=== [profile] ncu $($t.Tag) (kernels /$($t.Kernel)/, $($t.Count) launches)" Cyan
            $sw = [Diagnostics.Stopwatch]::StartNew()
            $code = Invoke-Logged "$dir\ncu_log.txt" $ncu @("--set", "full", "--nvtx", "--nvtx-include", "conv/", "--kernel-name-base", $t.Base,
                "--kernel-name", "regex:$($t.Kernel)", "--launch-count", "$($t.Count)", "--force-overwrite",
                "-o", "$dir\report", $script:LeniaExe, "run", "experiments\$($t.Exp).json", "--out", "$dir\run")
            if ($DryRun) { Add-Result "profile" "ncu $($t.Tag)" "DRYRUN" "" 0 $dir; continue }
            $log = Get-Content "$dir\ncu_log.txt" -Raw -ErrorAction SilentlyContinue
            if ($log -match "ERR_NVGPUCTRPERM") {
                $script:NcuBlocked = $true
                Log "ncu: no access to GPU performance counters (ERR_NVGPUCTRPERM). Run this script as Administrator," Yellow
                Log "     or NVIDIA Control Panel > Desktop > Enable Developer Settings > Developer > Manage GPU" Yellow
                Log "     Performance Counters > 'Allow access to all users'. Then: -Resume <this folder> -Phases profile" Yellow
                Add-Result "profile" "ncu $($t.Tag)" "NO_PERMISSION" $code $sw.Elapsed.TotalSeconds $dir "ERR_NVGPUCTRPERM"
                continue
            }
            if (-not (Test-Path "$dir\report.ncu-rep")) {
                $note = "no report (no matching kernels? UNSUPPORTED precision?)"
                Add-Result "profile" "ncu $($t.Tag)" "NO_KERNELS" $code $sw.Elapsed.TotalSeconds $dir $note; continue
            }
            [void](Invoke-Quiet "$dir\summary.txt" $ncu @("--import", "$dir\report.ncu-rep", "--page", "details", "--print-summary", "per-kernel"))
            [void](Invoke-Quiet "$dir\details.csv" $ncu @("--import", "$dir\report.ncu-rep", "--page", "details", "--csv"))
            [void](Invoke-Quiet "$dir\raw.csv" $ncu @("--import", "$dir\report.ncu-rep", "--page", "raw", "--csv"))
            Set-Content "$dir\.done" "exit=$code"
            Add-Result "profile" "ncu $($t.Tag)" "OK" $code $sw.Elapsed.TotalSeconds $dir
        }
    }
}

function New-ResultZip {
    if ($NoZip -or $DryRun) { return }
    New-Item -ItemType Directory -Force (Split-Path $ZipPath -Parent) | Out-Null
    if (Test-Path $ZipPath) { Remove-Item $ZipPath -Force }
    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $skip = @(".nsys-rep", ".ncu-rep", ".sqlite", ".qdstrm")
    $base = $Root.TrimEnd("\")
    $zip = [IO.Compression.ZipFile]::Open($ZipPath, [IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($f in (Get-ChildItem -Path $Root -Recurse -File)) {
            if ($skip -contains $f.Extension.ToLower()) { continue }
            $rel = $f.FullName.Substring($base.Length + 1).Replace("\", "/")
            try {
                [void][IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $f.FullName, "$Machine/$Stamp/$rel",
                    [IO.Compression.CompressionLevel]::Optimal)
            } catch { Log "zip: skipped $rel ($($_.Exception.Message))" Yellow }
        }
    } finally { $zip.Dispose() }
    $mb = [math]::Round((Get-Item $ZipPath).Length / 1MB, 1)
    Log "zip: $(Rel $ZipPath) ($mb MB)" Green
}

# ------------------------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------------------------
$script:GitHead = ""; $script:GitDirtyNote = ""
Log "official run: machine=$Machine gpu='$GpuName' phases=$($Selected -join ',') out=$(Rel $Root)$(if ($DryRun) { ' [DRY RUN]' })" Cyan
if ($CleanNote) { Log ("-Clean: " + $CleanNote.TrimStart("; ")) }
try {
    Save-Environment
    $script:LeniaExe = Resolve-Lenia
    if ($Selected -contains "build") {
        if (-not (Invoke-Build)) { Log "build failed: stopping" Red; exit 1 }
    }
    if (($Selected | Where-Object { $_ -ne "build" }).Count -gt 0) {
        if (-not (Test-Lenia)) { exit 1 }
        Start-GpuMonitor
        foreach ($phase in $Selected) {
            if ($phase -eq "build") { continue }
            if ($phase -eq "profile") { Invoke-Profiles; continue }
            foreach ($name in $PhaseExperiments[$phase]) { Invoke-Experiment $phase $name }
        }
    }
} finally {
    Stop-GpuMonitor
    Write-Summary
    New-ResultZip
    $bad = @($Results | Where-Object { $_.Status -notmatch "^(OK|SKIPPED|DRYRUN)" })
    Log ("finished in {0:N1} min: {1} steps, {2} not OK. Summary: {3}" -f ((Get-Date) - $StartTime).TotalMinutes,
        $Results.Count, $bad.Count, (Rel (Join-Path $Root "SUMMARY.md"))) Cyan
    foreach ($b in $bad) { Log "  not OK: $($b.Phase) $($b.Step): $($b.Status) $($b.Note)" Yellow }
}
