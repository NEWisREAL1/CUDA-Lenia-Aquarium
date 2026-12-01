#!/usr/bin/env bash
# Official benchmark run for the report (Linux version of scripts/run_official.ps1): build + test,
# then every experiment, profile and render the report needs, collected into ONE folder plus ONE
# archive to send back for analysis. Plan and report mapping: docs/benchmark_plan.md.
#
#   scripts/run_official.sh --clean --sudo-ncu       # the official run: everything, from a clean slate
#   scripts/run_official.sh --dry-run                # print the plan only
#   scripts/run_official.sh --phases verify,headline
#   scripts/run_official.sh --resume results/official/<machine>/<stamp> [--sudo-ncu]
#   options: --machine <label>  --lenia <path>  --skip-build  --no-archive
#   --clean     before starting: move this machine's previous runs (results/official/<machine>/) and
#               archives to results/scratch/old_runs/<time>/ (git-ignored; delete when no longer needed)
#               and delete build/linux-release so the binary is rebuilt from scratch
#   --sudo-ncu  run only Nsight Compute through sudo (GPU counters need root): asks for the password
#               ONCE at the start, keeps it alive, and gives the files back to you afterwards
#
# Over SSH, run inside tmux so a dropped connection does not kill the 1.5-3 h run:
#   tmux new -s bench            (detach: Ctrl-b then d; reattach: tmux attach -t bench)
#   git pull && scripts/run_official.sh --clean --sudo-ncu
#
# Phases (in order): build, verify, headline, render, profile, ablation   (= "all", the default)
#                    extra (not in "all"): baseline_sweep (subset of all_defaults), crosscheck_chakazul
# Output: results/official/<machine>/<stamp>/{env,runs,profile}/ + SUMMARY.md + run_official.log,
#         results/scratch/official_<machine>_<stamp>.tar.gz (no .nsys-rep/.ncu-rep/.sqlite).
set -u
cd "$(dirname "$0")/.."
REPO=$(pwd)

MACHINE="" PHASES="all" RESUME="" LENIA="${LENIA:-}" SKIP_BUILD=0 DRY=0 NO_ARCHIVE=0 CLEAN=0 SUDO_NCU=0
while [ $# -gt 0 ]; do
  case "$1" in
    --machine) MACHINE="$2"; shift 2 ;;
    --phases) PHASES="$2"; shift 2 ;;
    --resume) RESUME="$2"; shift 2 ;;
    --lenia) LENIA="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --dry-run) DRY=1; shift ;;
    --no-archive) NO_ARCHIVE=1; shift ;;
    --clean) CLEAN=1; shift ;;
    --sudo-ncu) SUDO_NCU=1; shift ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
if [ $CLEAN = 1 ] && [ -n "$RESUME" ]; then echo "--clean and --resume cannot be combined" >&2; exit 2; fi

ALL_PHASES="build verify headline render profile ablation"
KNOWN_PHASES="$ALL_PHASES extra"
declare -A PHASE_EXPS=(
  [verify]="baseline_verify tolerance_calibration fft_accuracy precision_accuracy"
  [headline]="all_defaults"
  [render]="demo_render render_gallery"
  [ablation]="all_combined resident coalesced tiled zeroskip fft precision block_sweep"
  [extra]="baseline_sweep crosscheck_chakazul"
)
# tag|experiment|kernel regex|launch count|kernel-name-base  (see run_official.ps1 for the reasoning)
PROFILE_TARGETS=(
  "naive|profile_naive|conv_naive|15|function"
  "resident|profile_resident|conv_naive|15|function"
  "coalesced|profile_coalesced|conv_soa|pack_halo_soa|16|function"
  "tiled|profile_tiled|conv_tiled|3|function"
  "zeroskip|profile_zeroskip|conv_zeroskip|15|function"
  "fft|profile_fft|fft|spectral_mul|10|function"
  "fp32|profile_precision|conv_pair_fp32|15|function"
  "fp16|profile_precision|conv_pair_lowp<__half2|15|demangled"
  "fp8|profile_precision|conv_pair_lowp<__nv_fp8x2|15|demangled"
  "fp4|profile_precision|conv_pair_lowp<__nv_fp4x2|15|demangled"
  "all_fft32|profile_all|all_spectral_mul<float2|2|demangled"
  "all_fft16|profile_all|all_spectral_mul<__half2|2|demangled"
  "all_spatial32|profile_all|all_conv_spatial_fp32|3|function"
  "all_spatial16|profile_all|all_conv_spatial_fp16|3|function"
)
REQUIRED_IMPLS="cpu_ref gpu_naive gpu_resident gpu_coalesced gpu_tiled gpu_zeroskip gpu_fft gpu_fp32 gpu_fp16 gpu_fp8 gpu_fp4 gpu_all"

SELECTED=""
for p in $(echo "$PHASES" | tr ',;' '  '); do
  p=$(echo "$p" | tr 'A-Z' 'a-z')
  if [ "$p" = all ]; then SELECTED="$SELECTED $ALL_PHASES"; continue; fi
  case " $KNOWN_PHASES " in *" $p "*) SELECTED="$SELECTED $p" ;; *) echo "unknown phase '$p'" >&2; exit 2 ;; esac
done
[ $SKIP_BUILD = 1 ] && SELECTED=$(echo "$SELECTED" | tr ' ' '\n' | grep -vx build | tr '\n' ' ')
ORDERED=""
for p in $KNOWN_PHASES; do case " $SELECTED " in *" $p "*) ORDERED="$ORDERED $p" ;; esac; done
SELECTED="${ORDERED# }"

GPU_NAME=""
command -v nvidia-smi >/dev/null && GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
if [ -n "$RESUME" ]; then
  [ -d "$RESUME" ] || { echo "resume folder not found: $RESUME" >&2; exit 2; }
  ROOT=$(cd "$RESUME" && pwd); STAMP=$(basename "$ROOT")
  [ -z "$MACHINE" ] && MACHINE=$(basename "$(dirname "$ROOT")")
else
  if [ -z "$MACHINE" ]; then
    slug=$(echo "$GPU_NAME" | tr 'A-Z' 'a-z' | sed -e 's/nvidia//g; s/geforce//g; s/laptop gpu//g' -e 's/[^a-z0-9]\+/-/g; s/^-*//; s/-*$//')
    MACHINE="lab-${slug:-unknown-gpu}"
  fi
  STAMP=$(date +%Y%m%d-%H%M%S)
  ROOT="$REPO/results/official/$MACHINE/$STAMP"
fi

# --clean: set old results aside (never deletes data) and force a from-scratch build.
CLEAN_NOTE=""
if [ $CLEAN = 1 ]; then
  OLD="$REPO/results/scratch/old_runs/$STAMP"
  if [ -d "$REPO/results/official/$MACHINE" ] || ls "$REPO"/results/scratch/official_"$MACHINE"_* >/dev/null 2>&1; then
    if [ $DRY = 1 ]; then CLEAN_NOTE="would move results/official/$MACHINE and old archives to $(echo "$OLD" | sed "s|^$REPO/||")"
    else
      mkdir -p "$OLD"
      if [ -d "$REPO/results/official/$MACHINE" ] && ! mv "$REPO/results/official/$MACHINE" "$OLD/"; then
        echo "--clean: cannot move results/official/$MACHINE (files owned by root from an earlier sudo run?)" >&2
        echo "         fix with: sudo chown -R \"\$USER\": results build    then run again" >&2
        exit 1
      fi
      for f in "$REPO"/results/scratch/official_"$MACHINE"_*; do [ -e "$f" ] && mv "$f" "$OLD/"; done
      CLEAN_NOTE="moved previous runs/archives of $MACHINE to $(echo "$OLD" | sed "s|^$REPO/||")"
    fi
  fi
  case " $SELECTED " in
    *" build "*)
      if [ -d "$REPO/build/linux-release" ]; then
        if [ $DRY = 1 ]; then CLEAN_NOTE="$CLEAN_NOTE; would delete build/linux-release"
        elif ! rm -rf "$REPO/build/linux-release"; then
          echo "--clean: cannot delete build/linux-release; fix with: sudo chown -R \"\$USER\": results build" >&2; exit 1
        else CLEAN_NOTE="$CLEAN_NOTE; deleted build/linux-release (fresh build)"; fi
      fi ;;
  esac
fi
mkdir -p "$ROOT/env" "$ROOT/runs" "$ROOT/profile"
LOG="$ROOT/run_official.log"
RESULTS="$ROOT/.results.tsv"; [ -f "$RESULTS" ] || : > "$RESULTS"
ARCHIVE="$REPO/results/scratch/official_${MACHINE}_${STAMP}.tar.gz"
START=$(date +%s)
GIT_HEAD="" GIT_DIRTY=""

log() { local l; l="[$(date +%H:%M:%S)] $*"; echo "$l"; echo "$l" >> "$LOG"; }
rel() { echo "${1#"$REPO"/}"; }
write_summary() {
  local el=$(( ($(date +%s) - START) / 60 ))
  {
    echo "# Official run summary"; echo
    echo "- machine label: \`$MACHINE\`"; echo "- GPU: $GPU_NAME"
    echo "- started: $(date -d @"$START" '+%Y-%m-%d %H:%M:%S' 2>/dev/null), elapsed: $el min"
    echo "- git: $GIT_HEAD $GIT_DIRTY"; echo "- lenia: \`$(rel "${LENIA_EXE:-}")\`"; echo "- phases: $SELECTED"; echo
    echo "| Phase | Step | Status | Exit | Minutes | Output | Note |"; echo "|---|---|---|---|---|---|---|"
    while IFS=$'\t' read -r ph st status code mins path note; do
      echo "| $ph | $st | $status | $code | $mins | \`$(rel "$path")\` | $note |"
    done < "$RESULTS"
    echo; echo "Status: OK = exit 0. FAILURES = finished but a verify check failed or a task aborted (see its log.txt)."
    echo "UNSUPPORTED/OOM_SKIPPED rows inside bench.csv are expected on GPUs without FP8/FP4 or with little memory."
    echo; echo "Send back: \`$(rel "$ARCHIVE")\` (or this whole folder)."
  } > "$ROOT/SUMMARY.md"
}
add_result() {  # phase step status exit seconds path [note]
  local mins; mins=$(awk -v s="$5" 'BEGIN { printf "%.1f", s / 60 }')
  # a rerun (--resume) replaces the step's old row; no empty fields: `read` with a tab IFS would merge them
  if [ "$3" != SKIPPED ]; then
    awk -F'\t' -v p="$1" -v s="$2" '!($1 == p && $2 == s)' "$RESULTS" > "$RESULTS.tmp" && mv "$RESULTS.tmp" "$RESULTS"
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "${4:--}" "$mins" "$6" "${7:--}" >> "$RESULTS"
  log "  -> $1 $2: $3 (exit $4, $mins min) ${7:-}"
  write_summary
}
run_logged() {  # file cmd... : show + save output, return exit code
  local f="$1"; shift
  log "  \$ $*"
  [ $DRY = 1 ] && return 0
  "$@" 2>&1 | tee "$f"; return "${PIPESTATUS[0]}"
}
run_quiet() { local f="$1"; shift; [ $DRY = 1 ] && return 0; "$@" > "$f" 2>&1; }

save_environment() {
  log "=== environment"
  GIT_HEAD=$(git rev-parse --short HEAD 2>/dev/null)
  if [ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ]; then
    GIT_DIRTY="(DIRTY: uncommitted changes)"
    log "WARNING: uncommitted changes in tracked files. Commit first so the git hash in env.json identifies the code."
  fi
  [ $DRY = 1 ] && return
  local e="$ROOT/env"
  { git log -1 --format='%H%n%an %ad%n%s'; git status --short; } > "$e/git.txt" 2>&1
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi > "$e/nvidia-smi.txt" 2>&1; nvidia-smi -q > "$e/nvidia-smi-q.txt" 2>&1; nvidia-smi -L > "$e/nvidia-smi-L.txt" 2>&1
    nvidia-smi --query-gpu=name,pci.bus_id,driver_version,memory.total,clocks.max.sm,clocks.max.mem,power.limit,pcie.link.gen.max,pcie.link.width.max,compute_cap --format=csv > "$e/gpu.csv" 2>&1
  else log "WARNING: nvidia-smi not found"; fi
  command -v nvcc >/dev/null && nvcc --version > "$e/nvcc-version.txt" 2>&1
  command -v cmake >/dev/null && cmake --version > "$e/cmake-version.txt" 2>&1
  { lscpu 2>/dev/null || cat /proc/cpuinfo; uname -a; cat /etc/os-release 2>/dev/null; free -g 2>/dev/null
    echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)"; } > "$e/host.txt" 2>&1
}

do_build() {
  log "=== [build] configure + build (Release) + ctest"
  local t0=$(date +%s) code e="$ROOT/env"
  run_logged "$e/build_configure.txt" cmake --preset linux-release; code=$?
  [ $code = 0 ] && { run_logged "$e/build.txt" cmake --build --preset linux-release -j; code=$?; }
  if [ $code != 0 ]; then add_result build cmake ERROR $code $(( $(date +%s) - t0 )) "$e" "build failed, see env/build*.txt"; return 1; fi
  add_result build cmake OK 0 $(( $(date +%s) - t0 )) "$e"
  [ -z "$LENIA" ] && LENIA_EXE="$REPO/build/linux-release/lenia"
  t0=$(date +%s)
  run_logged "$e/ctest.txt" ctest --preset linux-release; code=$?
  add_result build ctest "$([ $code = 0 ] && echo OK || echo FAILURES)" $code $(( $(date +%s) - t0 )) "$e/ctest.txt"
}

check_lenia() {
  [ $DRY = 1 ] && return 0
  [ -x "${LENIA_EXE:-}" ] || { log "lenia binary not found (build first, or pass --lenia <path>)"; return 1; }
  "$LENIA_EXE" list > "$ROOT/env/lenia_list.txt" 2>&1; "$LENIA_EXE" info > "$ROOT/env/lenia_info.txt" 2>&1
  local missing=""
  for i in $REQUIRED_IMPLS; do grep -q "^$i " "$ROOT/env/lenia_list.txt" || missing="$missing $i"; done
  [ -n "$missing" ] && { log "lenia binary $LENIA_EXE is stale: missing$missing. Rebuild (drop --skip-build)."; return 1; }
  log "lenia: $LENIA_EXE (all implementations registered)"
}

MON_PID=""
start_monitor() {
  command -v nvidia-smi >/dev/null && [ $DRY = 0 ] || return 0
  local f="$ROOT/env/gpu_monitor_$(date +%H%M%S).csv"
  nvidia-smi --query-gpu=timestamp,index,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,memory.used,clocks_throttle_reasons.active \
    --format=csv -l 1 -f "$f" & MON_PID=$!
  log "GPU monitor (clocks/temp/power every 1 s) -> $(rel "$f")"
}
stop_monitor() { [ -n "$MON_PID" ] && kill "$MON_PID" 2>/dev/null; MON_PID=""; }

run_experiment() {  # phase name
  local exp="experiments/$2.json" out="$ROOT/runs/$2" t0 code status
  if [ -f "$out/.done" ]; then add_result "$1" "$2" SKIPPED "" 0 "$out" "already done ($(cat "$out/.done"))"; return; fi
  [ -f "$exp" ] || { add_result "$1" "$2" MISSING "" 0 "$exp" "experiment file not found"; return; }
  log "=== [$1] $2"; log "  \$ $(rel "${LENIA_EXE:-lenia}") run $exp --out $(rel "$out")"
  [ $DRY = 1 ] && { add_result "$1" "$2" DRYRUN "" 0 "$out"; return; }
  t0=$(date +%s)
  "$LENIA_EXE" run "$exp" --out "$out"; code=$?
  case $code in 0) status=OK ;; 1) status=FAILURES ;; *) status=ERROR ;; esac
  { [ $code = 0 ] || [ $code = 1 ]; } && echo "exit=$code" > "$out/.done"
  add_result "$1" "$2" $status $code $(( $(date +%s) - t0 )) "$out"
}

run_profiles() {
  local nsys ncu ncu_blocked=0 exp dir t0 code
  nsys=$(command -v nsys); ncu=$(command -v ncu)
  [ -z "$nsys" ] && log "nsys not found: skipping timelines (install Nsight Systems / add it to PATH)"
  [ -z "$ncu" ] && log "ncu not found: skipping kernel metrics (install Nsight Compute / add it to PATH)"
  [ $DRY = 0 ] && [ -n "$ncu" ] && "$ncu" --version > "$ROOT/env/ncu-version.txt" 2>&1
  [ $DRY = 0 ] && [ -n "$nsys" ] && "$nsys" --version > "$ROOT/env/nsys-version.txt" 2>&1
  local reports="nvtx_sum,cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum"
  if [ -n "$nsys" ]; then
    for exp in $(printf '%s\n' "${PROFILE_TARGETS[@]}" | cut -d'|' -f2 | awk '!seen[$0]++'); do
      dir="$ROOT/profile/nsys_$exp"
      [ -f "$dir/.done" ] && { add_result profile "nsys $exp" SKIPPED "" 0 "$dir" "already done"; continue; }
      mkdir -p "$dir"; log "=== [profile] nsys $exp"; t0=$(date +%s)
      run_logged "$dir/nsys_log.txt" "$nsys" profile --trace=cuda,nvtx,osrt --sample=none --force-overwrite=true \
        -o "$dir/profile" "$LENIA_EXE" run "experiments/$exp.json" --out "$dir/run"; code=$?
      [ $DRY = 1 ] && { add_result profile "nsys $exp" DRYRUN "" 0 "$dir"; continue; }
      [ -f "$dir/profile.nsys-rep" ] || { add_result profile "nsys $exp" ERROR $code $(( $(date +%s) - t0 )) "$dir" "no .nsys-rep"; continue; }
      run_quiet "$dir/stats.txt" "$nsys" stats --force-export=true --report "$reports" "$dir/profile.nsys-rep"
      run_quiet "$dir/stats_csv_log.txt" "$nsys" stats --report "$reports" --format csv --output "$dir/stats" "$dir/profile.nsys-rep"
      echo "exit=$code" > "$dir/.done"
      add_result profile "nsys $exp" OK $code $(( $(date +%s) - t0 )) "$dir"
    done
  fi
  if [ -n "$ncu" ]; then
    local t tag kern count base
    for t in "${PROFILE_TARGETS[@]}"; do
      tag=${t%%|*}; exp=$(echo "$t" | cut -d'|' -f2); base=${t##*|}
      count=$(echo "$t" | awk -F'|' '{print $(NF-1)}')
      kern=$(echo "$t" | awk -F'|' '{s=$3; for (i=4; i<=NF-2; i++) s=s "|" $i; print s}')
      dir="$ROOT/profile/ncu_$tag"
      [ -f "$dir/.done" ] && { add_result profile "ncu $tag" SKIPPED "" 0 "$dir" "already done"; continue; }
      [ $ncu_blocked = 1 ] && { add_result profile "ncu $tag" NO_PERMISSION "" 0 "$dir" "GPU counters blocked"; continue; }
      mkdir -p "$dir"; log "=== [profile] ncu $tag (kernels /$kern/, $count launches)"; t0=$(date +%s)
      run_logged "$dir/ncu_log.txt" ${NCU_PREFIX[@]+"${NCU_PREFIX[@]}"} "$ncu" --set full --nvtx --nvtx-include "conv/" \
        --kernel-name-base "$base" --kernel-name "regex:$kern" --launch-count "$count" --force-overwrite \
        -o "$dir/report" "$LENIA_EXE" run "experiments/$exp.json" --out "$dir/run"; code=$?
      [ $DRY = 1 ] && { add_result profile "ncu $tag" DRYRUN "" 0 "$dir"; continue; }
      # files written by ncu/lenia as root go back to the invoking user
      [ ${#NCU_PREFIX[@]} -gt 0 ] && sudo -n chown -R "$(id -u):$(id -g)" "$dir" 2>/dev/null
      if grep -q ERR_NVGPUCTRPERM "$dir/ncu_log.txt"; then
        ncu_blocked=1
        log "ncu: no access to GPU performance counters (ERR_NVGPUCTRPERM). Re-run the profile phase with --sudo-ncu:"
        log "     scripts/run_official.sh --resume $(rel "$ROOT") --phases profile --sudo-ncu"
        add_result profile "ncu $tag" NO_PERMISSION $code $(( $(date +%s) - t0 )) "$dir" ERR_NVGPUCTRPERM; continue
      fi
      [ -f "$dir/report.ncu-rep" ] || { add_result profile "ncu $tag" NO_KERNELS $code $(( $(date +%s) - t0 )) "$dir" "no report (no matching kernels? UNSUPPORTED precision?)"; continue; }
      run_quiet "$dir/summary.txt" "$ncu" --import "$dir/report.ncu-rep" --page details --print-summary per-kernel
      run_quiet "$dir/details.csv" "$ncu" --import "$dir/report.ncu-rep" --page details --csv
      run_quiet "$dir/raw.csv" "$ncu" --import "$dir/report.ncu-rep" --page raw --csv
      echo "exit=$code" > "$dir/.done"
      add_result profile "ncu $tag" OK $code $(( $(date +%s) - t0 )) "$dir"
    done
  fi
}

make_archive() {
  [ $NO_ARCHIVE = 1 ] || [ $DRY = 1 ] && return 0
  mkdir -p "$(dirname "$ARCHIVE")"
  tar -czf "$ARCHIVE" -C "$REPO/results/official" --exclude='*.nsys-rep' --exclude='*.ncu-rep' --exclude='*.sqlite' \
    --exclude='*.qdstrm' "$MACHINE/$STAMP" && log "archive: $(rel "$ARCHIVE") ($(du -h "$ARCHIVE" | cut -f1))"
}

# --sudo-ncu: ask for the password now (not an hour into the run) and keep the sudo ticket alive.
NCU_PREFIX=() SUDO_KEEPALIVE=""
setup_sudo_ncu() {
  [ $SUDO_NCU = 1 ] || return 0
  case " $SELECTED " in *" profile "*) ;; *) return 0 ;; esac
  if [ "$(id -u)" = 0 ]; then log "--sudo-ncu: already root"; return 0; fi
  [ $DRY = 1 ] && { log "--sudo-ncu: ncu would run via sudo"; return 0; }
  log "--sudo-ncu: Nsight Compute needs root for GPU counters; sudo asks for your password once now"
  sudo -v || { log "--sudo-ncu: sudo failed"; return 1; }
  ( while kill -0 $$ 2>/dev/null; do sudo -n true 2>/dev/null; sleep 50; done ) & SUDO_KEEPALIVE=$!
  # sudo resets PATH/LD_LIBRARY_PATH; pass them so ncu finds lenia's CUDA libraries
  NCU_PREFIX=(sudo -n env "PATH=$PATH" "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}")
}

finish() {
  [ -n "$SUDO_KEEPALIVE" ] && kill "$SUDO_KEEPALIVE" 2>/dev/null
  stop_monitor; write_summary; make_archive
  local bad; bad=$(awk -F'\t' '$3 !~ /^(OK|SKIPPED|DRYRUN)/' "$RESULTS")
  log "finished in $(( ($(date +%s) - START) / 60 )) min. Summary: $(rel "$ROOT/SUMMARY.md")"
  [ -n "$bad" ] && { log "not OK:"; echo "$bad" | awk -F'\t' '{print "  " $1 " " $2 ": " $3 " " $7}' | tee -a "$LOG"; }
}
trap finish EXIT

log "official run: machine=$MACHINE gpu='$GPU_NAME' phases=$SELECTED out=$(rel "$ROOT")$([ $DRY = 1 ] && echo ' [DRY RUN]')"
[ -n "$CLEAN_NOTE" ] && log "--clean: ${CLEAN_NOTE#; }"
setup_sudo_ncu || exit 1
save_environment
LENIA_EXE=""
if [ -n "$LENIA" ]; then  # an explicitly given binary must exist: never silently fall back to another one
  if [ -x "$LENIA" ]; then LENIA_EXE=$(cd "$(dirname "$LENIA")" && pwd)/$(basename "$LENIA"); else LENIA_EXE="$LENIA"; fi
elif [ -x build/linux-release/lenia ]; then LENIA_EXE="$REPO/build/linux-release/lenia"; fi
case " $SELECTED " in *" build "*) do_build || { log "build failed: stopping"; exit 1; } ;; esac
REST=$(echo "$SELECTED" | tr ' ' '\n' | grep -vx build | tr '\n' ' ')
if [ -n "${REST// /}" ]; then
  check_lenia || exit 1
  start_monitor
  for phase in $REST; do
    if [ "$phase" = profile ]; then run_profiles; continue; fi
    for name in ${PHASE_EXPS[$phase]}; do run_experiment "$phase" "$name"; done
  done
fi
