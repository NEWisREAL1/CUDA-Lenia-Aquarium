#!/usr/bin/env bash
# Nsight Compute kernel report for one experiment run (use a SMALL experiment, e.g. smoke.json).
#   scripts/profile_ncu.sh experiments/smoke.json [kernel_regex=conv] [launch_count=3] [set=full]
# Needs GPU performance-counter access: NVreg_RestrictProfilingToAdminUsers=0 (admin sets it once)
# or sudo. Without it, use scripts/profile_nsys.sh (no special rights) as profiler evidence.
set -u
[ $# -ge 1 ] || { echo "usage: $0 <experiment.json> [kernel_regex] [launch_count] [set]" >&2; exit 2; }
LENIA="${LENIA:-$(dirname "$0")/../build/linux-release/lenia}"
KERNEL="${2:-conv}"; COUNT="${3:-3}"; SET="${4:-full}"
command -v ncu >/dev/null || { echo "ncu not found (module load / add Nsight Compute to PATH)" >&2; exit 2; }
name=$(basename "$1" .json)
out="results/scratch/ncu_${name}_$(date +%Y%m%d-%H%M%S)"
mkdir -p "$out"
ncu --set "$SET" --import-source yes --kernel-name "regex:$KERNEL" --launch-count "$COUNT" --nvtx \
    --force-overwrite -o "$out/report" "$LENIA" run "$1" --out "$out/run" 2>&1 | tee "$out/ncu_log.txt"
if grep -q ERR_NVGPUCTRPERM "$out/ncu_log.txt"; then
  cat >&2 <<'EOF'

ERR_NVGPUCTRPERM: no access to GPU performance counters.
Fix (needs an admin once): echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' |
  sudo tee /etc/modprobe.d/nvidia-prof.conf && reboot   -- or run ncu with sudo.
Fallback evidence without counters: scripts/profile_nsys.sh
EOF
  exit 3
fi
if [ -f "$out/report.ncu-rep" ]; then
  ncu --import "$out/report.ncu-rep" --page details --print-summary per-kernel | tee "$out/summary.txt"
  echo "report: $out/report.ncu-rep, summary: $out/summary.txt"
fi
