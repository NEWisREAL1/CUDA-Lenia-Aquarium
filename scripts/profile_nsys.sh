#!/usr/bin/env bash
# Nsight Systems timeline (CUDA API + NVTX ranges) of one experiment run. No admin rights needed.
#   scripts/profile_nsys.sh experiments/smoke.json
# Writes results/scratch/nsys_<name>_<timestamp>/{profile.nsys-rep, stats.txt, run/...}
set -eu
[ $# -eq 1 ] || { echo "usage: $0 <experiment.json>" >&2; exit 2; }
LENIA="${LENIA:-$(dirname "$0")/../build/linux-release/lenia}"
command -v nsys >/dev/null || { echo "nsys not found (module load / add Nsight Systems to PATH)" >&2; exit 2; }
name=$(basename "$1" .json)
out="results/scratch/nsys_${name}_$(date +%Y%m%d-%H%M%S)"
mkdir -p "$out"
nsys profile --trace=cuda,nvtx,osrt --sample=none --force-overwrite=true -o "$out/profile" "$LENIA" run "$1" --out "$out/run"
nsys stats --report nvtx_sum,cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum "$out/profile.nsys-rep" | tee "$out/stats.txt"
echo "timeline: $out/profile.nsys-rep, summary: $out/stats.txt"
