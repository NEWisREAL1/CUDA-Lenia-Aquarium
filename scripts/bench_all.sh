#!/usr/bin/env bash
# Run several experiment files in order (from the repo root).
#   scripts/bench_all.sh experiments/baseline_verify.json experiments/baseline_sweep.json
# Binary: $LENIA, else build/linux-release/lenia.
set -u
if [ $# -eq 0 ]; then echo "usage: $0 <experiment.json>..." >&2; exit 2; fi
LENIA="${LENIA:-$(dirname "$0")/../build/linux-release/lenia}"
[ -x "$LENIA" ] || { echo "lenia binary not found: $LENIA (build first or set LENIA)" >&2; exit 2; }

failed=()
for e in "$@"; do
  echo "=== $e"
  "$LENIA" run "$e" || failed+=("$e (exit $?)")
done
if [ ${#failed[@]} -gt 0 ]; then printf 'FAILED:\n'; printf '  %s\n' "${failed[@]}"; exit 1; fi
echo "all experiments finished OK"
