# Official results

Official tables come from **one designated machine** (not chosen yet). Never mix machines in one
table; the baselines (`cpu_ref`, `gpu_naive`) are re-run on that machine alongside every optimization.

## Layout

```
results/official/<machine>/<run dir>/    one folder per `lenia run`, copied from results/scratch/
```

`<machine>` is a short label for the hardware, e.g. `rtx3050ti-laptop` or `lab-server-a100`.
FP8/FP4 runs on a different GPU go under that GPU's own `<machine>` folder (separate per-device tables).

## Before an official run

1. Commit your code, then re-run the CMake configure step (`cmake --preset <os>-release`) so the
   git hash baked into the binary is current; build in Release.
2. Laptops: AC power, high-performance mode, other GPU apps closed. Shared servers: check `nvidia-smi`.
3. Run with `lenia run experiments/<name>.json` only.

## What to commit from a run directory

| Commit | Do not commit (git-ignored or too large) |
|---|---|
| `experiment.json`, `env.json`, `log.txt` | `*.ncu-rep`, `*.nsys-rep`, `*.sqlite` |
| `bench.csv`, `bench_summary.csv`, `verify.csv`, `render.csv` | `*.bin` state dumps |
| plots (`*.png`), a demo GIF if it is reasonably small | |
| profiler summaries: nsys `stats.txt`, ncu `summary.txt` | |

`env.json` records `command_line`, `working_dir` and `gpu_processes_at_start`, which contain local
paths (and possibly a username). Redact them if they should not be public.
