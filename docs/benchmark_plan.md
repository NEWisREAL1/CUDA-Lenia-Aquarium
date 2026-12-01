# Official benchmark plan: what we measure and where it goes in the report

All numbers come from one designated machine: the lab computer (Linux, RTX 5080, reached over
SSH). They are produced by one command:

```
tmux new -s bench                                    # survives a dropped SSH connection
git pull && scripts/run_official.sh --clean --sudo-ncu
```

It builds Release from scratch, runs `ctest`, every experiment below, the Nsight profiles and the
renders. It collects everything in `results/official/<machine>/<stamp>/` (with `SUMMARY.md`) and
archives it to `results/scratch/official_<machine>_<stamp>.tar.gz` (Windows: `.zip`, via
`scripts\run_official.ps1 -Clean`).

- `--clean` first moves this machine's earlier runs and archives to `results/scratch/old_runs/`.
- `--sudo-ncu` runs only Nsight Compute as root, which GPU counters require.
- Other options: `--dry-run` prints the plan, `--phases verify,headline` runs a subset, and
  `--resume <folder>` continues an interrupted run.

Expect 1.5–3 h in total. Most of that is `cpu_ref` at 2048² and 4096², plus the ablation sweeps.

The grading guidelines require: a runtime or speedup plot across sizes; a before/after comparison
of at least one optimization; a statement of whether timings include transfers; profiler evidence;
correctness against a trusted reference with a stated tolerance; and a documented setup.

## 1. Measurements

| Phase | Experiment | What it measures | Report output |
|---|---|---|---|
| build | `ctest` | unit tests and conformance of every implementation vs `cpu_ref` (128²) | sentence + pass count (Correctness) |
| verify | `baseline_verify` | every implementation (default knobs) vs `cpu_ref`, 128²/256², steps 1 and 10, pass/fail | **Table: correctness** (max abs, RMSE, mass diff, tolerance, PASS) |
| verify | `tolerance_calibration` | error growth vs `cpu_ref` over steps 1…100, every implementation | **Table: tolerance calibration** (official version of the draft table); error-growth figure |
| verify | `fft_accuracy` | `gpu_fft` fp32/fp64 vs `gpu_naive` error growth | lines in the error-growth figure |
| verify | `precision_accuracy` *(new)* | FP32/16/8/4 × `accum` × `format` and the four `gpu_all` variants: error at steps 1/10/30/100 | x-axis of the **precision speed-vs-error** figure |
| headline | `all_defaults` *(new)* | `cpu_ref` + all 11 GPU implementations at default knobs (`gpu_all`: fft/spatial × fp32/fp16), 128²…4096², in **one** run; total and per-stage times, Gtaps/s, `check_max_abs` vs `gpu_naive` | **Fig: runtime vs size**, **Fig: speedup vs `gpu_naive`** (total and compute-only), **Fig: stage breakdown**, **Table: headline ms/step + speedups**, baseline table (cpu vs naive) |
| render | `demo_render` | `gpu_naive` 512² × 300 GIF; `cpu_ref` vs `gpu_naive` 128² × 30 | demo GIF for the presentation |
| render | `render_gallery` *(new)* | `gpu_fft` 1024² × 600 demo GIF; every implementation from the same 256² start, PNGs at 0/30/100/300 + float dumps | **Fig: visual gallery** (frames + \|impl − cpu_ref\| maps), **Fig: mass vs step** |
| profile | `profile_*` via nsys | per-step kernel time split, launch counts, memcpy count/bytes/time, NVTX stages | **Fig/Table: where the time goes** per implementation |
| profile | `profile_*` via ncu `--set full` | one step's conv kernels (`gpu_all`: `all_spectral_mul` and `all_conv_spatial_*`; its cuFFT kernels are in nsys): duration, instructions, DRAM/L2/L1 throughput, hit rates, sectors per request, pipe utilization, occupancy, registers | **Table: Nsight Compute metrics** (bottleneck explanation per optimization) |
| ablation | `all_combined` | `gpu_all` variants vs `gpu_naive` and the best `gpu_tiled` / `gpu_fft` settings (30 steps × 3) | combined-optimization paragraph: which pairs of optimizations amplify each other (residency + FFT) |
| ablation | `resident` | `pinned` × `transfer_every` | resident paragraph: transfer share removed, Amdahl bound |
| ablation | `coalesced` | `block` × `halo_pad` (+ `ldg` in verify) | coalesced paragraph + ncu sectors/request |
| ablation | `tiled` | `coarsen` × `fuse_src` | tiled ablation figure |
| ablation | `zeroskip` | `mode` = spans / compact / branch | zero-skip paragraph: speedup vs the 1.43× tap-count bound |
| ablation | `fft` | `fft_prec` × `input` × `inv_batch` | FFT ablation table |
| ablation | `precision` | `accum` × `format`, size sweep | y-axis of the precision speed-vs-error figure; transfer time vs bit width |
| ablation | `block_sweep` *(new)* | block shape (8×8 … 64×4) for naive / coalesced / zeroskip / fp32 at 1024² and 2048² | thread-mapping figure (CUDA design criterion) |
| extra | `baseline_sweep`, `crosscheck_chakazul` | (subset of `all_defaults`; `cpu_ref` self-check) | only if time allows |

Recorded for every run: `env.json` (GPU, driver, CUDA, compiler flags, git hash, GPU processes),
`nvidia-smi -q`, CPU/OS/power plan, `lenia info`, and a 1 s GPU clock/temperature/power/throttle
log (`env/gpu_monitor_*.csv`). The log is used to explain noisy repeats or throttling.

## 2. Derived metrics (computed in analysis, from `bench.csv`)

- Median ms/step ± std over repeats. Speedup = median(baseline) / median(variant), at the same size and
  from the same run.
- **Total** speedup (includes H2D/D2H, as the harness times them) and **compute** speedup
  (`conv_ms + growth_ms`) side by side. This answers "do timings include transfers?" explicitly.
- Transfer share = (h2d + d2h) / total, and the Amdahl bound it implies for convolution-only optimizations.
- Throughput: Mcells/s and equivalent Gtaps/s (22,383 full-box taps per cell for every implementation).
- From ncu: achieved vs peak bandwidth and instruction counts per implementation.

## 3. Figures and tables for the report (target 4–6 pages)

1. **Table: environment** (from `env/`).
2. **Table: correctness** (`baseline_verify`) + **tolerance calibration** (`tolerance_calibration`).
3. **Fig 1: runtime vs grid size**, log-log, every implementation + `cpu_ref` (`all_defaults`).
4. **Fig 2: speedup over `gpu_naive`**, total (solid) and compute-only (dashed) (`all_defaults`).
5. **Fig 3: stage breakdown** at 2048²: H2D / conv / growth / D2H per implementation.
6. **Table: headline** at 4096² (and 512²): ms/step, speedup vs `gpu_naive` and `cpu_ref`, Gtaps/s.
7. **Table: Nsight Compute** metrics of each conv kernel; nsys kernel/memcpy split.
8. **Fig 4: ablations**, small multiples, one panel per optimization.
9. **Fig 5: accuracy**, max-abs error vs step (log) + precision speed-vs-error scatter.
10. **Fig 6: rendered output**: gallery at step 300 with difference maps; mass vs step.

Presentation: `render_gallery` task0 GIF (`gpu_fft`, 1024²) as the live-looking demo, the
`cpu_ref`/`gpu_naive` side-by-side, and Figs 1–3.

## 4. Known limitations to state in the report

- FP8 needs sm_89+ and FP4 needs sm_100+. The RTX 5080 (sm_120) supports both. On older GPUs
  these rows are `UNSUPPORTED`.
- `gpu_all` with `conv=fft, prec=fp16` exceeds the FP16 tolerance (about 2.5e-2 at step 10 against
  a 1e-2 tolerance). The four `gpu_all` variants are therefore compared report-only. The default
  (`fft`, `fp32`) passes the FP32 check in `baseline_verify`.
- `gpu_fft` with fp64 at 4096² may be `OOM_SKIPPED` on small GPUs.
- Lenia is chaotic, so cell-wise comparisons are only meaningful up to about 20 steps. Longer horizons
  are compared by mass.
- ncu needs GPU counter access: on Linux, root (`--sudo-ncu`); on Windows, Administrator or the
  NVIDIA Control Panel setting. Without it the profile phase records `NO_PERMISSION` and only nsys
  evidence is available.
