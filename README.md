# Lenia aquarium on CUDA: GPU optimization benchmark (CPE393)

A CUDA benchmark of the multi-channel **Lenia "aquarium"**: a continuous cellular automaton on a 2D
periodic grid with 3 channels, 15 multi-ring kernels (radius up to 24 cells, 49x49 boxes) and
dt = 1. Every GPU optimization is a separate implementation. It is verified against a trusted CPU
reference and benchmarked against a naive GPU baseline on identical inputs.

| Implementation | Owner | Status |
|---|---|---|
| `cpu_ref`: single-thread double-precision reference (1st baseline) | base | done |
| `gpu_naive`: 1 thread/cell, AoS global memory, H2D/D2H every step (2nd baseline) | base | done |
| `gpu_fft`: cuFFT circular convolution (R2C ×3, real-spectrum multiply, batched C2R), see [docs/gpu_fft.md](docs/gpu_fft.md) | New | done |
| Shared-memory tiled 2D convolution | Poysian | done |
| Warp-coherent zero-weight skipping | Hikaru | done |
| FP32/FP16/FP8/FP4 precision | Hikaru | done |
| `gpu_resident`: persistent VRAM residency across steps (same AoS kernels) | Wan | done |
| `gpu_coalesced`: coalesced planar SoA, warp-aligned blocks, aligned halo-pad | Wan | done |
| `gpu_all`: combined optimization | @all | done |

## Model

Parameters and creatures are copied verbatim from Chakazul's `found/233.json` into
[presets/aquarium.json](presets/aquarium.json): `R = 24`, `T = 1`, polynomial kernel core and growth.
For kernel k with coupling `c = [src, dst]`:

- kernel: `D = |(dx,dy)|/R`, nonzero only for `D < r_k`; `Br = B·D/r_k`;
  `K = (4x(1-x))^4 · b[min(floor(Br), B-1)]` with `x = Br mod 1`; normalized to sum 1;
  box half-width `rb_k = ceil(r_k·R)` (13..24)
- potential `U_k = K_k ∗ A_src` (periodic), growth `G_k = 2·max(0, 1-(U_k-m_k)²/(9 s_k²))⁴ - 1`
- update: `A_c ← clip(A_c + dt·Σ_{k: dst=c} h_k G_k / Σ_{k: dst=c} h_k, 0, 1)`

Work per cell and step: 22,383 taps over the full boxes (15,592 of them nonzero, 69.7%).

## Baselines

**`cpu_ref`** is single-threaded and double precision. It is the correctness reference and the CPU
speedup denominator. It loops over the full box of every kernel with periodic wrap: no zero skip,
no threads, no SIMD intrinsics, no FFT, no fast-math. The loops are ordered so the compiler can
pipeline independent cells, while every cell still sums its taps in the fixed (dy, dx) order.

**`gpu_naive`** is the denominator for every GPU optimization. The state is **host-owned** in
pageable memory, so every step does the following:

1. H2D copy of the full AoS state;
2. 15 × `conv_naive`, one thread per cell over the full box, with weights and state read from plain
   global memory through stride-3 AoS reads, writing one float `U` plane per coupling;
3. `growth_update`, which sums `dt·h·G(U)` per channel, then updates and clips;
4. D2H copy.

It uses FP32. The block shape is the knob `block` (default `16x16`). Kernel weights are uploaded once.
Optimizations subclass it and override one stage hook (`conv_stage`, `upload_state`/`download_state`, ...),
or implement `Simulator` directly. See [docs/ADDING_AN_IMPLEMENTATION.md](docs/ADDING_AN_IMPLEMENTATION.md)
and the copy-me skeleton in `src/impls/_template/`.

## Requirements

- CUDA toolkit ≥ 12.0 (developed with 13.3), CMake ≥ 3.24, a C++17 compiler
  (Windows: MSVC from Visual Studio 2022/2026; Linux: gcc)
- Any CUDA GPU. The GPU arch defaults to `native`; set `-DCMAKE_CUDA_ARCHITECTURES=86` (etc.) to build for another machine.
- Python 3 + matplotlib (+ numpy for the cross-check), for analysis scripts only

## Build and test

Windows, from an **"x64 Native Tools Command Prompt for VS"** (or after running `vcvars64.bat`).
Use Visual Studio's CMake/Ninja or a standalone install, not the MSYS2 ones: nvcc needs MSVC.

```
cmake --preset win-release
cmake --build --preset win-release
ctest --preset win-release
```

Alternatively, use the Visual Studio generator (multi-config) without a developer prompt:
`cmake -S . -B build/vs -G "Visual Studio 17 2022" -A x64` (or `"Visual Studio 18 2026"`), then
`cmake --build build/vs --config Release` and `ctest --test-dir build/vs -C Release`.

Linux (no root needed):

```
cmake --preset linux-release && cmake --build --preset linux-release -j && ctest --preset linux-release
```

## Run

Run everything from the repository root, because preset and experiment paths are relative to it.

```
build/win-release/lenia list                          # registered implementations and their knobs
build/win-release/lenia info                          # device, build flags, kernel table (rb, taps, sums)
build/win-release/lenia run experiments/smoke.json    # ~30 s sanity check of everything
build/win-release/lenia run <experiment.json> [--out <dir>]
```

`lenia run` is the only way to verify, benchmark or render. Results go to
`results/scratch/<name>_<YYYYmmdd-HHMMSS>/`:

| File | Content |
|---|---|
| `experiment.json`, `env.json` | the exact experiment file; device/build/CPU/OS, free GPU memory and GPU processes at start |
| `bench.csv` | one row per repeat (identity, knobs, status, stage times, throughput, check) |
| `verify.csv` | one row per (impl, knobs, size, checkpoint): max/mean abs, RMSE, mass diff, NaN count, pass |
| `render.csv`, `*.gif`, `*.png`, `*.bin` | mass/max per recorded step, animation, snapshots, raw float32 dumps |
| `log.txt` | console log |

Copy official runs to `results/official/<machine>/` and commit them (what to commit and what to
check first: [results/official/README.md](results/official/README.md)). `results/scratch/` is git-ignored.

### Shipped experiments

| File | Purpose |
|---|---|
| `smoke.json` | all implementations, 128², a few steps |
| `baseline_verify.json` | all implementations vs `cpu_ref`, 128² and 256², steps 1 and 10. A non-zero exit code means failure. |
| `tolerance_calibration.json` | error growth vs `cpu_ref` over steps 1…100 (report only) |
| `baseline_sweep.json` | size sweep 128²…4096², canonical scenario `tiled:mix` |
| `demo_render.json` | GIF/PNG of `tiled:mix` (`gpu_naive` 512² × 300 steps), plus `cpu_ref` vs `gpu_naive` at 128² × 30 steps for a side-by-side look |
| `profile_naive.json` | small GPU-only run (512², 5 steps) for the profiling scripts |
| `resident.json` | verify (128²–256²) + size sweep (128²–4096²) of `gpu_resident` vs `gpu_naive` |
| `coalesced.json` | verify (128²–256²) + size sweep (128²–4096²) of `gpu_coalesced` vs `gpu_naive` |
| `profile_resident.json` | small GPU-only run (512², 5 steps) for profiling `gpu_resident` |
| `profile_coalesced.json` | small GPU-only run (512², 5 steps) for profiling `gpu_coalesced` |
| `fft.json` | verify (128²–256², every knob combination) + size sweep (128²–4096²) of `gpu_fft` vs `gpu_naive` |
| `fft_accuracy.json` | error growth of `gpu_fft` (fp32/fp64 FFT) and `gpu_naive` vs `cpu_ref`, steps 1…100 (report only) |
| `profile_fft.json` | small GPU-only run (512², 5 steps) for profiling `gpu_fft` |
| `crosscheck_chakazul.json` | dumps for `scripts/crosscheck_chakazul.py` (validates `cpu_ref` itself) |
| `all_defaults.json` | headline: `cpu_ref` + every GPU implementation at default knobs (and all four `gpu_all` variants) in one run, 128²…4096² |
| `all_combined.json` | `gpu_all` (fft/spatial × fp32/fp16) vs `gpu_naive` and the best `gpu_tiled` / `gpu_fft` settings |
| `precision_accuracy.json` | FP32/16/8/4 × `accum` × `format` and the `gpu_all` variants: error vs `cpu_ref` at steps 1/10/30/100 (report only) |
| `block_sweep.json` | thread-block shape sweep for `gpu_naive` / `gpu_coalesced` / `gpu_zeroskip` / `gpu_fp32` at 1024²–2048² |
| `render_gallery.json` | `gpu_fft` 1024² × 600 demo GIF, plus every implementation from the same 256² start (PNGs + dumps at 30/100/300) |
| `profile_tiled.json`, `profile_zeroskip.json`, `profile_precision.json`, `profile_all.json` | small GPU-only runs (512², 5 steps) for profiling those implementations |

### Official run (everything for the report, one command)

```
powershell -ExecutionPolicy Bypass -File scripts\run_official.ps1 -Clean     # Windows (finds MSVC itself)
scripts/run_official.sh --clean --sudo-ncu                                     # Linux
```

This builds Release from scratch and runs `ctest`. It then runs the verify, headline, render, Nsight
profile (nsys + ncu) and ablation experiments, writes everything to `results/official/<machine>/<stamp>/`
with a `SUMMARY.md`, and archives it under `results/scratch/`. Options:

- `--clean` / `-Clean` moves this machine's earlier runs and archives to `results/scratch/old_runs/` (git-ignored).
- `--sudo-ncu` (Linux) runs only Nsight Compute as root, which GPU counters require, and asks for the password once at the start.
- `--dry-run`, `--phases verify,headline` and `--resume <folder>` print the plan, run a subset, or continue an interrupted run.

Over SSH, run it inside `tmux`. See [docs/benchmark_plan.md](docs/benchmark_plan.md) for what each
experiment feeds in the report.

**Analysis.** [scripts/analyze_official.ipynb](scripts/analyze_official.ipynb) reads the newest run in
`results/official/<machine>/` and writes every report figure to `docs/report/figures/` (PDF + PNG) and
every table to `docs/report/tables/` (CSV + booktabs `.tex`, plus `key_numbers.json`):

```
uv run --with-requirements scripts/requirements-analysis.txt jupyter lab scripts/analyze_official.ipynb
uv run --with-requirements scripts/requirements-analysis.txt jupyter nbconvert --to notebook --execute --inplace scripts/analyze_official.ipynb
```

### Experiment files

Each file holds shared `defaults` plus a list of `tasks`, and each task inherits the defaults. Unknown keys,
implementations or knobs are errors reported before anything runs.

```json
{
  "name": "example",
  "defaults": { "preset": "presets/aquarium.json",
                "scenario": { "type": "tiled", "creature": "mix", "spacing": 128 },
                "sizes": [128, 256] },
  "tasks": [
    { "type": "verify", "impls": ["all"], "reference": "cpu_ref", "checkpoints": [1, 10], "tolerance": "auto" },
    { "type": "bench", "impls": ["cpu_ref"], "steps": 100, "warmup_runs": 1, "warmup_steps": 10, "repeats": 5,
      "knobs": { "<impl>": { "<knob>": ["v1", "v2"] } },
      "cpu_limits": { "steps_by_size": { "256": 10, "1024": 3 }, "max_repeats_large": 3, "large_from": 1024 },
      "gpu_limits": { "steps_by_size": { "2048": 30, "4096": 10 } },
      "check_against": "gpu_naive" },
    { "type": "render", "impl": "cpu_ref", "steps": 200,
      "gif": { "every": 2, "max_dim": 512, "delay_cs": 4 }, "png_at": [0, 200], "dump_at": [200] }
  ]
}
```

- **scenario**: `{"type":"tiled","creature":"mix|limus|gyrans|lithos","spacing":128}` (a lattice, cycling
  creatures by tile index), `{"type":"centered","creature":"limus"}`, or
  `{"type":"soup","seed":1,"density":0.5,"region":0.5}`. The string form `"tiled:mix,spacing=128"` also works.
  Generation is deterministic, uses its own RNG, and gives every implementation the identical initial state.
- **tolerance**: `"auto"` uses the default for the implementation's precision (FP64 1e-9, FP32 1e-4,
  FP16 1e-2, BF16 5e-2, FP8/FP4 report-only). A number overrides it, and `"report"` never fails.
- **knobs**: each knob takes a list, and the harness runs the cartesian product × sizes.
- **cpu_limits / gpu_limits**: cap steps and repeats per size for CPU or GPU implementations, so sweeps
  finish in reasonable time. The largest `steps_by_size` key ≤ size applies. `max_size` writes
  `SKIPPED_LIMIT` rows above it. Every GPU implementation gets the same caps, so GPU-vs-GPU comparisons
  stay like for like.
- **check_against**: compares each final state with that implementation's at the same step count. A GPU
  reference is re-run for other step counts (e.g. the CPU's capped steps), so `check_max_abs` is filled in
  for every row.

## Benchmark methodology

- **Same inputs and the same math.** One preset, one kernel bake (double, normalized; GPUs get float copies),
  one `lenia_math.h`, and a host-generated deterministic initial state for everyone.
- **Timed run.** The wall clock covers `set_state → step(S) → get_state` (synchronized), so **`total_ms` and
  `per_step_ms` include host↔implementation transfers**. Per-stage times are reported separately:
  `h2d_ms`, `conv_ms`, `growth_ms`, `d2h_ms`, `other_ms`, with `compute_ms = conv_ms + growth_ms`. GPU stages use
  cudaEvents. `cpu_ref` uses a wall clock, and its float↔double conversion is counted as `other_ms`.
- **Repeats.** There are `warmup_runs` untimed runs of `min(steps, warmup_steps)` steps, then `repeats` timed runs.
  The console prints the median ± std and the speedups vs `cpu_ref` and `gpu_naive`. The CSV keeps every repeat.
- **Throughput.** `Mcells_per_s = nx·ny·S / t`. `Gtaps_per_s = nx·ny·S·22383 / t` counts full-box taps, which
  is the same work definition for every implementation, including ones that skip zeros.
- **Memory.** Implementations check `cudaMemGetInfo` before allocating. A size that doesn't fit writes
  `status=OOM_SKIPPED` and the sweep continues, so the same 128²…4096² file runs on any GPU.
- **Release builds only.** The harness warns on Debug builds. `env.json` records the compiler, flags, CUDA
  arch, git hash and the GPU processes at start.
- **Machine noise.** Run laptops on AC power in high-performance mode with other GPU apps closed. On shared
  servers, check `nvidia-smi` first. Official tables come from **one** designated machine, with the baselines
  re-run there. FP8/FP4 results from other GPUs go in separate per-device tables.
- **Profiling.** `scripts/profile_nsys.{ps1,sh} <experiment.json>` records an NVTX + CUDA API timeline and needs
  no admin rights. `scripts/profile_ncu.{ps1,sh} <experiment.json> [kernel_regex]` needs GPU counter access
  (`ERR_NVGPUCTRPERM` → the script prints the fix).
- **Plots.** `python scripts/plot_bench.py <result dir>` draws runtime vs size, speedups and the stage breakdown,
  and writes `bench_summary.csv`.

## Correctness

- **The reference itself.** `scripts/crosscheck_chakazul.py` re-implements Chakazul's `LeniaNDKC.py` FFT
  algorithm (numpy, float64) and replays `cpu_ref`'s dumps. Result on the development machine:
  RLE decode and placement are **identical**, and the max difference is **2.98e-8** through step 50 on
  `tiled:mix` 256². That figure is just float32 storage rounding of the dumps.
- **Unit tests** (`ctest`) cover:
  - RLE decoding against Chakazul's decoder (dims and byte sums);
  - the kernel bake: sums equal 1, support stays inside `r·R`, symmetry, tap counts;
  - growth, scenarios and determinism;
  - CPU invariants: values stay in [0,1] and finite, an empty world stays empty, results are periodic
    translation-equivariant (bit-exact), and 1 step matches a separate naive per-cell re-derivation (exact);
  - experiment schema validation;
  - `test_conformance`: **every registered implementation** vs `cpu_ref` at 128², steps 1 and 10;
  - `test_gpu_fft`: every valid `gpu_fft` knob combination vs `gpu_naive` (U planes on square /
    non-square / odd-width grids, a delta-function kernel check, one full step, knob validation).
- **GPU tolerance.** A GPU implementation is checked against `cpu_ref` (double) at short horizons, steps 1
  and 10, on small grids (≤ 256²). Lenia with dt = 1 and clipping is chaotic, so errors grow with the step
  count. `tolerance_calibration.json` measured this growth for `gpu_naive` (FP32) vs `cpu_ref`, `tiled:mix`
  (128² and 256² gave identical maxima):

  | Step | 1 | 2 | 5 | 10 | 20 | 50 | 100 |
  |---|---|---|---|---|---|---|---|
  | max_abs | 2.4e-6 | 3.7e-6 | 8.0e-6 | 1.8e-5 | 7.1e-5 | 3.6e-4 | 1.8e-4 |
  | rel. mass diff | 3e-8 | 1e-7 | 1e-7 | 2e-7 | 7e-7 | 2e-6 | 5e-6 |

  **The official checkpoints are steps 1 and 10, with an FP32 tolerance of 1e-4** (5.5× headroom at step 10).
  Beyond about 20 steps, single-cell differences reach that size even though the mass agrees to ~1e-6.
  Grids beyond 256² use `gpu_naive` as the reference (`check_against`). A deliberately tight tolerance
  (1e-7) makes `lenia run` exit with code 1.

## Development results (not official)

### Profile of `gpu_naive` (RTX 3050 Ti Laptop, sm_86; `profile_naive.json`, 512²)

- **Nsight Systems:** 15 `conv_naive` launches per step plus 1 `growth_update`. Conv is 99.7% of GPU
  kernel time and growth 0.3%. H2D and D2H are about 0.4–0.5 ms each.
  NVTX ranges are host-side: the blocking D2H waits for the queued kernels, so the `download` *range* looks
  long. The stage columns in `bench.csv` come from cudaEvents and are the right numbers to read.
- **Nsight Compute (`conv_naive`):**
  - **Not DRAM-bound.** DRAM throughput is about 1% and the L1 hit rate 99% (neighbouring threads reuse the
    same rows).
  - **The integer/ALU pipe is the busiest, at 76%.** Index math and the periodic wrap run on every tap.
    SM throughput is 76% and IPC 2.7.
  - **Uncoalesced AoS loads.** Only 9.3 of each 32-byte sector is used, and 65% of sectors are excess.
    ncu estimates a 32–40% speedup from fixing the access pattern.

  So the coalescing/SoA, tiling (halo in shared memory, no per-tap wrap) and constant-memory/zero-skip
  optimizations each have a concrete target.

### Baseline timings

Development laptop: AMD Ryzen 7 5800H (`cpu_ref`, single thread, MSVC 19.51 `/O2 /fp:precise`) and RTX 3050 Ti
Laptop 4 GB (`gpu_naive`, CUDA 13.3), Windows 11 (WDDM). `tiled:mix`, median of the timed repeats.
`baseline_sweep.json`, run `20261127-143219`. `gpu_naive` steps: 100 (30 at 2048², 10 at 4096²) × 5 repeats.

| Grid | `cpu_ref` ms/step | `gpu_naive` ms/step (total) | `gpu_naive` compute (conv+growth) | H2D+D2H share | Speedup (total) | `check_max_abs` cpu vs gpu |
|---|---|---|---|---|---|---|
| 128² | 197.9 ± 49.5 | 4.53 ± 0.12 | 4.11 | 7.7% | 43.7× | 7.1e-5 (20 steps) |
| 256² | 606.6 ± 17.8 | 14.52 ± 0.39 | 13.62 | 5.8% | 41.8× | 1.8e-5 (10) |
| 512² | 2,508 ± 25 | 56.31 ± 0.22 | 54.27 | 3.5% | 44.6× | 8.2e-6 (5) |
| 1024² | 10,214 ± 125 | 223.9 ± 1.3 | 217.5 | 2.8% | 45.6× | 5.1e-6 (3) |
| 2048² | 41,286 ± 2,139 | 898.5 ± 0.8 | 874.6 | 2.6% | 46.0× | 3.7e-6 (2) |
| 4096² | 175,383 (median of 3) | 3,728 ± 13 | 3,657.5 | 1.8% | 47.0× | 2.4e-6 (1) |

- **Throughput.** `gpu_naive` sustains about 100–105 G taps/s (80 at 128², where the 16×16-block grid is
  too small to fill the GPU). `cpu_ref` sustains about 2.3–2.8 G taps/s. Both scale linearly with cell count.
- **Where the GPU time goes.** Conv is 91–98% of a naive step. Growth/update is under 0.3%. The H2D+D2H
  round trip costs 7.7% at 128² and 1.8% at 4096². The residency optimization can therefore save at most
  that share, while the conv optimizations target the rest.
- **CPU noise.** `cpu_ref` ran 15–25% slower here than in a CPU-only sweep on the same laptop (e.g. 8.4 s
  vs 10.2 s at 1024²), because the CPU and GPU share the laptop's power and thermal budget. One 4096² CPU
  repeat took 468 s against 155–175 s for the others, which explains the large std; the median is
  unaffected. For official numbers, run on AC power in high-performance mode with nothing else running,
  and consider separate CPU and GPU sweeps.
- **Duration.** The whole sweep takes about 35 min, most of it the CPU at 2048² and 4096².
- **Demo render.** `gpu_naive` at 512² × 300 steps: all 16 creatures survive and move, and lithos is
  stationary as expected. At 128² × 30 steps, `cpu_ref` and `gpu_naive` differ by at most 1.2e-4
  (mean 3e-7), so they are visually identical.

### `gpu_resident` and `gpu_coalesced` (Colab Tesla T4, sm_75, CUDA 13.0)

Both implementations pass `ctest` (`test_conformance`) and `verify` at 128²–256² (steps 1 and 10) with
bit-exact agreement (`check_max_abs = 0`) against `gpu_naive`. Median ms/step on `tiled:mix`
(`experiments/resident.json`, `experiments/coalesced.json`; 100 steps at 128²–512², 50 at 1024²,
20 at 2048², 10 at 4096²):

| Grid | `gpu_naive` (ms/step) | `gpu_resident` (`pinned=false, te=0`) | `gpu_resident` H2D+D2H cut | `gpu_coalesced` (`32×8, halo_pad=false`) | `gpu_coalesced` (`32×8, halo_pad=true`) | `gpu_coalesced` speedup (total / `conv`) |
|---|---|---|---|---|---|---|
| 128² | 2.634 / 2.460 | 2.368 (1.04×) | 88× | 2.134 (1.23×) | 1.442 | **1.83×** / 1.98× |
| 256² | 8.977 / 8.255 | 7.982 (1.03×) | 88× | 7.508 (1.20×) | 5.030 | **1.79×** / 1.87× |
| 512² | 35.38 / 32.01 | 31.96 (1.00×*) | 78× | 27.14 (1.30×) | 18.01 | **1.96×** / 2.05× |
| 1024² | 137.3 / 135.2 | 132.4 (1.02×) | 43× | 108.9 (1.26×) | 73.32 | **1.87×** / 1.95× |
| 2048² | 549.0 / 544.3 | 527.2 (1.03×) | 19× | 440.0 (1.25×) | 294.7 | **1.86×** / 1.94× |
| 4096² | 2,212 / 2,228 | 2,154 (1.03×) | 9.4× | 1,784 (1.24×) | 1,198 | **1.85×** / 1.92× |

*(Baseline column lists `gpu_naive` from the `coalesced` / `resident` sweeps respectively; each speedup uses its own sweep's `gpu_naive` baseline. \*At 512², T4's 70 W boost clock settled ~4% lower during later series in `resident.json`.)*

- **`gpu_resident` (`nsys`, 512² × 5 steps + 1 warmup):** reduces PCIe transfers from 7 H2D / 6 D2H + 24
  `cudaEventSynchronize` calls to 3 H2D / 2 D2H (weights + 1 warmup + 1 timed run) and 0 mid-step syncs.
  Because `conv_naive` dominates (~95% of step time), standalone speedup follows Amdahl's Law (~1.03–1.04×).
  Pinned staging cuts DMA time 3×, but for one-shot boundary transfers (`transfer_every=0`) the host copy
  into pinned memory offsets it; pinned only wins under per-step transfers (`transfer_every=1`).
- **`gpu_coalesced` (`ncu --set full`, kernel 0 @ 512², locked 585 MHz):** `conv_soa_padded` (`32×8`,
  `ldg=false`, `halo_pad=true`) drops duration from **4.97 ms → 2.91 ms**, executed instructions from
  **285.5 M → 77.8 M** (3.67× fewer), L2 active cycles by **5.4×**, and DRAM active cycles by **2.8×**,
  while raising L1/TEX hit rate from 98.61% → 99.45% and memory-pipe utilization from 52.1% → 89.0%.
  `pack_halo_soa` adds only 0.033 ms/step (0.1% of GPU time). Explicit `__ldg` was slower than plain
  `__restrict__` across all tested configurations on Turing (`sm_75`), so `ldg` defaults to `false`.

Official numbers will come from the designated benchmark machine (not chosen yet), using the same
experiment files.

## Credits

- Lenia and the aquarium creatures: Bert Wang-Chak Chan (Chakazul), https://github.com/Chakazul/Lenia
  (MIT License). Reference: B. W.-C. Chan, *Lenia and Expanded Universe*, ALIFE 2020, arXiv:2005.03742.
- Third-party headers (nlohmann/json, gif-h, stb_image_write): see [third_party/README.md](third_party/README.md).
