# cuFFT Circular Convolution (`gpu_fft`)

**Source:** `src/impls/gpu_fft/gpu_fft.cuh`, `src/impls/gpu_fft/gpu_fft.cu`
**Registry ID:** `gpu_fft`
**Experiments:** `experiments/fft.json`, `experiments/fft_accuracy.json`, `experiments/profile_fft.json`
**Tests:** `tests/test_gpu_fft.cpp` (plus the automatic `test_conformance`)
**Plan:** `docs/gpu_fft_plan.md`

---

## 1. Motivation

The `aquarium` preset convolves 3 channels with 15 kernels of radius up to 24 cells. That is
22,383 full-box taps per cell and step, and the conv is 91–98% of a `gpu_naive` step. Spatial
cost grows as O(N·R²). An FFT convolution costs O(N log N) per transform, whatever the kernel
radius.

`gpu_naive` already computes a **periodic cross-correlation**: it wraps indices with
`wrap_once`. Over the full nx × ny grid, a circular FFT convolution therefore gives the same
`U_k`, up to rounding. It is not an approximation. `validate_model_for_grid` guarantees that
every kernel box fits in the grid, so no tap aliases onto another.

The project plan listed "cuFFT (cuBLAS)". cuBLAS was dropped: FFT convolution does not need
it, and it is not an approved dependency. cuFFT is already linked.

---

## 2. Math

For coupling k, with c = [src, dst]:

```
U_k[y][x] = Σ_{dy,dx} w_k[dy][dx] · A_src[(y+dy) mod ny][(x+dx) mod nx]       (naive, correlation)
          = IFFT( FFT(A_src) · Khat_k )
Khat_k    = FFT(K_k) / (nx·ny),   K_k[(-dy) mod ny][(-dx) mod nx] = w_k[dy][dx]
```

- **Correlation vs. convolution.** An FFT product computes a convolution. Placing the weights at
  the negated offsets turns it into naive's correlation.
- **Normalization.** cuFFT transforms are unnormalized, so the `1/(nx·ny)` factor is folded into
  the kernel spectra once at init.
- **Real spectra.** The bake computes `D = sqrt(X² + Y²)`, so every kernel is point-symmetric
  bit for bit (`w(-d) == w(d)`). Its DFT is therefore purely real. `init` checks the symmetry on
  the host for every kernel. When it holds, only the real part is stored (one float per bin
  instead of two), and the multiply becomes complex × real. On the GPU, the measured
  max |Im Khat| must be below 1e-12, otherwise init throws. Non-symmetric kernels fall back to
  full complex spectra automatically.
- **Kernel spectra precision.** The spectra are always computed in **double** on the GPU
  (`cufftExecD2Z`), then cast to the per-step precision. This happens once per `init` and is not
  timed.

---

## 3. Design and isolation

`GpuFft` subclasses `GpuNaive` and overrides:

- `init()`: parses and validates the knobs, checks kernel symmetry, creates the cuFFT plans with
  `cufftSetAutoAllocation(0)` to learn their exact workspace sizes, resolves `inv_batch=auto`,
  then calls `GpuNaive::init`. This override is needed because the base's memory check calls
  `extra_device_bytes()` *before* `init_extra()`.
- `extra_device_bytes()`: buffers plus the shared cuFFT workspace, so `OOM_SKIPPED` is accurate.
- `init_extra()`: allocates the buffers and the single workspace (`cufftSetWorkArea` on every
  plan), and bakes the spectra. The bake borrows `d_U_` as scratch, since `d_U_` is overwritten
  every step anyway.
- `conv_stage()`: the FFT pipeline below.
- `knob_string()`: the **resolved** knobs. `auto` never reaches the CSV.

Inherited unchanged: the host-owned AoS state, H2D + D2H every step, `growth_update`, the
cudaEvent stage timers and the NVTX `upload/conv/growth/download` ranges. All cuFFT plans run
on stream 0, inside the inherited `conv` timer.

### Per-step pipeline (inside `conv_ms`)

H = ny·(nx/2+1) half-spectrum bins.

| NVTX range | fp32 strided (default) | fp32 planar | fp64 |
|---|---|---|---|
| `fft_pack` | none | `fft_deinterleave<float>`: AoS → 3 planes | `fft_deinterleave<double>`: AoS → 3 double planes |
| `fft_fwd` | 1 × `cufftExecR2C`, batch 3, straight from AoS `d_cur_` (istride 3, idist 1) | 1 × R2C, batch 3, contiguous | 1 × `cufftExecD2Z`, batch 3 |
| `spectral_mul` | per chunk of b kernels: `P_j = S_src(k)·Khat_k` (one thread per bin, the 3 source bins loaded once) | same | same, in double |
| `fft_inv` | 1 × `cufftExecC2R`, batch b, **directly into `d_U_ + k0·cells`** | same | 1 × `cufftExecZ2D`, batch b, into double scratch |
| `fft_narrow` | none | none | double → float `d_U_` planes |

With the defaults (b = 15), one step runs **2 cuFFT executions plus 1 multiply kernel** for the
conv stage, where `gpu_naive` runs 15 conv kernels.

---

## 4. Knobs

| Knob | Values | Default | Description |
|---|---|---|---|
| `block` | `<bx>x<by>` | `16x16` | inherited. For the helper kernels, `bx·by` is the 1D threads per block |
| `fft_prec` | `fp32` \| `fp64` | `fp32` | per-step FFT precision. State, U planes and growth stay FP32, so `precision()` is FP32 (tolerance 1e-4) |
| `input` | `auto` \| `strided` \| `planar` | `auto` | `auto` means strided for fp32 and planar for fp64. `fp64` + `strided` gives `UNSUPPORTED` (D2Z needs double input) |
| `inv_batch` | `auto` \| `1..15` | `auto` | inverse FFTs per `cufftExec`. `auto` picks the largest batch that fits device memory (with the shared workspace). Explicit values are strict and give `OOM_SKIPPED` if they don't fit |

```
build/win-release/lenia run experiments/fft.json
```

### Device memory beyond the naive base (84 B/cell)

Approximate bytes per cell (H ≈ N/2), with real spectra:

| Buffer | fp32 | fp64 |
|---|---|---|
| planar input (planar / fp64 only) | 12 | 24 |
| source spectra S (3 × H complex) | 12 | 24 |
| kernel spectra (15 × H real) | 30 | 60 |
| products P (b × H complex) | 4·b | 8·b |
| Z2D scratch (fp64 only) | none | 8·b |
| cuFFT workspace (one shared area) | max over forward, inverse and the init-only bake D2Z plan | same |

The init-only bake plan's workspace is part of the shared area on purpose. Without it,
`inv_batch=auto` filled memory up to the limit, and the bake then failed with `OOM_SKIPPED` at
4096² (found and fixed during the first sweep).

At 4096² (1 B/cell = 16 MiB), fp32 strided with b = 15 adds about 1.6 GiB plus workspace, and
b = 1 adds about 0.7 GiB. On a 4 GB GPU, `auto` therefore picks a smaller batch at 4096², while
explicit `inv_batch=15` would give `OOM_SKIPPED`.

---

## 5. Verification

### `test_conformance` (defaults, 128², `tiled:mix`, vs `cpu_ref` double), RTX 3050 Ti Laptop (sm_86), CUDA 13.3

| Impl | Step | `max_abs` | `rmse` | `mass_rel` | Tolerance | Status |
|---|---:|---:|---:|---:|---:|---|
| `gpu_naive` | 1 | 2.384e-06 | 7.807e-08 | 3.118e-08 | 1e-4 | PASS |
| `gpu_naive` | 10 | 1.815e-05 | 5.709e-07 | 1.897e-07 | 1e-4 | PASS |
| **`gpu_fft`** | 1 | **1.118e-06** | 3.353e-08 | 5.784e-08 | 1e-4 | PASS |
| **`gpu_fft`** | 10 | **5.245e-06** | 1.507e-07 | 7.313e-08 | 1e-4 | PASS |

The accuracy gate from the plan passed. The FP32 FFT is **3.5× closer to `cpu_ref` than
`gpu_naive` at step 10**, so `fft_prec=fp32` stays the default. This is expected: FFT error grows
like O(eps·log N), while summing 22,383 taps one after another in FP32 accumulates more rounding.
`gpu_fft` is not bit-exact with `gpu_naive`, so `check_max_abs` is non-zero and grows with the
step count (Lenia at dt = 1 is chaotic).

### `test_gpu_fft` (all 10 valid knob configurations; 60 checks, 0 failures)

| Check | Grids | Result |
|---|---|---|
| U planes (conv stage alone) vs `gpu_naive`, random soup | 128×128, 192×128 (non-square), 129×100 (odd width) | max_abs ≤ 5.1e-7, every config (tol 1e-5) |
| Delta function (one 1.0 cell per channel near the edges, so it wraps) vs baked double kernel | 192×128 | fp32 2.8e-9, fp64 1.7e-18 |
| One full step vs `gpu_naive`, `tiled:mix` | 128² | max_abs 2.5e-6 to 3.3e-6 (tol 1e-5) |
| `fp64` + `strided` throws `UnsupportedConfig`; malformed `inv_batch` / `fft_prec` / `input` throw | | pass |
| `knob_string()` resolves `auto` (fp32 gives strided, fp64 gives planar, 128² gives b = 15) | | pass |

### Error growth vs `cpu_ref` (`fft_accuracy.json`, 128², `tiled:mix`, max_abs, report only)

| Step | 1 | 2 | 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|---|---|
| `gpu_naive` | 2.4e-6 | 3.7e-6 | 8.0e-6 | 1.8e-5 | 7.1e-5 | 3.6e-4 | 1.8e-4 |
| `gpu_fft` fp32 | 1.1e-6 | 1.7e-6 | 2.4e-6 | 5.2e-6 | 1.1e-5 | 3.2e-5 | 2.2e-5 |
| `gpu_fft` fp64 | 3.0e-7 | 4.2e-7 | 7.7e-7 | 1.4e-6 | 4.2e-6 | 2.4e-5 | 1.6e-5 |

The 256² maxima are within about 2× of these, and the ordering is the same. The FP32 FFT tracks
the double reference **2–11× more closely than `gpu_naive`** at every checkpoint. fp64 FFT
improves on that by a further 3–4× at short horizons. By step 50 the chaotic growth dominates and
the two FFT precisions converge. In this model, the FFT's global rounding error is smaller than
the error of a long FP32 tap sum.

The delta test checks the correlation sign and the wrap. The fp64 U-plane error (about 5e-7) is
the same as fp32's: it is dominated by `gpu_naive`'s own FP32 summation, not by the FFT.

---

## 6. Benchmark results (development, not official)

RTX 3050 Ti Laptop 4 GB (sm_86), CUDA 13.3, Windows 11 (WDDM), Release. `experiments/fft.json`,
run `results/scratch/fft_20261127-203536` (0 failures). Medians per step: 100 steps × 5 repeats
(50 at 1024², 20 at 2048², 10 at 4096²; 3 repeats from 2048²), `tiled:mix`. Both columns of each
table come from the same run. On this laptop an earlier run measured naive 2–2.5× slower overall,
at different clocks, so compare speedups within one run only.

### Default configuration (`fft_prec=fp32`, `input=auto`→strided, `inv_batch=auto`) vs `gpu_naive`

| Grid | `gpu_naive` total (conv) ms | `gpu_fft` total (conv) ms | auto b | **Total speedup** | **Conv speedup** | H2D+D2H share of `gpu_fft` total |
|---:|---:|---:|---:|---:|---:|---:|
| 128² | 3.39 (3.13) | 0.33 (0.12) | 15 | **10.3×** | **26×** | 52% |
| 256² | 10.29 (9.69) | 0.81 (0.26) | 15 | **12.7×** | **37×** | 59% |
| 512² | 39.97 (38.39) | 2.32 (0.85) | 15 | **17.2×** | **45×** | 56% |
| 1024² | 159.1 (154.0) | 8.03 (3.19) | 15 | **19.8×** | **48×** | 53% |
| 2048² | 638.8 (619.9) | 34.69 (13.95) | 15 | **18.4×** | **44×** | 53% |
| 4096² | 2,619.9 (2,531.3) | 148.8 (72.84) | 12 | **17.6×** | **35×** | 43% |

At 4096² this is about **2,500 equivalent Gtaps/s** (full-box taps divided by total time), against
about 140 for `gpu_naive`.

### Knob ablation (conv ms/step)

| Grid | fp32 strided b=auto | fp32 planar b=auto | fp32 strided b=1 | fp64 planar b=auto | fp64 planar b=1 |
|---:|---:|---:|---:|---:|---:|
| 128² | 0.12 | 0.14 | 0.82 | 0.33 | 1.15 |
| 256² | 0.26 | 0.27 | 0.89 | 1.05 | 1.80 |
| 512² | 0.85 | 0.85 | 2.54 | 4.22 | 6.55 |
| 1024² | 3.19 | 3.19 | 9.78 | 20.30 | 29.74 |
| 2048² | 13.95 | 12.83 | 39.75 | 85.54 | 116.35 |
| 4096² | 72.84 (b=12) | 68.00 (b=10) | 167.28 | OOM_SKIPPED | OOM_SKIPPED |

### Profile (`profile_fft.json`, 512², nsys, per step)

| GPU work | Kernels | Time | Share of conv |
|---|---|---:|---:|
| forward R2C (batch 3, strided) | `regular_fft_r2c` + `regular_fft` | ≈ 0.12 ms | 15% |
| `spectral_mul` (15 products) | `spectral_mul<float2,float>` | 0.28 ms | 36% |
| inverse C2R (batch 15) | `regular_fft` + `vector_fft_c2r` | ≈ 0.38 ms | 49% |
| `growth_update` (inherited, outside conv) | | 0.13 ms | |

The init-only bake (15 × D2Z in double, plus store) takes about 10 ms and is not timed.

### Takeaways

- **The convolution is 26–48× faster**: 2 cuFFT executions plus 1 multiply kernel replace 15
  spatial kernels of up to 49×49 taps. The gain peaks at 512²–2048². At 128², fixed launch and
  FFT-pass overheads dominate. At 4096², `auto` drops to b=12 on this 4 GB card, and the larger
  transforms leave the L2 cache.
- **Total speedup is 10–20×, and now bounded by the inherited transfers.** H2D + D2H are 43–59% of
  a `gpu_fft` step, against 2–7% of a naive step. Combining this conv with residency
  (`gpu_resident`) would roughly double the end-to-end gain. That is a separate optimization,
  kept out of this implementation by design.
- **`inv_batch` matters.** Per-kernel inverse FFTs (b=1) cost 6.8× more conv time at 128² and
  2.3× more at 4096², from 15 C2R plus 15 multiply launches per step instead of 1 + 1. `auto`
  picks the largest batch that fits.
- **`input=strided` vs `planar` is a wash** (within about 8%). cuFFT's strided-load path costs
  roughly as much as the extra deinterleave kernel, and planar is slightly ahead at 2048² and
  above.
- **fp64 costs 3–6× in conv** on this GeForce card (1/64-rate FP64, twice the bytes). It still
  beats naive's conv by 7–10×, and it is 3–4× more accurate at short horizons (section 5). At
  4096² it does not fit in 4 GB.
- **Next bottleneck: `spectral_mul`** runs at about 96 GB/s (roughly 50% of peak). It is
  dominated by writing 15 complex product spectra that the inverse FFT reads back immediately. A
  cuFFT LTO load callback would fuse the multiply into the C2R and remove that round trip; it was
  scoped out in the plan as the riskiest piece on Windows.

Notes for reading the CSV:

- `Gtaps_per_s` counts the full-box 22,383 taps per cell for every implementation. For
  `gpu_fft` it is an *equivalent* throughput (the taps are never executed), so it will look very
  large.
- Different `inv_batch` values can differ in the last bits, because cuFFT may choose different
  algorithms per batch size.
- Profiling: `scripts/profile_nsys.ps1 experiments/profile_fft.json` gives the
  `fft_fwd / spectral_mul / fft_inv` split inside `conv`.
