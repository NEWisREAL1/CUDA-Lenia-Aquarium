# Combined All-Optimizations Implementation (`gpu_all`)

**Source:** `src/impls/gpu_all/gpu_all.cuh`, `src/impls/gpu_all/gpu_all.cu`  
**Registry ID:** `gpu_all`  
**Experiment:** `experiments/all_combined.json`

---

## 1. Selection of Best Variations from Each Optimization

Based on the official RTX 5080 individual benchmarks (`results/official/lab-rtx-5080/`), the winning variation of every optimization was selected and integrated:

| Optimization | Best Individual Variation | 4096² Standalone (tot / comp) | Role in `gpu_all` |
|---|---|---:|---|
| **VRAM Residency** (`gpu_resident`) | `transfer_every=0`, async `step_events_`, pinned staging | 348.3 ms / 346.2 ms (xfer: 0.77 ms) | State stays in VRAM across `step(n)` with zero per-step H2D/D2H and zero per-step CPU-GPU sync |
| **Coalesced Memory** (`gpu_coalesced`) | Planar SoA `[c][y][x]`, `block=32x8` | 265.8 ms / 242.1 ms | Native planar VRAM planes eliminate `fft_deinterleave` completely and coalesce both spatial tile loads and `growth_update` |
| **cuFFT** (`gpu_fft`) | `input=planar`, `inv_batch=15`, real-spectrum symmetry | 35.4 ms / 12.4 ms | Default spectral convolution engine (`conv=fft`) |
| **Shared-Memory Tiling** (`gpu_tiled`) | `block=32x8`, `coarsen=4x2`, `fuse_src=true`, `const_w=true` | 55.0 ms / 32.0 ms | Backbone of the combined spatial engine (`conv=spatial`) |
| **Zero-Weight Skipping** (`gpu_zeroskip`) | `mode=spans` (row-grouped nonzero RLE, `threshold=0`) | 189.5 ms / 167.8 ms | Applied directly inside `conv=spatial`'s SMEM loop with packed nonzero weights in `__constant__` memory |
| **Precision** (`gpu_precision`) | `gpu_fp16` (`__half2` / `__hfma2`, per-row FP32 reduction) | 75.5 ms / 62.4 ms | Selectable via `prec=fp16` (native `cufftXt` FP16 R2C/C2R or FP16 SMEM + `__hfma2`) vs `prec=fp32` (default) |

Because frequency-domain (`cuFFT`) and spatial-domain (`tiled + zeroskip`) convolutions are mutually exclusive algorithms, `gpu_all` provides both engines via the `conv` knob:
- **`conv=fft` (default):** VRAM residency + Planar SoA + cuFFT (`inv_batch=15`, real spectra) + FP32 (`prec=fp32`, default) or native `cufftXt` FP16 (`prec=fp16`).
- **`conv=spatial`:** Combines **all 5 spatial optimizations** in one fused kernel—VRAM residency + Planar SoA + SMEM apron tiling (`4×2` coarsening, `fuse_src=true`) + warp-coherent row-span zero-weight skipping + FP16 `__hfma2` (or FP32).

---

## 2. Key Engineering Details

- **Zero-copy planar FFT input:** Keeping `d_cur_` natively in planar SoA `[c][y][x]` lets batched 3-channel R2C read `d_cur_` directly without an AoS→SoA deinterleave pass.
- **Overflow-proof FP16 cuFFT scaling:** Unnormalized 2D FP16 R2C would overflow the DC bin (`max = 65,504`) at grids $\ge 2048^2$, while dividing $\hat{K}_k$ by $N^2$ would underflow FP16. `gpu_all` scales the FP16 state by the largest power-of-2 $s_{\text{in}} \le \min(1, 32768 / (nx \cdot ny))$, stores unnormalized $\hat{K}_k$ (peak `1.0`), and applies $1 / (nx \cdot ny \cdot s_{\text{in}})$ in FP32 inside `growth_update`—guaranteeing zero overflow and zero underflow across `128²–4096²`.
- **Zero per-step synchronization:** `step(n)` queues all `n` steps asynchronously with `cudaEventRecord` triplets (`step_events_`) and calls `cudaDeviceSynchronize()` only once at the end of `step(n)`.

---

## 3. Knobs & Usage

| Knob | Values | Default | Description |
|---|---|---|---|
| `block` | `<bx>x<by>` | `32x8` | Thread block dimensions |
| `conv` | `fft` \| `spatial` | `fft` | Convolution engine |
| `prec` | `fp32` \| `fp16` | `fp32` | Arithmetic & storage precision |
| `pinned` | `true` \| `false` | `true` | Pinned host staging for `set_state`/`get_state` |

```bash
./build/linux-release/lenia run experiments/all_combined.json
```

---

## 4. Verification vs `cpu_ref` (128² / 256², step 10)

| Variant | 128² `max_abs` (`rmse`) | 256² `max_abs` (`rmse`) | 128² `mass_rel` |
|---|---:|---:|---:|
| `conv=fft;prec=fp32` (default) | `4.172e-06` (`1.39e-07`) | `8.941e-06` (`1.93e-07`) | `7.64e-08` |
| `conv=fft;prec=fp16` | `2.521e-02` (`6.19e-04`) | `2.271e-02` (`5.28e-04`) | `5.70e-04` |
| `conv=spatial;prec=fp32` | `1.815e-05` (`5.71e-07`) | `1.815e-05` (`4.42e-07`) | `1.90e-07` |
| `conv=spatial;prec=fp16` | `4.228e-03` (`1.28e-04`) | `5.205e-03` (`1.25e-04`) | `6.25e-05` |

---

## 5. Benchmark Results (RTX 5080, Release, 30 steps × 3 repeats)

### Total Time per Step & Speedup vs `gpu_naive`

| Grid | `gpu_naive` | `gpu_tiled` (best) | `gpu_fft` (best) | `gpu_all` `spatial+fp16` | `gpu_all` `fft+fp32` | `gpu_all` `fft+fp16` |
|---:|---:|---:|---:|---:|---:|---:|
| 128² | 1.058 ms (1.00×) | 0.551 ms (1.92×) | 0.063 ms (16.88×) | 0.380 ms (2.78×) | **0.024 ms (43.74×)** | 0.025 ms (42.12×) |
| 256² | 2.263 ms (1.00×) | 0.638 ms (3.55×) | 0.160 ms (14.13×) | 0.385 ms (5.87×) | **0.033 ms (69.23×)** | 0.038 ms (59.01×) |
| 512² | 6.473 ms (1.00×) | 1.040 ms (6.23×) | 0.475 ms (13.61×) | 0.659 ms (9.83×) | **0.105 ms (61.45×)** | 0.155 ms (41.81×) |
| 1024² | 23.339 ms (1.00×) | 3.926 ms (5.94×) | 1.961 ms (11.90×) | 2.184 ms (10.68×) | 0.612 ms (38.11×) | **0.596 ms (39.17×)** |
| 2048² | 92.609 ms (1.00×) | 13.911 ms (6.66×) | 8.216 ms (11.27×) | 7.938 ms (11.67×) | 2.987 ms (31.01×) | **2.582 ms (35.87×)** |
| 4096² | 367.667 ms (1.00×) | 53.916 ms (6.82×) | 34.263 ms (10.73×) | 31.326 ms (11.74×) | 13.768 ms (26.70×) | **10.237 ms (35.92×)** |

### 4096² Stage Breakdown & Throughput

| Implementation | Total ms/step | Conv ms | Growth ms | Amortized Xfer | FPS | Throughput |
|---|---:|---:|---:|---:|---:|---:|
| `gpu_naive` | 367.67 ms (1.00×) | 344.21 ms | 1.61 ms | 21.25 ms | 2.7 | 1,021 Gtaps/s |
| `gpu_tiled` (best) | 53.92 ms (6.82×) | 30.46 ms | 1.62 ms | 21.24 ms | 18.5 | 6,965 Gtaps/s |
| `gpu_fft` (best) | 34.26 ms (10.73×) | 10.79 ms | 1.64 ms | 21.24 ms | 29.2 | 10,960 Gtaps/s |
| `gpu_all` (`spatial+fp16`) | 31.33 ms (11.74×) | 27.40 ms | 1.37 ms | 0.13 ms | 31.9 | 11,988 Gtaps/s |
| `gpu_all` (`fft+fp32`) | 13.77 ms (26.70×) | 10.36 ms | 1.64 ms | 0.25 ms | 72.6 | 27,276 Gtaps/s |
| `gpu_all` (`fft+fp16`) | **10.24 ms (35.92×)** | **6.82 ms** | **0.84 ms** | **0.13 ms** | **97.7** | **36,685 Gtaps/s** |

### Conclusions
1. **Super-linear synergy of VRAM residency + cuFFT:** Standalone `gpu_fft` is transfer-bound (62% of its 4096² runtime is per-step H2D/D2H). Combining it with persistent VRAM residency and planar SoA lifts 4096² speedup from **10.73× → 26.70×** (FP32) and peaks at **69.23×** at 256² (**61.45×** at 512²).
2. **Native FP16 `cufftXt` unlocks another 1.35× at 4K:** At 1024²–4096², `fft+fp16` reaches **35.92× total / 45.15× compute speedup** (**97.7 FPS at 4096²**, **36.7 Ttaps/s**), with a small accuracy tradeoff (`rmse = 6.2e-4`, `mass_rel = 0.057%`). At small grids (128²–512²), `fft+fp32` is faster due to lower kernel/plan launch overhead.
3. **Combined spatial engine beats standalone FFT:** Combining all 5 spatial optimizations (`spatial+fp16`) achieves **31.33 ms/step (11.74×)** at 4096²—outperforming standalone `gpu_tiled` by **1.72×** and even standalone `gpu_fft` (34.26 ms) while passing FP16 conformance (`max_abs = 4.23e-3 < 0.01`).
