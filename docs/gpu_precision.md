# FP32 / FP16 / FP8 / FP4 Precision Implementations (`gpu_fp32`, `gpu_fp16`, `gpu_fp8`, `gpu_fp4`)

**Source:** `src/impls/gpu_precision/gpu_precision.cuh`, `src/impls/gpu_precision/gpu_precision.cu`  
**Registry IDs:** `gpu_fp32`, `gpu_fp16`, `gpu_fp8`, `gpu_fp4`  
**Experiment:** `experiments/precision.json`

---

## 1. Overview

`GpuPrecision` implements `Simulator` directly to evaluate end-to-end numeric precision across four registered implementations sharing the exact same kernel architecture and per-step host↔device transfer contract:

| Registry ID | `Precision` | Storage Pair Type | Bytes / Cell (3 ch) | Memory & PCIe Reduction | Min Compute Capability |
|---|---|---|---:|---:|---|
| `gpu_fp32` | `FP32` | `float2` | 12.0 B | 1× (control) | any |
| `gpu_fp16` | `FP16` | `__half2` | 6.0 B | **2×** | sm_53+ |
| `gpu_fp8` | `FP8_E4M3` / `FP8_E5M2` | `__nv_fp8x2_e4m3` / `e5m2` | 3.0 B | **4×** | sm_89+ |
| `gpu_fp4` | `FP4_E2M1` | `__nv_fp4x2_e2m1` (2/byte) | 1.5 B | **8×** | sm_100+ (CUDA ≥ 12.8) |

On devices that do not support a precision (`device_supports(prec, cc)`), `init()` throws `UnsupportedConfig` so the harness records `UNSUPPORTED` cleanly.

---

## 2. Memory Layout & Sliding-Window Pair Convolution

State is stored in **SoA packed-pair layout** `[c][y][x/2]` (requiring even `nx`), and each thread computes **2 horizontally adjacent cells** `(2*tx, y)` and `(2*tx + 1, y)`:

- **Coalesced single-channel reads:** Convolution for kernel `k` reads only plane `src_k` with contiguous warp access.
- **Aligned packed loads:** Every 2 `dx` iterations perform one aligned pair load (`float2`, `__half2`, `__nv_fp8x2`, or `__nv_fp4x2` = 1 byte) at index `p = (p + 1 == nx2) ? 0 : p + 1`.
- **Sliding-window register reuse:** From two adjacent loaded pairs `cur = (A[2p], A[2p+1])` and `nxt = (A[2p+2], A[2p+3])`, the odd-offset pair `(A[2p+1], A[2p+2])` is formed in registers with a single `PRMT` instruction (`__byte_perm(cur, nxt, 0x5432)`)—requiring zero extra memory loads and half the FP8/FP4→FP16 conversions.
- **Aligned weight pairs:** Each kernel row of `2*rb + 1` weights is packed into `rb + 1` aligned pairs (trailing zero pad for even `rb`, leading zero pad for odd `rb`), so both state and weights load as aligned pairs.

---

## 3. Scaling, Quantization & Accumulation

### Per-Kernel Weight Scaling & State Scaling
Lenia's normalized kernel weights lie in $[0, \sim 0.009]$ (average $\sim 7 \times 10^{-4}$), which would almost completely underflow in FP8 E4M3 (min normal $0.0156$) and 100% underflow to zero in FP4 E2M1 (smallest nonzero $0.5$). To preserve Lenia's ring kernels:

- **State scaling (`scale_a`):**
  - FP32 / FP16: `scale_a = 1.0`
  - FP8 E4M3 / E5M2: `scale_a = 16.0` (maps $[0, 1] \to [0, 16]$, extending normal precision down to $9.8 \times 10^{-4}$)
  - FP4 E2M1: `scale_a = 6.0` (maps $[0, 1] \to [0, 6]$, utilizing all 8 non-negative E2M1 levels `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` instead of only `{0, 0.5, 1}`)
- **Per-kernel weight scaling (`scale_w[k]`):** Scales each kernel's peak weight into the format's representable range (capped to prevent FP16 accumulator overflow when `accum=fp16`).
- **Exact quantized-sum renormalization:** On the host at `init()`, the actual sum of dequantized weights $S_{q,k} = \sum_i \text{dequant}(w_{q,k}[i])$ is computed and `inv_scale[k] = 1 / (S_{q,k} * scale_a)` is applied once per output cell, eliminating systematic potential bias before the sharp `growth_quad4` bell curve.

### Accumulation (`accum=fp16` vs `accum=fp32`)
- **`accum=fp16` (default for FP16/FP8/FP4):** Inner `dx` loops execute packed **`__hfma2`** into a per-row `__half2` accumulator, which is reduced into an FP32 accumulator `(u0, u1)` once per `dy` row. Accumulating per row instead of over all ~1,500 taps prevents FP16 ULP swamping (improving FP16 step-10 `max_abs` by ~17×, from `0.175` to `0.0051`) while keeping full `__hfma2` inner-loop throughput.
- **`accum=fp32`:** Converts each pair to `float2` and accumulates every tap in FP32 (`fmaf`).
- **Potential & Growth:** `d_U_` is stored as `float2` (one write per cell per kernel) and `growth_update_pair` evaluates `growth_quad4<float>` in registers before quantizing `A_next` back to target precision.

### FP4 Decode Path
- When compiled with `sm_100a` / `sm_120a` (`__CUDA_ARCH_HAS_FEATURE__(SM120_ALL)`), `PairTraits<__nv_fp4x2_e2m1>::to_half2` emits the native Blackwell hardware `cvt.rn.f16x2.e2m1x2` instruction via `static_cast<__half2>(v)`.
- When compiled with CMake's default `native` target (`sm_120` without the `a` suffix), `cuda_fp4.hpp` falls back to slow software emulation. Instead, `gpu_precision.cu` uses a **single-`PRMT` register-only decoder**:
  ```cpp
  const unsigned int r = static_cast<unsigned int>(v.__x);
  const unsigned int sel = ((r & 0x07U) << 4) | ((r & 0x70U) << 8);
  const unsigned int mag = __byte_perm(0x3E3C3800U, 0x46444240U, sel);
  const unsigned int bits = mag | ((r & 0x08U) << 12) | ((r & 0x80U) << 24);
  ```
  Bytes `0..7` of `(0x3E3C3800, 0x46444240)` encode the IEEE FP16 high bytes for `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` while byte `0` provides the `0x00` low byte—decoding both nibbles in one `PRMT` instruction (2.3× faster than the `cuda_fp4.hpp` fallback).

---

## 4. Knobs & Usage

| Knob | Applies To | Values | Default | Description |
|---|---|---|---|---|
| `block` | all | `<bx>x<by>` | `16x16` | CUDA thread block dimensions (over `nx/2 × ny`) |
| `accum` | `fp16`, `fp8`, `fp4` | `fp16` \| `fp32` | `fp16` | Inner-loop accumulation precision |
| `format` | `gpu_fp8` | `e4m3` \| `e5m2` | `e4m3` | FP8 exponent/mantissa format |

```bash
./build/linux-release/lenia run experiments/precision.json
```

---

## 5. Verification (`cpu_ref` double reference, `baseline_verify.json`)

| Impl | Grid | Step 1 `max_abs` (`rmse`) | Step 10 `max_abs` (`rmse`) | Step 10 `mass_rel` | Tolerance | Status |
|---|---:|---:|---:|---:|---:|---|
| `gpu_fp32` | 128² | `2.384e-06` (`7.81e-08`) | `1.815e-05` (`5.71e-07`) | `1.90e-07` | `1e-4` | PASS |
| `gpu_fp16` | 128² | `1.823e-03` (`4.35e-05`) | `5.133e-03` (`2.02e-04`) | `2.33e-04` | `1e-2` | PASS |
| `gpu_fp16` | 256² | `1.823e-03` (`3.67e-05`) | `7.470e-03` (`2.13e-04`) | `1.27e-04` | `1e-2` | PASS |
| `gpu_fp8` (`e4m3`) | 128² | `7.398e-02` (`2.77e-03`) | `2.103e-01` (`5.78e-03`) | `1.30e-03` | report | PASS |
| `gpu_fp4` (`e2m1`) | 128² | `3.089e-01` (`1.42e-02`) | `1.000e+00` (`4.08e-02`) | `5.33e-02` | report | PASS |

---

## 6. Benchmark Results (RTX 5080, Release, 30 steps × 3 repeats)

### Size Sweep (median total ms/step, default `accum=fp16`)

| Grid | `gpu_naive` | `gpu_fp32` | `gpu_fp16` | `gpu_fp8` (`e4m3`) | `gpu_fp4` (`e2m1`) |
|---:|---:|---:|---:|---:|---:|
| 128² | 1.059 ms (1.00×) | 0.630 ms (1.68×) | 0.468 ms (2.26×) | **0.420 ms (2.52×)** | 0.558 ms (1.90×) |
| 256² | 2.269 ms (1.00×) | 0.741 ms (3.06×) | 0.571 ms (3.97×) | **0.544 ms (4.17×)** | 0.823 ms (2.76×) |
| 512² | 6.469 ms (1.00×) | 1.949 ms (3.32×) | **1.487 ms (4.35×)** | 1.591 ms (4.07×) | 2.546 ms (2.54×) |
| 1024² | 23.463 ms (1.00×) | 6.148 ms (3.82×) | **4.967 ms (4.72×)** | 5.406 ms (4.34×) | 8.819 ms (2.66×) |
| 2048² | 92.652 ms (1.00×) | 22.903 ms (4.05×) | **19.024 ms (4.87×)** | 20.906 ms (4.43×) | 34.289 ms (2.70×) |
| 4096² | 369.095 ms (1.00×) | 90.221 ms (4.09×) | **75.415 ms (4.89×)** | 83.234 ms (4.43×) | 136.189 ms (2.71×) |

### Stage Breakdown at 4096²

| Impl | Total ms/step | Compute ms/step | H2D + D2H ms/step | Throughput |
|---|---:|---:|---:|---:|
| `gpu_naive` | 369.10 ms (1.00×) | 347.27 ms (1.00×) | 21.22 ms (1.00×) | 1,017 Gtaps/s |
| `gpu_fp32` | 90.22 ms (4.09×) | 67.46 ms (5.15×) | 21.19 ms (1.00×) | 4,162 Gtaps/s |
| `gpu_fp16` | **75.42 ms (4.89×)** | **62.53 ms (5.55×)** | 10.61 ms (2.00×) | **4,979 Gtaps/s** |
| `gpu_fp8` (`e4m3`) | 83.23 ms (4.43×) | 74.88 ms (4.64×) | 5.32 ms (3.99×) | 4,512 Gtaps/s |
| `gpu_fp4` (`e2m1`) | 136.19 ms (2.71×) | 130.66 ms (2.66×) | **2.69 ms (7.90×)** | 2,757 Gtaps/s |

### Accumulation & FP8 Format Ablation (2048²)

| Impl | Knobs | Total ms/step | Compute ms/step | Throughput |
|---|---|---:|---:|---:|
| `gpu_fp16` | `accum=fp16` | **19.04 ms** | **15.77 ms** | 4,931 Gtaps/s |
| `gpu_fp16` | `accum=fp32` | 22.57 ms | 19.31 ms | 4,159 Gtaps/s |
| `gpu_fp8` | `accum=fp16;format=e4m3` | 20.92 ms | 18.81 ms | 4,487 Gtaps/s |
| `gpu_fp8` | `accum=fp16;format=e5m2` | **20.78 ms** | **18.81 ms** | 4,517 Gtaps/s |
| `gpu_fp8` | `accum=fp32;format=e4m3` | 24.62 ms | 22.51 ms | 3,814 Gtaps/s |
| `gpu_fp8` | `accum=fp32;format=e5m2` | 24.47 ms | 22.49 ms | 3,837 Gtaps/s |
| `gpu_fp4` | `accum=fp16` | **34.30 ms** | **32.88 ms** | 2,737 Gtaps/s |
| `gpu_fp4` | `accum=fp32` | 36.84 ms | 35.43 ms | 2,548 Gtaps/s |

### Key Takeaways
- **Transfer bandwidth scales linearly with bit-width:** At 4096², H2D+D2H drops from 21.2 ms (FP32) → 10.6 ms (**2.0×**, FP16) → 5.3 ms (**4.0×**, FP8) → 2.7 ms (**7.9×**, FP4).
- **FP16 is fastest at large grids (4.89× total / 5.55× compute vs `gpu_naive`, 4,979 Gtaps/s)** because `__hfma2` executes natively without per-tap format conversion overhead.
- **FP8 is fastest at small grids (128²–256², up to 4.17× vs `gpu_naive` / 1.51× compute vs `gpu_fp32`)** due to L1/L2 cache footprint reduction, while paying ~10% conversion overhead vs FP16 on large grids.
- **FP4 achieves 8× memory/PCIe compression** and **2.71× total speedup** vs `gpu_naive`; because CUDA cores lack native scalar/vector FP4 FMA (FP4 MMA is Tensor Core only), compute throughput is bounded by per-pair decode + `__hfma2`.
