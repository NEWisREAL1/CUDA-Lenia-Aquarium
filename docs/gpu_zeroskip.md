# Warp-Coherent Zero-Weight Skipping (`gpu_zeroskip`)

**Source:** `src/impls/gpu_zeroskip/gpu_zeroskip.cuh`, `src/impls/gpu_zeroskip/gpu_zeroskip.cu`  
**Registry ID:** `gpu_zeroskip`  
**Experiment:** `experiments/zeroskip.json`

---

## 1. Motivation

In the Lenia `aquarium` preset (`presets/aquarium.json`), 15 multi-ring radial kernels are baked into square bounding boxes of size $(2 r_b + 1)^2$ ($r_b \in [13, 24]$, up to $49 \times 49$):

- **Full-box taps per cell:** 22,383
- **Exact nonzero taps per cell:** 15,592 (**69.7%**; **30.3% are exact zeros**, e.g. outside the kernel disc and inside hollow rings such as kernel 3 with `b = 0,1` at 53.1% density).

Because every kernel weight $K_k(\Delta y, \Delta x)$ is **spatially invariant** across the 2D grid, all 32 threads in a warp encounter the exact same zero/nonzero pattern at every step. Pre-compacting the nonzero taps on the host eliminates all zero-weight work with **zero warp divergence**.

---

## 2. Design & Isolation

`GpuZeroSkip` subclasses `GpuNaive` and overrides only:

- `init_extra(const Knobs&)` — parses knobs, builds compacted nonzero kernel representations, and uploads them once to device memory.
- `extra_device_bytes()` — reports the extra device buffer upper bound (< 300 KiB for `aquarium`) to `require_device_memory`.
- `conv_stage()` — launches the selected zero-skip convolution kernel for each of the 15 couplings.
- `knob_string()` — emits effective knobs (`block=...;mode=...;threshold=...`).

All other stages—host-owned AoS state (`float[y][x][3]`), per-step H2D/D2H transfers, `growth_update`, `GpuTimer` instrumentation, and NVTX ranges—are inherited unchanged from `GpuNaive`, isolating the convolution speedup cleanly.

---

## 3. Modes & Data Structures

Three warp-coherent modes are implemented for direct ablation:

### `mode=spans` (Default — Row-Span Run-Length Encoding)
Lenia's concentric rings form 1–2 contiguous nonzero `dx` intervals per `dy` row. At `init_extra()`, each contiguous nonzero run is encoded into an 8-byte aligned descriptor:

```cpp
struct alignas(8) NonzeroSpan {
  int16_t dy;
  int16_t dx_begin;
  int16_t dx_end;
  int16_t pad;
};
```

Nonzero weights are stored sequentially in a flat `d_w_packed_` array in exact `(dy outer, dx inner)` order:

- **Warp-uniform control flow:** Every thread in a warp loads the identical 8-byte `NonzeroSpan` and executes the exact same `dx` bounds `[dx_begin, dx_end]`.
- **Amortized row addressing:** `yy = wrap_once(y + sp.dy, ny)` and the row base pointer `state + yy * nx * 3 + src` are computed **once per span** rather than once per tap.
- **No dynamic branching:** Zero-weight taps are absent from the span list; weights are streamed linearly via `*wp++`.
- **Exact summation order:** When `threshold=0`, taps are summed in the exact same `(dy, dx)` order as `cpu_ref` and `gpu_naive`.

### `mode=compact` (Flat Compacted Tap List)
Each nonzero tap is stored as an 8-byte aligned `NonzeroTap { int16_t dx; int16_t dy; float w; }`. Every thread iterates `t = 0 .. num_taps - 1` identically with zero divergence, but must recompute `yy` and the 2D row offset on every tap.

### `mode=branch` (Warp-Uniform Runtime Branch)
Retains the full-box `(dy, dx)` loop and guards the state load and FMA with `if (wval != 0.0f)`. Because `wval` is uniform across the warp, the branch never diverges, skipping state loads and FMAs for zero weights while keeping full-box loop and weight-load overhead.

### Optional Weight Thresholding (`threshold`)
- `threshold=0` (default): skips only exact zeros (`w == 0.0f`); weights are bit-identical to `baked_.flat_f`.
- `threshold > 0`: skips weights with `|w| <= threshold` and renormalizes the remaining weights to sum to `1.0` so Lenia's potential $U$ stays unbiased.

---

## 4. Knobs & Usage

| Knob | Values | Default | Description |
|---|---|---|---|
| `block` | `<bx>x<by>` | `16x16` | CUDA thread block dimensions (inherited) |
| `mode` | `spans` \| `compact` \| `branch` | `spans` | Zero-weight skipping strategy |
| `threshold` | float $\ge 0$ | `0` | Weight magnitude cutoff (`0` = exact zero-skip) |

```bash
./build/linux-release/lenia run experiments/zeroskip.json
```

---

## 5. Verification (`cpu_ref` double reference)

At `threshold=0`, all three modes (`spans`, `compact`, `branch`) are **bit-identical** to `gpu_naive`:

| Grid | Step | `max_abs` | `rmse` | `mass_rel` | Tolerance (`FP32`) | Status |
|---:|---:|---:|---:|---:|---:|---|
| 128² | 1 | `2.384e-06` | `7.807e-08` | `3.118e-08` | `1e-4` | PASS |
| 128² | 10 | `1.815e-05` | `5.709e-07` | `1.897e-07` | `1e-4` | PASS |
| 256² | 1 | `2.414e-06` | `6.729e-08` | `2.629e-08` | `1e-4` | PASS |
| 256² | 10 | `1.815e-05` | `4.424e-07` | `2.030e-07` | `1e-4` | PASS |

---

## 6. Benchmark Results (RTX 5080, Release, 30 steps × 3 repeats)

| Grid | `gpu_naive` total (conv) | `spans` total (conv) | Total Speedup | Compute / Conv Speedup | `branch` total | `compact` total | `spans` Throughput |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128² | 1.054 ms (1.008) | **0.577 ms (0.533)** | **1.83×** | **1.88× / 1.89×** | 0.91× | 0.97× | 635.1 Gtaps/s |
| 256² | 2.264 ms (2.139) | **1.147 ms (1.022)** | **1.97×** | **2.09× / 2.09×** | 1.00× | 1.00× | 1,279.1 Gtaps/s |
| 512² | 6.470 ms (6.081) | **3.317 ms (2.929)** | **1.95×** | **2.07× / 2.08×** | 1.01× | 0.93× | 1,768.7 Gtaps/s |
| 1024² | 23.317 ms (21.855) | **12.077 ms (10.619)** | **1.93×** | **2.05× / 2.06×** | 1.01× | 0.90× | 1,943.5 Gtaps/s |
| 2048² | 92.602 ms (86.715) | **47.745 ms (41.857)** | **1.94×** | **2.06× / 2.07×** | 1.02× | 0.90× | 1,966.3 Gtaps/s |
| 4096² | 367.710 ms (344.355) | **189.807 ms (166.429)** | **1.94×** | **2.06× / 2.07×** | 1.02× | 0.90× | **1,978.5 Gtaps/s** |

### Key Takeaways
- **`mode=spans` achieves ~2.07× convolution speedup (~1.94× total)** across 256²–4096², exceeding the raw $1 / 0.697 = 1.43\times$ tap-count reduction because eliminating zero taps also removes inner-loop overhead, weight-row indexing, and zero-tap stalls.
- **`mode=branch` (~1.01×)** shows that checking `w != 0` at runtime pays almost all of the loop/weight-load cost, neutralizing the skipped state loads.
- **`mode=compact` (~0.90×)** shows that flattening `(dx, dy)` loses row-pointer reuse (`yy` and `row` recomputed on every tap), making row-grouped spans essential.
