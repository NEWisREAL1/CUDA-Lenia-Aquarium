# Shared-Memory Tiled 2D Convolution (`gpu_tiled`)

**Source:** `src/impls/gpu_tiled/gpu_tiled.cuh`, `src/impls/gpu_tiled/gpu_tiled.cu`  
**Registry ID:** `gpu_tiled`  
**Experiment:** `experiments/tiled.json`

---

## 1. Motivation & Baseline Comparison

`gpu_tiled` isolates shared-memory 2D spatial tiling against `gpu_naive`. By subclassing `GpuNaive` and overriding only `conv_stage()` (plus `init_extra()` and `knob_string()`), host-owned AoS state, per-step H2D/D2H transfers, `growth_update`, and `GpuTimer` instrumentation remain identical to `gpu_naive`.

In `gpu_naive`, `conv_naive` runs 22,383 taps/cell with:
- two `wrap_once` periodic-wrap evaluations per tap,
- AoS stride-3 `size_t` address arithmetic per tap, and
- uncoalesced global loads.

## 2. Design

1. **Coalesced Tile + Apron Staging (`load_tile_to_smem`)**  
   Each thread block cooperatively extracts the single source channel `src` for an `(out_w + 2*halo) x (out_h + 2*halo)` patch into dynamic shared memory. Periodic wrapping and AoS stride-3 extraction happen once during the SMEM fill; the inner `(dy, dx)` loop reads contiguous shared memory with zero wrap branches and zero channel-stride math.

2. **Thread Coarsening / Register Sliding Windows (`coarsen`)**  
   Because Lenia's radii reach $r_b = 24$ ($49 \times 49$ box), a `1x1` SMEM tile suffers from a large halo ratio and still issues one `LDS` instruction per tap. With `coarsen=2x2` (default) or `4x1`/`4x2`, each thread computes `RX x RY` outputs using aligned `float2` (`LDS.64`) or `float4` (`LDS.128`) register sliding windows, cutting `LDS` instructions, amortizing weight loads across `RX * RY` FMAs, and raising the tile's output-to-halo ratio.

3. **Channel-Grouped SMEM Reuse (`fuse_src=true`)**  
   The `aquarium` preset's 15 kernels read from only 3 source channels (5 kernels per channel). Grouping by `src` loads the SMEM tile once per channel (with `halo = max_rb_c`) and evaluates all kernels sharing that channel against the same SMEM tile, reducing global-to-SMEM fills, `__syncthreads()`, and kernel launches by 5x.

4. **Constant-Memory Weight Broadcast (`const_w=true`)**  
   Packs kernels into the 64 KiB `__constant__` buffer (`c_weights`) at `init_extra()` for warp-uniform broadcast, falling back cleanly to `__ldg(d_weights_)` for any kernels beyond 64 KiB.

5. **Bank-Conflict-Free Padding**  
   `compute_smem_pitch` aligns SMEM row strides to `RX` floats and pads away from multiples of 32 banks.

## 3. Knobs & Usage

| Knob | Values | Default | Description |
|---|---|---|---|
| `block` | `<bx>x<by>` | `32x8` | Thread block dimensions |
| `coarsen` | `1x1` \| `2x1` \| `4x1` \| `2x2` \| `4x2` | `2x2` | Outputs per thread (`RX x RY`) |
| `fuse_src` | `true` \| `false` | `true` | Share SMEM tile across same-`src` kernels |
| `const_w` | `true` \| `false` | `true` | Cache weights in `__constant__` memory |

```bash
./build/linux-release/lenia run experiments/tiled.json
```
