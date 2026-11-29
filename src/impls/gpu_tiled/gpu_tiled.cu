#include "impls/gpu_tiled/gpu_tiled.cuh"

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "core/lenia_math.h"
#include "util/cuda_check.h"

namespace lenia {

namespace {

// ---- device helpers & tiled kernels (new; replaces GpuNaive::conv_naive) ------------------

// 64 KiB constant memory cache for kernel weights (warp-uniform reads).
// Kernels that fit are uploaded once in init_extra(); any remainder falls back to __ldg(d_weights_).
constexpr int kMaxConstFloats = 16384;
__constant__ float c_weights[kMaxConstFloats];

int align_up(int v, int a) { return ((v + a - 1) / a) * a; }

// Periodic wrap safe for any offset (including when tile_w > nx on small grids).
__device__ __forceinline__ int wrap_any(int i, int n) {
  if (i >= 0 && i < n) return i;
  if (i >= n && i < 2 * n) return i - n;
  if (i < 0 && i >= -n) return i + n;
  const int r = i % n;
  return r < 0 ? r + n : r;
}

// Compute SMEM row pitch: aligned to RX floats for float2/float4 vector loads, and padded
// away from multiples of 32 banks to avoid inter-row shared-memory bank conflicts.
int compute_smem_pitch(int tile_w, int rx) {
  const int extra = (rx == 4) ? 3 : ((rx == 2) ? 1 : 0);
  int pitch = align_up(tile_w + extra, rx);
  if ((pitch & 31) == 0) {
    pitch += (rx == 1) ? 1 : rx;
  }
  return pitch;
}

template <bool UseConstW>
__device__ __forceinline__ float load_weight(const float* __restrict__ w_global, int const_off, int idx) {
  return UseConstW ? c_weights[const_off + idx] : __ldg(&w_global[idx]);
}

// Cooperatively load (tile_w x tile_h) patch of channel `src` from AoS global state into SMEM.
// Computing wrap_any(gy) once per row and iterating lx by blockDim.x keeps warp loads coalesced
// and strips AoS stride-3 indexing + wrap math completely out of the inner convolution loop.
__device__ __forceinline__ void load_tile_to_smem(const float* __restrict__ state, int src, int nx, int ny,
                                                  int src_x0, int src_y0, int tile_w, int tile_h, int smem_pitch,
                                                  float* __restrict__ smem) {
  for (int ly = threadIdx.y; ly < tile_h; ly += blockDim.y) {
    const int gy = wrap_any(src_y0 + ly, ny);
    const float* __restrict__ row = state + static_cast<size_t>(gy) * nx * kNumChannels + src;
    float* __restrict__ srow = smem + ly * smem_pitch;
    for (int lx = threadIdx.x; lx < tile_w; lx += blockDim.x) {
      const int gx = wrap_any(src_x0 + lx, nx);
      srow[lx] = __ldg(&row[static_cast<size_t>(gx) * kNumChannels]);
    }
    // Zero-fill trailing alignment/padding elements so vectorized float2/float4 tail loads stay initialized.
    for (int lx = tile_w + threadIdx.x; lx < smem_pitch; lx += blockDim.x) {
      srow[lx] = 0.0f;
    }
  }
}

// Accumulate one kernel (radius rb) over the already-loaded SMEM tile (apron `halo >= rb`)
// using RX x RY register blocking per thread, then store in-bounds outputs to global U.
// Maintains the exact (dy outer, dx inner) summation order of cpu_ref and gpu_naive.
template <int RX, int RY, bool UseConstW>
__device__ __forceinline__ void convolve_from_smem(const float* __restrict__ smem, int smem_pitch, int halo,
                                                 const float* __restrict__ w_global, int const_off, int rb,
                                                 int nx, int ny, int tile_x0, int tile_y0,
                                                 float* __restrict__ U) {
  const int side = 2 * rb + 1;
  const int offset_x = halo - rb;
  const int offset_y = halo - rb;

  float acc[RY][RX];
  #pragma unroll
  for (int cy = 0; cy < RY; ++cy) {
    #pragma unroll
    for (int cx = 0; cx < RX; ++cx) {
      acc[cy][cx] = 0.0f;
    }
  }

  if constexpr (RX == 1) {
    const int sx0 = offset_x + threadIdx.x;
    for (int wy = 0; wy < side; ++wy) {
      const int sy_base = offset_y + threadIdx.y * RY + wy;
      const int w_row_off = wy * side;
      for (int i = 0; i < side; ++i) {
        const float wv = load_weight<UseConstW>(w_global, const_off, w_row_off + i);
        #pragma unroll
        for (int cy = 0; cy < RY; ++cy) {
          acc[cy][0] += wv * smem[(sy_base + cy) * smem_pitch + sx0 + i];
        }
      }
    }
  } else if constexpr (RX == 2) {
    if (rb < 1) {
      const int sx0 = offset_x + threadIdx.x * 2;
      const int sy_base = offset_y + threadIdx.y * RY;
      const float wv = load_weight<UseConstW>(w_global, const_off, 0);
      #pragma unroll
      for (int cy = 0; cy < RY; ++cy) {
        acc[cy][0] += wv * smem[(sy_base + cy) * smem_pitch + sx0];
        acc[cy][1] += wv * smem[(sy_base + cy) * smem_pitch + sx0 + 1];
      }
    } else {
    // 2-cell register sliding window via aligned float2 (LDS.64) loads: halves LDS count.
    const int rem = offset_x & 1;
    const int base_v2 = (offset_x >> 1) + threadIdx.x;
    const int pitch_v2 = smem_pitch >> 1;
    const float2* __restrict__ smem_v2 = reinterpret_cast<const float2*>(smem);

    for (int wy = 0; wy < side; ++wy) {
      const int sy_base = offset_y + threadIdx.y * RY + wy;
      const int w_row_off = wy * side;

      float2 cur[RY];
      int v_idx = base_v2;
      #pragma unroll
      for (int cy = 0; cy < RY; ++cy) {
        cur[cy] = smem_v2[(sy_base + cy) * pitch_v2 + v_idx];
      }

      int i = 0;
      if (rem == 1) {
        ++v_idx;
        const float w0 = load_weight<UseConstW>(w_global, const_off, w_row_off);
        #pragma unroll
        for (int cy = 0; cy < RY; ++cy) {
          const float2 nxt = smem_v2[(sy_base + cy) * pitch_v2 + v_idx];
          acc[cy][0] += w0 * cur[cy].y;
          acc[cy][1] += w0 * nxt.x;
          cur[cy] = nxt;
        }
        i = 1;
      }

      for (; i + 2 <= 2 * rb; i += 2) {
        ++v_idx;
        const float w0 = load_weight<UseConstW>(w_global, const_off, w_row_off + i);
        const float w1 = load_weight<UseConstW>(w_global, const_off, w_row_off + i + 1);
        #pragma unroll
        for (int cy = 0; cy < RY; ++cy) {
          const float2 nxt = smem_v2[(sy_base + cy) * pitch_v2 + v_idx];
          acc[cy][0] += w0 * cur[cy].x;
          acc[cy][1] += w0 * cur[cy].y;
          acc[cy][0] += w1 * cur[cy].y;
          acc[cy][1] += w1 * nxt.x;
          cur[cy] = nxt;
        }
      }

      // Tail: 1 or 2 taps remain.
      const float wt0 = load_weight<UseConstW>(w_global, const_off, w_row_off + i);
      #pragma unroll
      for (int cy = 0; cy < RY; ++cy) {
        acc[cy][0] += wt0 * cur[cy].x;
        acc[cy][1] += wt0 * cur[cy].y;
      }
      if (i + 1 <= 2 * rb) {
        ++v_idx;
        const float wt1 = load_weight<UseConstW>(w_global, const_off, w_row_off + i + 1);
        #pragma unroll
        for (int cy = 0; cy < RY; ++cy) {
          const float2 nxt = smem_v2[(sy_base + cy) * pitch_v2 + v_idx];
          acc[cy][0] += wt1 * cur[cy].y;
          acc[cy][1] += wt1 * nxt.x;
        }
      }
    }
    }
  } else {
    if (rb < 2) {
      const int sx0 = offset_x + threadIdx.x * 4;
      for (int wy = 0; wy < side; ++wy) {
        const int sy_base = offset_y + threadIdx.y * RY + wy;
        const int w_row_off = wy * side;
        for (int i = 0; i < side; ++i) {
          const float wv = load_weight<UseConstW>(w_global, const_off, w_row_off + i);
          #pragma unroll
          for (int cy = 0; cy < RY; ++cy) {
            #pragma unroll
            for (int cx = 0; cx < 4; ++cx) {
              acc[cy][cx] += wv * smem[(sy_base + cy) * smem_pitch + sx0 + cx + i];
            }
          }
        }
      }
    } else {
    // RX == 4: 4-cell register sliding window via aligned float4 (LDS.128) loads (up to 4x fewer LDS).
    const int rem = offset_x & 3;
    const int base_v4 = (offset_x >> 2) + threadIdx.x;
    const int pitch_v4 = smem_pitch >> 2;
    const float4* __restrict__ smem_v4 = reinterpret_cast<const float4*>(smem);

    for (int wy = 0; wy < side; ++wy) {
      const int sy_base = offset_y + threadIdx.y * RY + wy;
      const int w_row_off = wy * side;

      float4 cur[RY];
      int v_idx = base_v4;
      #pragma unroll
      for (int cy = 0; cy < RY; ++cy) {
        cur[cy] = smem_v4[(sy_base + cy) * pitch_v4 + v_idx];
      }

      int i = 0;
      if (rem != 0) {
        ++v_idx;
        if (rem == 1) {
          const float w0 = load_weight<UseConstW>(w_global, const_off, w_row_off + 0);
          const float w1 = load_weight<UseConstW>(w_global, const_off, w_row_off + 1);
          const float w2 = load_weight<UseConstW>(w_global, const_off, w_row_off + 2);
          #pragma unroll
          for (int cy = 0; cy < RY; ++cy) {
            const float4 nxt = smem_v4[(sy_base + cy) * pitch_v4 + v_idx];
            acc[cy][0] += w0 * cur[cy].y;
            acc[cy][1] += w0 * cur[cy].z;
            acc[cy][2] += w0 * cur[cy].w;
            acc[cy][3] += w0 * nxt.x;
            acc[cy][0] += w1 * cur[cy].z;
            acc[cy][1] += w1 * cur[cy].w;
            acc[cy][2] += w1 * nxt.x;
            acc[cy][3] += w1 * nxt.y;
            acc[cy][0] += w2 * cur[cy].w;
            acc[cy][1] += w2 * nxt.x;
            acc[cy][2] += w2 * nxt.y;
            acc[cy][3] += w2 * nxt.z;
            cur[cy] = nxt;
          }
          i = 3;
        } else if (rem == 2) {
          const float w0 = load_weight<UseConstW>(w_global, const_off, w_row_off + 0);
          const float w1 = load_weight<UseConstW>(w_global, const_off, w_row_off + 1);
          #pragma unroll
          for (int cy = 0; cy < RY; ++cy) {
            const float4 nxt = smem_v4[(sy_base + cy) * pitch_v4 + v_idx];
            acc[cy][0] += w0 * cur[cy].z;
            acc[cy][1] += w0 * cur[cy].w;
            acc[cy][2] += w0 * nxt.x;
            acc[cy][3] += w0 * nxt.y;
            acc[cy][0] += w1 * cur[cy].w;
            acc[cy][1] += w1 * nxt.x;
            acc[cy][2] += w1 * nxt.y;
            acc[cy][3] += w1 * nxt.z;
            cur[cy] = nxt;
          }
          i = 2;
        } else {
          const float w0 = load_weight<UseConstW>(w_global, const_off, w_row_off + 0);
          #pragma unroll
          for (int cy = 0; cy < RY; ++cy) {
            const float4 nxt = smem_v4[(sy_base + cy) * pitch_v4 + v_idx];
            acc[cy][0] += w0 * cur[cy].w;
            acc[cy][1] += w0 * nxt.x;
            acc[cy][2] += w0 * nxt.y;
            acc[cy][3] += w0 * nxt.z;
            cur[cy] = nxt;
          }
          i = 1;
        }
      }

      for (; i + 4 <= 2 * rb; i += 4) {
        ++v_idx;
        const float w0 = load_weight<UseConstW>(w_global, const_off, w_row_off + i);
        const float w1 = load_weight<UseConstW>(w_global, const_off, w_row_off + i + 1);
        const float w2 = load_weight<UseConstW>(w_global, const_off, w_row_off + i + 2);
        const float w3 = load_weight<UseConstW>(w_global, const_off, w_row_off + i + 3);
        #pragma unroll
        for (int cy = 0; cy < RY; ++cy) {
          const float4 nxt = smem_v4[(sy_base + cy) * pitch_v4 + v_idx];
          acc[cy][0] += w0 * cur[cy].x;
          acc[cy][1] += w0 * cur[cy].y;
          acc[cy][2] += w0 * cur[cy].z;
          acc[cy][3] += w0 * cur[cy].w;
          acc[cy][0] += w1 * cur[cy].y;
          acc[cy][1] += w1 * cur[cy].z;
          acc[cy][2] += w1 * cur[cy].w;
          acc[cy][3] += w1 * nxt.x;
          acc[cy][0] += w2 * cur[cy].z;
          acc[cy][1] += w2 * cur[cy].w;
          acc[cy][2] += w2 * nxt.x;
          acc[cy][3] += w2 * nxt.y;
          acc[cy][0] += w3 * cur[cy].w;
          acc[cy][1] += w3 * nxt.x;
          acc[cy][2] += w3 * nxt.y;
          acc[cy][3] += w3 * nxt.z;
          cur[cy] = nxt;
        }
      }

      // Tail: 1..4 taps remain (side - i in {1, 2, 3, 4}).
      const float wt0 = load_weight<UseConstW>(w_global, const_off, w_row_off + i);
      #pragma unroll
      for (int cy = 0; cy < RY; ++cy) {
        acc[cy][0] += wt0 * cur[cy].x;
        acc[cy][1] += wt0 * cur[cy].y;
        acc[cy][2] += wt0 * cur[cy].z;
        acc[cy][3] += wt0 * cur[cy].w;
      }
      if (i + 1 <= 2 * rb) {
        ++v_idx;
        const float wt1 = load_weight<UseConstW>(w_global, const_off, w_row_off + i + 1);
        const bool has2 = (i + 2 <= 2 * rb);
        const bool has3 = (i + 3 <= 2 * rb);
        const float wt2 = has2 ? load_weight<UseConstW>(w_global, const_off, w_row_off + i + 2) : 0.0f;
        const float wt3 = has3 ? load_weight<UseConstW>(w_global, const_off, w_row_off + i + 3) : 0.0f;
        #pragma unroll
        for (int cy = 0; cy < RY; ++cy) {
          const float4 nxt = smem_v4[(sy_base + cy) * pitch_v4 + v_idx];
          acc[cy][0] += wt1 * cur[cy].y;
          acc[cy][1] += wt1 * cur[cy].z;
          acc[cy][2] += wt1 * cur[cy].w;
          acc[cy][3] += wt1 * nxt.x;
          if (has2) {
            acc[cy][0] += wt2 * cur[cy].z;
            acc[cy][1] += wt2 * cur[cy].w;
            acc[cy][2] += wt2 * nxt.x;
            acc[cy][3] += wt2 * nxt.y;
          }
          if (has3) {
            acc[cy][0] += wt3 * cur[cy].w;
            acc[cy][1] += wt3 * nxt.x;
            acc[cy][2] += wt3 * nxt.y;
            acc[cy][3] += wt3 * nxt.z;
          }
        }
      }
    }
    }
  }

  const int x0 = tile_x0 + threadIdx.x * RX;
  const int y0 = tile_y0 + threadIdx.y * RY;
  #pragma unroll
  for (int cy = 0; cy < RY; ++cy) {
    const int y = y0 + cy;
    if (y >= ny) continue;
    float* __restrict__ urow = U + static_cast<size_t>(y) * nx;
    #pragma unroll
    for (int cx = 0; cx < RX; ++cx) {
      const int x = x0 + cx;
      if (x < nx) urow[x] = acc[cy][cx];
    }
  }
}

// Single-kernel shared-memory tiled convolution.
template <int RX, int RY, bool UseConstW>
__global__ void conv_tiled_single(const float* __restrict__ state, int src, const float* __restrict__ w,
                                  int const_off, int rb, int nx, int ny, int smem_pitch,
                                  float* __restrict__ U) {
  extern __shared__ float smem[];
  const int out_w = blockDim.x * RX;
  const int out_h = blockDim.y * RY;
  const int tile_w = out_w + 2 * rb;
  const int tile_h = out_h + 2 * rb;
  const int tile_x0 = blockIdx.x * out_w;
  const int tile_y0 = blockIdx.y * out_h;

  load_tile_to_smem(state, src, nx, ny, tile_x0 - rb, tile_y0 - rb, tile_w, tile_h, smem_pitch, smem);
  __syncthreads();

  convolve_from_smem<RX, RY, UseConstW>(smem, smem_pitch, rb, w, const_off, rb, nx, ny, tile_x0, tile_y0, U);
}

// Channel-grouped descriptor passed by value for fuse_src=true (up to kMaxKernels per channel).
struct KernelGroupDesc {
  int count = 0;
  int rb[kMaxKernels];
  int const_off[kMaxKernels];
  const float* w_ptr[kMaxKernels];
  float* u_ptr[kMaxKernels];
};

// Multi-kernel shared-memory tiled convolution: loads the (tile + max_rb apron) once per
// source channel and evaluates every kernel reading from that channel against the same SMEM tile.
template <int RX, int RY>
__global__ void conv_tiled_fused(const float* __restrict__ state, int src, int max_rb, int nx, int ny,
                                 int smem_pitch, KernelGroupDesc desc) {
  extern __shared__ float smem[];
  const int out_w = blockDim.x * RX;
  const int out_h = blockDim.y * RY;
  const int tile_w = out_w + 2 * max_rb;
  const int tile_h = out_h + 2 * max_rb;
  const int tile_x0 = blockIdx.x * out_w;
  const int tile_y0 = blockIdx.y * out_h;

  load_tile_to_smem(state, src, nx, ny, tile_x0 - max_rb, tile_y0 - max_rb, tile_w, tile_h, smem_pitch, smem);
  __syncthreads();

  for (int j = 0; j < desc.count; ++j) {
    if (desc.const_off[j] >= 0) {
      convolve_from_smem<RX, RY, true>(smem, smem_pitch, max_rb, desc.w_ptr[j], desc.const_off[j], desc.rb[j],
                                       nx, ny, tile_x0, tile_y0, desc.u_ptr[j]);
    } else {
      convolve_from_smem<RX, RY, false>(smem, smem_pitch, max_rb, desc.w_ptr[j], -1, desc.rb[j],
                                        nx, ny, tile_x0, tile_y0, desc.u_ptr[j]);
    }
  }
}

void parse_coarsen(const std::string& s, int& rx, int& ry) {
  if (s == "1x1") {
    rx = 1;
    ry = 1;
  } else if (s == "2x1") {
    rx = 2;
    ry = 1;
  } else if (s == "4x1") {
    rx = 4;
    ry = 1;
  } else if (s == "2x2") {
    rx = 2;
    ry = 2;
  } else if (s == "4x2") {
    rx = 4;
    ry = 2;
  } else {
    throw std::runtime_error("gpu_tiled: unknown coarsen '" + s + "' (expected 1x1|2x1|4x1|2x2|4x2)");
  }
}

template <typename Fn>
void ensure_dynamic_smem(Fn kernel, size_t smem_bytes, int max_optin_smem) {
  if (smem_bytes > static_cast<size_t>(max_optin_smem)) {
    throw UnsupportedConfig("gpu_tiled: requires " + std::to_string(smem_bytes) +
                            " B shared memory per block, device opt-in max is " +
                            std::to_string(max_optin_smem) + " B");
  }
  if (smem_bytes > 49152) {
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(smem_bytes)));
  }
}

template <int RX, int RY>
void check_smem_for_pair(size_t max_smem_bytes, bool fuse_src, bool has_const, bool has_global, int max_optin) {
  if (fuse_src) {
    ensure_dynamic_smem(conv_tiled_fused<RX, RY>, max_smem_bytes, max_optin);
  } else {
    if (has_const) ensure_dynamic_smem(conv_tiled_single<RX, RY, true>, max_smem_bytes, max_optin);
    if (has_global) ensure_dynamic_smem(conv_tiled_single<RX, RY, false>, max_smem_bytes, max_optin);
  }
}

template <int RX, int RY>
void launch_single_kernel(dim3 grid, dim3 block, size_t smem_bytes, const float* state, int src,
                          const float* w_global, int const_off, int rb, int nx, int ny, int smem_pitch,
                          float* U) {
  if (const_off >= 0) {
    conv_tiled_single<RX, RY, true><<<grid, block, smem_bytes>>>(state, src, w_global, const_off, rb, nx, ny,
                                                                 smem_pitch, U);
  } else {
    conv_tiled_single<RX, RY, false><<<grid, block, smem_bytes>>>(state, src, w_global, -1, rb, nx, ny,
                                                                  smem_pitch, U);
  }
  CUDA_CHECK_LAST();
}

}  // namespace

// ---- host side (overrides GpuNaive::init_extra / conv_stage; transfers & growth unchanged) -

std::string GpuTiled::knob_string() const {
  return GpuNaive::knob_string() + ";coarsen=" + std::to_string(rx_) + "x" + std::to_string(ry_) +
         ";fuse_src=" + (fuse_src_ ? "true" : "false") + ";const_w=" + (const_w_ ? "true" : "false");
}

void GpuTiled::init_extra(const Knobs& knobs) {
  // Default to warp-aligned 32x8 when caller did not specify `block`, without disturbing
  // Knobs::unused_keys() tracking on the original Knobs object.
  if (!knobs.has("block")) {
    block_ = parse_block("32x8");
    grid_ = dim3((nx_ + block_.x - 1) / block_.x, (ny_ + block_.y - 1) / block_.y, 1);
  }

  parse_coarsen(knobs.get_str("coarsen", "2x2"), rx_, ry_);
  fuse_src_ = knobs.get_bool("fuse_src", true);
  const_w_ = knobs.get_bool("const_w", true);

  const int out_w = static_cast<int>(block_.x) * rx_;
  const int out_h = static_cast<int>(block_.y) * ry_;
  tiled_grid_ = dim3((nx_ + out_w - 1) / out_w, (ny_ + out_h - 1) / out_h, 1);

  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&max_optin_smem_, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));

  // Populate __constant__ weight cache once at init for kernels that fit in 64 KiB.
  const size_t nk = baked_.kernels.size();
  const_offsets_.assign(nk, -1);
  bool has_const = false;
  bool has_global = false;

  if (const_w_) {
    std::vector<float> host_const;
    host_const.reserve(kMaxConstFloats);
    for (size_t k = 0; k < nk; ++k) {
      const size_t len = baked_.kernels[k].wf.size();
      if (host_const.size() + len <= static_cast<size_t>(kMaxConstFloats)) {
        const_offsets_[k] = static_cast<int>(host_const.size());
        host_const.insert(host_const.end(), baked_.kernels[k].wf.begin(), baked_.kernels[k].wf.end());
        has_const = true;
      } else {
        has_global = true;
      }
    }
    if (!host_const.empty()) {
      CUDA_CHECK(cudaMemcpyToSymbol(c_weights, host_const.data(), host_const.size() * sizeof(float)));
    }
  } else {
    has_global = true;
  }

  // Group kernels by source channel for fuse_src=true.
  for (int c = 0; c < kNumChannels; ++c) {
    channel_groups_[c] = ChannelGroup{c, 0, {}};
  }
  for (size_t k = 0; k < nk; ++k) {
    const BakedKernel& bk = baked_.kernels[k];
    ChannelGroup& cg = channel_groups_[bk.src];
    cg.max_rb = std::max(cg.max_rb, bk.rb);
    cg.kernel_indices.push_back(static_cast<int>(k));
  }

  // Validate dynamic SMEM requirements and opt-in (>48 KiB) if supported by the GPU.
  const int max_rb = baked_.max_rb();
  const int max_tile_w = out_w + 2 * max_rb;
  const int max_tile_h = out_h + 2 * max_rb;
  const int max_pitch = compute_smem_pitch(max_tile_w, rx_);
  const size_t max_smem_bytes = static_cast<size_t>(max_pitch) * max_tile_h * sizeof(float);

  const int code = rx_ * 10 + ry_;
  switch (code) {
    case 11:
      check_smem_for_pair<1, 1>(max_smem_bytes, fuse_src_, has_const, has_global, max_optin_smem_);
      break;
    case 21:
      check_smem_for_pair<2, 1>(max_smem_bytes, fuse_src_, has_const, has_global, max_optin_smem_);
      break;
    case 41:
      check_smem_for_pair<4, 1>(max_smem_bytes, fuse_src_, has_const, has_global, max_optin_smem_);
      break;
    case 22:
      check_smem_for_pair<2, 2>(max_smem_bytes, fuse_src_, has_const, has_global, max_optin_smem_);
      break;
    case 42:
      check_smem_for_pair<4, 2>(max_smem_bytes, fuse_src_, has_const, has_global, max_optin_smem_);
      break;
    default:
      throw std::runtime_error("gpu_tiled: internal unsupported coarsen code");
  }
}

void GpuTiled::conv_stage() {
  const int out_w = static_cast<int>(block_.x) * rx_;
  const int out_h = static_cast<int>(block_.y) * ry_;
  const int code = rx_ * 10 + ry_;

  if (fuse_src_) {
    for (int c = 0; c < kNumChannels; ++c) {
      const ChannelGroup& cg = channel_groups_[c];
      if (cg.kernel_indices.empty()) continue;

      const int tile_w = out_w + 2 * cg.max_rb;
      const int tile_h = out_h + 2 * cg.max_rb;
      const int pitch = compute_smem_pitch(tile_w, rx_);
      const size_t smem_bytes = static_cast<size_t>(pitch) * tile_h * sizeof(float);

      KernelGroupDesc desc{};
      desc.count = static_cast<int>(cg.kernel_indices.size());
      for (int j = 0; j < desc.count; ++j) {
        const int k = cg.kernel_indices[j];
        desc.rb[j] = baked_.kernels[k].rb;
        desc.const_off[j] = const_offsets_[k];
        desc.w_ptr[j] = d_weights_ + baked_.offsets[k];
        desc.u_ptr[j] = d_U_ + static_cast<size_t>(k) * cells();
      }

      switch (code) {
        case 11:
          conv_tiled_fused<1, 1><<<tiled_grid_, block_, smem_bytes>>>(d_cur_, c, cg.max_rb, nx_, ny_, pitch, desc);
          break;
        case 21:
          conv_tiled_fused<2, 1><<<tiled_grid_, block_, smem_bytes>>>(d_cur_, c, cg.max_rb, nx_, ny_, pitch, desc);
          break;
        case 41:
          conv_tiled_fused<4, 1><<<tiled_grid_, block_, smem_bytes>>>(d_cur_, c, cg.max_rb, nx_, ny_, pitch, desc);
          break;
        case 22:
          conv_tiled_fused<2, 2><<<tiled_grid_, block_, smem_bytes>>>(d_cur_, c, cg.max_rb, nx_, ny_, pitch, desc);
          break;
        case 42:
          conv_tiled_fused<4, 2><<<tiled_grid_, block_, smem_bytes>>>(d_cur_, c, cg.max_rb, nx_, ny_, pitch, desc);
          break;
      }
      CUDA_CHECK_LAST();
    }
    return;
  }

  for (size_t k = 0; k < baked_.kernels.size(); ++k) {
    const BakedKernel& bk = baked_.kernels[k];
    const int tile_w = out_w + 2 * bk.rb;
    const int tile_h = out_h + 2 * bk.rb;
    const int pitch = compute_smem_pitch(tile_w, rx_);
    const size_t smem_bytes = static_cast<size_t>(pitch) * tile_h * sizeof(float);
    const float* w_global = d_weights_ + baked_.offsets[k];
    float* u_out = d_U_ + k * cells();

    switch (code) {
      case 11:
        launch_single_kernel<1, 1>(tiled_grid_, block_, smem_bytes, d_cur_, bk.src, w_global, const_offsets_[k],
                                   bk.rb, nx_, ny_, pitch, u_out);
        break;
      case 21:
        launch_single_kernel<2, 1>(tiled_grid_, block_, smem_bytes, d_cur_, bk.src, w_global, const_offsets_[k],
                                   bk.rb, nx_, ny_, pitch, u_out);
        break;
      case 41:
        launch_single_kernel<4, 1>(tiled_grid_, block_, smem_bytes, d_cur_, bk.src, w_global, const_offsets_[k],
                                   bk.rb, nx_, ny_, pitch, u_out);
        break;
      case 22:
        launch_single_kernel<2, 2>(tiled_grid_, block_, smem_bytes, d_cur_, bk.src, w_global, const_offsets_[k],
                                   bk.rb, nx_, ny_, pitch, u_out);
        break;
      case 42:
        launch_single_kernel<4, 2>(tiled_grid_, block_, smem_bytes, d_cur_, bk.src, w_global, const_offsets_[k],
                                   bk.rb, nx_, ny_, pitch, u_out);
        break;
    }
  }
}

}  // namespace lenia
