#include "impls/gpu_all/gpu_all.cuh"

#include <cuda_fp16.h>
#include <cufftXt.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/lenia_math.h"
#include "core/preset.h"
#include "util/cuda_check.h"
#include "util/nvtx.h"
#include "util/timer.h"

namespace lenia {

namespace {

// ---- Constant memory for packed nonzero weights (spatial engine) --------------------------
// 60 KiB: holds all 15,592 aquarium weights in FP16 (31.2 KiB) or up to 15,360 in FP32.
constexpr int kMaxConstBytes = 60 * 1024;
__constant__ uint32_t c_weights_raw[kMaxConstBytes / sizeof(uint32_t)];

struct alignas(8) AllSpan {
  int16_t dy;
  int16_t dx_begin;
  int16_t dx_end;
  int16_t pad;
};

struct AllSrcTable {
  int src[kMaxKernels];
};

struct SpatialGroupDesc {
  int count;
  int max_rb;
  int k_idx[kMaxKernels];
  int rb[kMaxKernels];
  int span_off[kMaxKernels];
  int span_cnt[kMaxKernels];
  int w_off[kMaxKernels];
  float inv_w_sum[kMaxKernels];
};

const char* cufft_err_str(cufftResult r) {
  switch (r) {
    case CUFFT_SUCCESS: return "CUFFT_SUCCESS";
    case CUFFT_INVALID_PLAN: return "CUFFT_INVALID_PLAN";
    case CUFFT_ALLOC_FAILED: return "CUFFT_ALLOC_FAILED";
    case CUFFT_INVALID_VALUE: return "CUFFT_INVALID_VALUE";
    case CUFFT_INTERNAL_ERROR: return "CUFFT_INTERNAL_ERROR";
    case CUFFT_EXEC_FAILED: return "CUFFT_EXEC_FAILED";
    case CUFFT_SETUP_FAILED: return "CUFFT_SETUP_FAILED";
    case CUFFT_INVALID_SIZE: return "CUFFT_INVALID_SIZE";
    case CUFFT_NOT_SUPPORTED: return "CUFFT_NOT_SUPPORTED";
    default: return "CUFFT_ERROR";
  }
}

void check_cufft_init(cufftResult r, const char* what) {
  if (r == CUFFT_SUCCESS) return;
  if (r == CUFFT_ALLOC_FAILED) throw OutOfDeviceMemory(std::string("gpu_all: ") + what + " alloc failed");
  if (r == CUFFT_NOT_SUPPORTED || r == CUFFT_INVALID_SIZE)
    throw UnsupportedConfig(std::string("gpu_all: ") + what + " (" + cufft_err_str(r) + ")");
  throw std::runtime_error(std::string("gpu_all: ") + what + " (" + cufft_err_str(r) + ")");
}

#define ALL_CUFFT_CHECK(expr)                                                                      \
  do {                                                                                             \
    cufftResult _r = (expr);                                                                       \
    if (_r != CUFFT_SUCCESS) {                                                                     \
      std::fprintf(stderr, "cuFFT error %s (%d) at %s:%d\n  in: %s\n", cufft_err_str(_r),          \
                   static_cast<int>(_r), __FILE__, __LINE__, #expr);                               \
      std::abort();                                                                                \
    }                                                                                              \
  } while (0)

bool is_pow2(int v) { return v > 0 && (v & (v - 1)) == 0; }

int align_up(int v, int a) { return ((v + a - 1) / a) * a; }

__device__ __forceinline__ int wrap_any(int i, int n) {
  if (i >= 0 && i < n) return i;
  if (i >= n && i < 2 * n) return i - n;
  if (i < 0 && i >= -n) return i + n;
  const int r = i % n;
  return r < 0 ? r + n : r;
}

// ---- FFT kernels --------------------------------------------------------------------------

__global__ void all_fft_embed_kernel(const double* __restrict__ w, int rb, int nx, int ny,
                                     double* __restrict__ grid) {
  const int side = 2 * rb + 1;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= side * side) return;
  const int dy = t / side - rb;
  const int dx = t % side - rb;
  const int y = ((-dy) % ny + ny) % ny;
  const int x = ((-dx) % nx + nx) % nx;
  grid[static_cast<size_t>(y) * nx + x] = w[t];
}

template <typename KT>
__device__ __forceinline__ void store_k_bin(KT* out, size_t i, double re, double im);

template <>
__device__ __forceinline__ void store_k_bin<float>(float* out, size_t i, double re, double) {
  out[i] = static_cast<float>(re);
}
template <>
__device__ __forceinline__ void store_k_bin<float2>(float2* out, size_t i, double re, double im) {
  out[i] = make_float2(static_cast<float>(re), static_cast<float>(im));
}
template <>
__device__ __forceinline__ void store_k_bin<__half>(__half* out, size_t i, double re, double) {
  out[i] = __float2half(static_cast<float>(re));
}
template <>
__device__ __forceinline__ void store_k_bin<__half2>(__half2* out, size_t i, double re, double im) {
  out[i] = __floats2half2_rn(static_cast<float>(re), static_cast<float>(im));
}

template <typename KT>
__global__ void all_fft_store_spec(const double2* __restrict__ spec, size_t nh, double scale,
                                   KT* __restrict__ out, unsigned* max_im_bits) {
  extern __shared__ float s_max[];
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  float a = 0.0f;
  if (i < nh) {
    const double2 v = spec[i];
    const double re = v.x * scale;
    const double im = v.y * scale;
    store_k_bin(out, i, re, im);
    a = fabsf(static_cast<float>(im));
  }
  s_max[threadIdx.x] = a;
  __syncthreads();
  for (unsigned s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s) s_max[threadIdx.x] = fmaxf(s_max[threadIdx.x], s_max[threadIdx.x + s]);
    __syncthreads();
  }
  if (threadIdx.x == 0 && s_max[0] > 0.0f) atomicMax(max_im_bits, __float_as_uint(s_max[0]));
}

__device__ __forceinline__ float2 cmul_val(float2 a, float b) { return make_float2(a.x * b, a.y * b); }
__device__ __forceinline__ float2 cmul_val(float2 a, float2 b) {
  return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
__device__ __forceinline__ __half2 cmul_val(__half2 a, __half b) { return __hmul2(a, __half2half2(b)); }
__device__ __forceinline__ __half2 cmul_val(__half2 a, __half2 b) {
  const float2 af = __half22float2(a);
  const float2 bf = __half22float2(b);
  return __floats2half2_rn(af.x * bf.x - af.y * bf.y, af.x * bf.y + af.y * bf.x);
}

template <typename C, typename KT>
__global__ void all_spectral_mul(const C* __restrict__ S, const KT* __restrict__ K, AllSrcTable st,
                                 int k0, int nb, size_t nh, C* __restrict__ P) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nh) return;
  const C s0 = __ldg(&S[i]);
  const C s1 = __ldg(&S[nh + i]);
  const C s2 = __ldg(&S[2 * nh + i]);
  for (int j = 0; j < nb; ++j) {
    const int k = k0 + j;
    const int src = st.src[k];
    const C s = src == 0 ? s0 : (src == 1 ? s1 : s2);
    P[static_cast<size_t>(j) * nh + i] = cmul_val(s, __ldg(&K[static_cast<size_t>(k) * nh + i]));
  }
}

// ---- Spatial All-In-One kernels (SoA + SMEM apron + 4x2 coarsen + fuse_src + row-span zeroskip + FP16/FP32)

// FP32 spatial fused kernel: 4x2 register blocking per thread, planar SoA tile load, warp-coherent row-spans.
template <bool UseConstW>
__global__ void all_conv_spatial_fp32(const float* __restrict__ plane, int nx, int ny,
                                      SpatialGroupDesc grp, const AllSpan* __restrict__ spans,
                                      const float* __restrict__ w_packed, int smem_pitch,
                                      float* __restrict__ U_base) {
  extern __shared__ float smem[];
  constexpr int RX = 4;
  constexpr int RY = 2;

  const int halo = grp.max_rb;
  const int tile_x0 = static_cast<int>(blockIdx.x * blockDim.x) * RX;
  const int tile_y0 = static_cast<int>(blockIdx.y * blockDim.y) * RY;
  const int out_w = static_cast<int>(blockDim.x) * RX;
  const int out_h = static_cast<int>(blockDim.y) * RY;
  const int tile_w = out_w + 2 * halo;
  const int tile_h = out_h + 2 * halo;
  const int src_x0 = tile_x0 - halo;
  const int src_y0 = tile_y0 - halo;

  // Cooperatively load planar SoA tile + halo apron into SMEM (coalesced!).
  for (int ly = threadIdx.y; ly < tile_h; ly += blockDim.y) {
    const int gy = wrap_any(src_y0 + ly, ny);
    const float* __restrict__ grow = plane + static_cast<size_t>(gy) * nx;
    float* __restrict__ srow = smem + ly * smem_pitch;
    for (int lx = threadIdx.x; lx < tile_w; lx += blockDim.x) {
      const int gx = wrap_any(src_x0 + lx, nx);
      srow[lx] = __ldg(&grow[gx]);
    }
  }
  __syncthreads();

  const int sx0 = halo + static_cast<int>(threadIdx.x) * RX;
  const int sy0 = halo + static_cast<int>(threadIdx.y) * RY;
  const int gx0 = tile_x0 + static_cast<int>(threadIdx.x) * RX;
  const int gy0 = tile_y0 + static_cast<int>(threadIdx.y) * RY;
  const size_t cells = static_cast<size_t>(nx) * ny;
  const float* __restrict__ c_wf = reinterpret_cast<const float*>(c_weights_raw);

  for (int g = 0; g < grp.count; ++g) {
    const int k = grp.k_idx[g];
    const int sp_off = grp.span_off[g];
    const int sp_cnt = grp.span_cnt[g];
    int wp_idx = grp.w_off[g];

    float acc[RY][RX] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    for (int s = 0; s < sp_cnt; ++s) {
      const AllSpan sp = spans[sp_off + s];
      const float* __restrict__ sr0 = smem + (sy0 + sp.dy) * smem_pitch + sx0;
      const float* __restrict__ sr1 = sr0 + smem_pitch;
      for (int dx = sp.dx_begin; dx <= sp.dx_end; ++dx) {
        const float wv = UseConstW ? c_wf[wp_idx++] : __ldg(&w_packed[wp_idx++]);
        acc[0][0] = fmaf(wv, sr0[dx + 0], acc[0][0]);
        acc[0][1] = fmaf(wv, sr0[dx + 1], acc[0][1]);
        acc[0][2] = fmaf(wv, sr0[dx + 2], acc[0][2]);
        acc[0][3] = fmaf(wv, sr0[dx + 3], acc[0][3]);
        acc[1][0] = fmaf(wv, sr1[dx + 0], acc[1][0]);
        acc[1][1] = fmaf(wv, sr1[dx + 1], acc[1][1]);
        acc[1][2] = fmaf(wv, sr1[dx + 2], acc[1][2]);
        acc[1][3] = fmaf(wv, sr1[dx + 3], acc[1][3]);
      }
    }

    float* __restrict__ U = U_base + static_cast<size_t>(k) * cells;
    #pragma unroll
    for (int cy = 0; cy < RY; ++cy) {
      const int gy = gy0 + cy;
      if (gy < ny) {
        #pragma unroll
        for (int cx = 0; cx < RX; ++cx) {
          const int gx = gx0 + cx;
          if (gx < nx) U[static_cast<size_t>(gy) * nx + gx] = acc[cy][cx];
        }
      }
    }
  }
}

// FP16 spatial fused kernel: __half SMEM (2x smaller!), 4x2 register blocking with __hfma2,
// per-span FP32 reduction (eliminates FP16 accumulation swamping), warp-coherent row-spans.
template <bool UseConstW>
__global__ void all_conv_spatial_fp16(const __half* __restrict__ plane, int nx, int ny,
                                      SpatialGroupDesc grp, const AllSpan* __restrict__ spans,
                                      const __half* __restrict__ w_packed, int smem_pitch,
                                      float* __restrict__ U_base) {
  extern __shared__ __half smem_h[];
  constexpr int RX = 4;
  constexpr int RY = 2;

  const int halo = grp.max_rb;
  const int tile_x0 = static_cast<int>(blockIdx.x * blockDim.x) * RX;
  const int tile_y0 = static_cast<int>(blockIdx.y * blockDim.y) * RY;
  const int out_w = static_cast<int>(blockDim.x) * RX;
  const int out_h = static_cast<int>(blockDim.y) * RY;
  const int tile_w = out_w + 2 * halo;
  const int tile_h = out_h + 2 * halo;
  const int src_x0 = tile_x0 - halo;
  const int src_y0 = tile_y0 - halo;

  for (int ly = threadIdx.y; ly < tile_h; ly += blockDim.y) {
    const int gy = wrap_any(src_y0 + ly, ny);
    const __half* __restrict__ grow = plane + static_cast<size_t>(gy) * nx;
    __half* __restrict__ srow = smem_h + ly * smem_pitch;
    for (int lx = threadIdx.x; lx < tile_w; lx += blockDim.x) {
      const int gx = wrap_any(src_x0 + lx, nx);
      srow[lx] = __ldg(&grow[gx]);
    }
  }
  __syncthreads();

  const int sx0 = halo + static_cast<int>(threadIdx.x) * RX;
  const int sy0 = halo + static_cast<int>(threadIdx.y) * RY;
  const int gx0 = tile_x0 + static_cast<int>(threadIdx.x) * RX;
  const int gy0 = tile_y0 + static_cast<int>(threadIdx.y) * RY;
  const size_t cells = static_cast<size_t>(nx) * ny;
  const __half* __restrict__ c_wh = reinterpret_cast<const __half*>(c_weights_raw);

  for (int g = 0; g < grp.count; ++g) {
    const int k = grp.k_idx[g];
    const int sp_off = grp.span_off[g];
    const int sp_cnt = grp.span_cnt[g];
    int wp_idx = grp.w_off[g];
    const float inv_s = grp.inv_w_sum[g];

    float acc[RY][RX] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    for (int s = 0; s < sp_cnt; ++s) {
      const AllSpan sp = spans[sp_off + s];
      const __half* __restrict__ sr0 = smem_h + (sy0 + sp.dy) * smem_pitch + sx0;
      const __half* __restrict__ sr1 = sr0 + smem_pitch;

      __half2 h0a = __float2half2_rn(0.0f), h0b = __float2half2_rn(0.0f);
      __half2 h1a = __float2half2_rn(0.0f), h1b = __float2half2_rn(0.0f);

      for (int dx = sp.dx_begin; dx <= sp.dx_end; ++dx) {
        const __half wv = UseConstW ? c_wh[wp_idx++] : __ldg(&w_packed[wp_idx++]);
        const __half2 w2 = __half2half2(wv);
        const __half2 r0a = __halves2half2(sr0[dx + 0], sr0[dx + 1]);
        const __half2 r0b = __halves2half2(sr0[dx + 2], sr0[dx + 3]);
        const __half2 r1a = __halves2half2(sr1[dx + 0], sr1[dx + 1]);
        const __half2 r1b = __halves2half2(sr1[dx + 2], sr1[dx + 3]);
        h0a = __hfma2(w2, r0a, h0a);
        h0b = __hfma2(w2, r0b, h0b);
        h1a = __hfma2(w2, r1a, h1a);
        h1b = __hfma2(w2, r1b, h1b);
      }

      const float2 f0a = __half22float2(h0a), f0b = __half22float2(h0b);
      const float2 f1a = __half22float2(h1a), f1b = __half22float2(h1b);
      acc[0][0] += f0a.x; acc[0][1] += f0a.y; acc[0][2] += f0b.x; acc[0][3] += f0b.y;
      acc[1][0] += f1a.x; acc[1][1] += f1a.y; acc[1][2] += f1b.x; acc[1][3] += f1b.y;
    }

    float* __restrict__ U = U_base + static_cast<size_t>(k) * cells;
    #pragma unroll
    for (int cy = 0; cy < RY; ++cy) {
      const int gy = gy0 + cy;
      if (gy < ny) {
        #pragma unroll
        for (int cx = 0; cx < RX; ++cx) {
          const int gx = gx0 + cx;
          if (gx < nx) U[static_cast<size_t>(gy) * nx + gx] = acc[cy][cx] * inv_s;
        }
      }
    }
  }
}

// ---- Coalesced planar SoA growth + update kernels -----------------------------------------

__global__ void all_growth_planar_fp32(const float* __restrict__ state, const float* __restrict__ U,
                                       CouplingTable cp, size_t cells, float* __restrict__ next) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= cells) return;
  float acc[kNumChannels] = {0.0f, 0.0f, 0.0f};
  for (int k = 0; k < cp.n; ++k) {
    acc[cp.dst[k]] += cp.coef[k] * growth_quad4(__ldg(&U[static_cast<size_t>(k) * cells + i]),
                                                cp.m[k], cp.s[k]);
  }
  for (int c = 0; c < kNumChannels; ++c) {
    const float a = __ldg(&state[static_cast<size_t>(c) * cells + i]);
    next[static_cast<size_t>(c) * cells + i] =
        clip01(cp.h_sum[c] > 0.0f ? a + acc[c] / cp.h_sum[c] : a);
  }
}

// Planar FP16 state with either FP16 U (FFT FP16) or FP32 U (Spatial FP16).
// Processes 2 adjacent cells per thread via __half2 loads/stores.
template <bool UisFp16>
__global__ void all_growth_planar_fp16(const __half2* __restrict__ state, const void* __restrict__ U_raw,
                                       CouplingTable cp, size_t pairs, float inv_state_scale,
                                       float state_scale, float u_scale, __half2* __restrict__ next) {
  const size_t p = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= pairs) return;
  float acc0[kNumChannels] = {0.0f, 0.0f, 0.0f};
  float acc1[kNumChannels] = {0.0f, 0.0f, 0.0f};

  for (int k = 0; k < cp.n; ++k) {
    float2 u;
    if constexpr (UisFp16) {
      const auto* U2 = static_cast<const __half2*>(U_raw);
      u = __half22float2(__ldg(&U2[static_cast<size_t>(k) * pairs + p]));
      u.x *= u_scale;
      u.y *= u_scale;
    } else {
      const auto* U2 = static_cast<const float2*>(U_raw);
      u = __ldg(&U2[static_cast<size_t>(k) * pairs + p]);
    }
    const int d = cp.dst[k];
    acc0[d] += cp.coef[k] * growth_quad4(u.x, cp.m[k], cp.s[k]);
    acc1[d] += cp.coef[k] * growth_quad4(u.y, cp.m[k], cp.s[k]);
  }

  for (int c = 0; c < kNumChannels; ++c) {
    const float2 a_s = __half22float2(__ldg(&state[static_cast<size_t>(c) * pairs + p]));
    const float a0 = a_s.x * inv_state_scale;
    const float a1 = a_s.y * inv_state_scale;
    const float n0 = clip01(cp.h_sum[c] > 0.0f ? a0 + acc0[c] / cp.h_sum[c] : a0);
    const float n1 = clip01(cp.h_sum[c] > 0.0f ? a1 + acc1[c] / cp.h_sum[c] : a1);
    next[static_cast<size_t>(c) * pairs + p] =
        __floats2half2_rn(n0 * state_scale, n1 * state_scale);
  }
}

}  // namespace

// ---- GpuAll host implementation -----------------------------------------------------------

GpuAll::~GpuAll() { release(); }

void GpuAll::destroy_fft_plans() {
  if (have_fwd_) cufftDestroy(plan_fwd_);
  if (have_inv_) cufftDestroy(plan_inv_);
  if (have_rem_) cufftDestroy(plan_inv_rem_);
  have_fwd_ = have_inv_ = have_rem_ = false;
  plan_fwd_ = plan_inv_ = plan_inv_rem_ = 0;
}

void GpuAll::release() {
  destroy_fft_plans();
  for (cudaEvent_t ev : step_events_) cudaEventDestroy(ev);
  step_events_.clear();
  cudaFree(d_cur_);
  cudaFree(d_next_);
  cudaFree(d_U_);
  cudaFree(d_work_);
  cudaFree(d_S_);
  cudaFree(d_K_);
  cudaFree(d_P_);
  cudaFree(d_spans_);
  cudaFree(d_w_packed_);
  d_cur_ = d_next_ = d_U_ = d_work_ = d_S_ = d_K_ = d_P_ = d_spans_ = d_w_packed_ = nullptr;
  if (h_stage_) {
    cudaFreeHost(h_stage_);
    h_stage_ = nullptr;
  }
  h_pageable_.clear();
  src_groups_.clear();
  t_h2d_.reset();
  t_d2h_.reset();
}

void GpuAll::ensure_step_events(int n) {
  const size_t need = static_cast<size_t>(n) * 3;
  if (step_events_.size() >= need) return;
  const size_t old = step_events_.size();
  step_events_.resize(need, nullptr);
  for (size_t i = old; i < need; ++i) CUDA_CHECK(cudaEventCreate(&step_events_[i]));
}

std::string GpuAll::knob_string() const {
  return "block=" + std::to_string(block_.x) + "x" + std::to_string(block_.y) +
         ";conv=" + (conv_ == ConvEngine::Fft ? "fft" : "spatial") +
         ";prec=" + (fp16_ ? "fp16" : "fp32") +
         ";pinned=" + (pinned_ ? "true" : "false");
}

void GpuAll::init(const LeniaModel& model, int nx, int ny, const Knobs& knobs) {
  release();

  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    cudaGetLastError();
    throw UnsupportedConfig("no CUDA device");
  }
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  const int cc = prop.major * 10 + prop.minor;

  const std::string cstr = knobs.get_str("conv", "fft");
  if (cstr == "fft") {
    conv_ = ConvEngine::Fft;
  } else if (cstr == "spatial") {
    conv_ = ConvEngine::Spatial;
  } else {
    throw std::runtime_error("gpu_all: unknown conv '" + cstr + "' (expected fft|spatial)");
  }

  const std::string pstr = knobs.get_str("prec", "fp32");
  if (pstr == "fp16") {
    fp16_ = true;
  } else if (pstr == "fp32") {
    fp16_ = false;
  } else {
    throw std::runtime_error("gpu_all: unknown prec '" + pstr + "' (expected fp16|fp32)");
  }

  if (fp16_ && !device_supports(Precision::FP16, cc)) {
    throw UnsupportedConfig("gpu_all: FP16 requires sm_53+");
  }
  if (fp16_ && (nx & 1) != 0) {
    throw UnsupportedConfig("gpu_all: FP16 requires even grid width nx");
  }
  if (conv_ == ConvEngine::Fft && fp16_ && (!is_pow2(nx) || !is_pow2(ny))) {
    throw UnsupportedConfig("gpu_all: FP16 cuFFT requires power-of-2 grid dimensions");
  }

  pinned_ = knobs.get_bool("pinned", true);
  block_ = parse_block(knobs.get_str("block", "32x8"));

  validate_model_for_grid(model, nx, ny);
  nx_ = nx;
  ny_ = ny;
  baked_ = bake_kernels(model);
  nk_ = static_cast<int>(baked_.kernels.size());
  if (nk_ > kMaxKernels) throw std::runtime_error("gpu_all: more than kMaxKernels kernels");

  couplings_ = CouplingTable{};
  couplings_.n = nk_;
  for (int k = 0; k < nk_; ++k) {
    const BakedKernel& bk = baked_.kernels[k];
    couplings_.dst[k] = bk.dst;
    couplings_.m[k] = static_cast<float>(bk.m);
    couplings_.s[k] = static_cast<float>(bk.s);
    couplings_.coef[k] = static_cast<float>(baked_.dt * bk.h);
    src_[k] = bk.src;
  }
  for (int c = 0; c < kNumChannels; ++c) couplings_.h_sum[c] = static_cast<float>(baked_.h_sum[c]);

  // Compute overflow-proof power-of-2 state scaling for FP16 FFT.
  state_scale_ = 1.0f;
  u_scale_ = 1.0f;
  if (conv_ == ConvEngine::Fft && fp16_) {
    double s = 1.0;
    while (static_cast<double>(cells()) * s > 32768.0) s *= 0.5;
    state_scale_ = static_cast<float>(s);
    u_scale_ = static_cast<float>(1.0 / (static_cast<double>(cells()) * s));
  }
  inv_state_scale_ = 1.0f / state_scale_;

  if (conv_ == ConvEngine::Fft) {
    init_fft();
  } else {
    init_spatial();
  }

  // Host staging buffer for set_state/get_state.
  if (pinned_) {
    CUDA_CHECK(cudaHostAlloc(&h_stage_, state_bytes(), cudaHostAllocDefault));
  } else {
    h_pageable_.assign(state_bytes(), 0);
  }
  t_h2d_.reset(new GpuTimer());
  t_d2h_.reset(new GpuTimer());
  times_ = {};
}

void GpuAll::init_fft() {
  nh_ = static_cast<size_t>(ny_) * (static_cast<size_t>(nx_) / 2 + 1);
  const size_t cplx_b = fp16_ ? sizeof(__half2) : sizeof(float2);
  const size_t real_b = fp16_ ? sizeof(__half) : sizeof(float);
  const size_t u_bytes = static_cast<size_t>(nk_) * cells() * real_b;

  // Check kernel symmetry so we know whether K spectra are real or complex.
  real_spectra_ = true;
  for (int k = 0; k < nk_; ++k) {
    const BakedKernel& bk = baked_.kernels[k];
    const int side = bk.side;
    for (int y = 0; y < side && real_spectra_; ++y) {
      for (int x = 0; x < side; ++x) {
        if (bk.w[static_cast<size_t>(y) * side + x] !=
            bk.w[static_cast<size_t>(side - 1 - y) * side + (side - 1 - x)]) {
          real_spectra_ = false;
          break;
        }
      }
    }
  }
  const size_t k_elem_b = real_spectra_ ? real_b : cplx_b;

  // Query init-only double D2Z workspace.
  {
    cufftHandle p = 0;
    check_cufft_init(cufftCreate(&p), "cufftCreate(bake)");
    check_cufft_init(cufftSetAutoAllocation(p, 0), "cufftSetAutoAllocation(bake)");
    int n[2] = {ny_, nx_};
    cufftResult r = cufftMakePlanMany(p, 2, n, nullptr, 1, 0, nullptr, 1, 0, CUFFT_D2Z, 1, &ws_bake_);
    cufftDestroy(p);
    check_cufft_init(r, "cufftMakePlanMany(bake)");
  }

  // Forward batched R2C plan (3 channels directly on planar d_cur_).
  {
    check_cufft_init(cufftCreate(&plan_fwd_), "cufftCreate(fwd)");
    have_fwd_ = true;
    check_cufft_init(cufftSetAutoAllocation(plan_fwd_, 0), "cufftSetAutoAllocation(fwd)");
    if (fp16_) {
      long long n64[2] = {ny_, nx_};
      check_cufft_init(cufftXtMakePlanMany(plan_fwd_, 2, n64, nullptr, 1, static_cast<long long>(cells()),
                                           CUDA_R_16F, nullptr, 1, static_cast<long long>(nh_),
                                           CUDA_C_16F, kNumChannels, &ws_fwd_, CUDA_C_16F),
                       "cufftXtMakePlanMany(fwd fp16)");
    } else {
      int n[2] = {ny_, nx_};
      check_cufft_init(cufftMakePlanMany(plan_fwd_, 2, n, nullptr, 1, static_cast<int>(cells()),
                                         nullptr, 1, static_cast<int>(nh_), CUFFT_R2C, kNumChannels,
                                         &ws_fwd_),
                       "cufftMakePlanMany(fwd fp32)");
    }
  }

  // Choose largest inv_batch <= nk_ that fits in device memory (preferring nk_ = 15).
  size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  const size_t budget = static_cast<size_t>(static_cast<double>(free_b) * 0.85);

  inv_batch_ = 1;
  ws_inv_ = 0;
  for (int b = nk_; b >= 1; --b) {
    size_t ws1 = 0, ws2 = 0;
    cufftHandle p1 = 0, p2 = 0;
    cufftResult r1 = cufftCreate(&p1);
    if (r1 != CUFFT_SUCCESS) continue;
    cufftSetAutoAllocation(p1, 0);
    if (fp16_) {
      long long n64[2] = {ny_, nx_};
      r1 = cufftXtMakePlanMany(p1, 2, n64, nullptr, 1, static_cast<long long>(nh_), CUDA_C_16F,
                               nullptr, 1, static_cast<long long>(cells()), CUDA_R_16F, b, &ws1,
                               CUDA_C_16F);
    } else {
      int n[2] = {ny_, nx_};
      r1 = cufftMakePlanMany(p1, 2, n, nullptr, 1, static_cast<int>(nh_), nullptr, 1,
                             static_cast<int>(cells()), CUFFT_C2R, b, &ws1);
    }
    const int rem = nk_ % b;
    cufftResult r2 = CUFFT_SUCCESS;
    if (r1 == CUFFT_SUCCESS && rem > 0) {
      r2 = cufftCreate(&p2);
      if (r2 == CUFFT_SUCCESS) {
        cufftSetAutoAllocation(p2, 0);
        if (fp16_) {
          long long n64[2] = {ny_, nx_};
          r2 = cufftXtMakePlanMany(p2, 2, n64, nullptr, 1, static_cast<long long>(nh_), CUDA_C_16F,
                                   nullptr, 1, static_cast<long long>(cells()), CUDA_R_16F, rem,
                                   &ws2, CUDA_C_16F);
        } else {
          int n[2] = {ny_, nx_};
          r2 = cufftMakePlanMany(p2, 2, n, nullptr, 1, static_cast<int>(nh_), nullptr, 1,
                                 static_cast<int>(cells()), CUFFT_C2R, rem, &ws2);
        }
      }
    }

    const size_t ws_max = std::max(std::max(ws_fwd_, std::max(ws1, ws2)), ws_bake_);
    const size_t s_bytes = static_cast<size_t>(kNumChannels) * nh_ * cplx_b;
    const size_t k_bytes = static_cast<size_t>(nk_) * nh_ * k_elem_b;
    const size_t p_bytes = static_cast<size_t>(b) * nh_ * cplx_b;
    const size_t need = 2 * state_bytes() + u_bytes + s_bytes + k_bytes + p_bytes + ws_max;

    if (r1 == CUFFT_SUCCESS && r2 == CUFFT_SUCCESS && (need <= budget || b == 1)) {
      inv_batch_ = b;
      ws_inv_ = std::max(ws1, ws2);
      plan_inv_ = p1;
      have_inv_ = true;
      if (rem > 0) {
        plan_inv_rem_ = p2;
        have_rem_ = true;
      }
      break;
    }
    cufftDestroy(p1);
    if (p2) cufftDestroy(p2);
  }

  const size_t ws_max = std::max(std::max(ws_fwd_, ws_inv_), ws_bake_);
  const size_t s_bytes = static_cast<size_t>(kNumChannels) * nh_ * cplx_b;
  const size_t k_bytes = static_cast<size_t>(nk_) * nh_ * k_elem_b;
  const size_t p_bytes = static_cast<size_t>(inv_batch_) * nh_ * cplx_b;
  const size_t total_need = 2 * state_bytes() + u_bytes + s_bytes + k_bytes + p_bytes + ws_max;
  require_device_memory(total_need, "gpu_all(fft)");

  CUDA_CHECK(cudaMalloc(&d_cur_, state_bytes()));
  CUDA_CHECK(cudaMalloc(&d_next_, state_bytes()));
  CUDA_CHECK(cudaMalloc(&d_U_, u_bytes));
  CUDA_CHECK(cudaMalloc(&d_S_, s_bytes));
  CUDA_CHECK(cudaMalloc(&d_K_, k_bytes));
  CUDA_CHECK(cudaMalloc(&d_P_, p_bytes));
  if (ws_max > 0) CUDA_CHECK(cudaMalloc(&d_work_, ws_max));

  check_cufft_init(cufftSetWorkArea(plan_fwd_, d_work_), "cufftSetWorkArea(fwd)");
  check_cufft_init(cufftSetWorkArea(plan_inv_, d_work_), "cufftSetWorkArea(inv)");
  if (have_rem_) check_cufft_init(cufftSetWorkArea(plan_inv_rem_, d_work_), "cufftSetWorkArea(rem)");

  bake_spectra_fft();
}

void GpuAll::bake_spectra_fft() {
  double* d_grid = nullptr;
  cufftDoubleComplex* d_spec = nullptr;
  unsigned* d_max_im = nullptr;
  CUDA_CHECK(cudaMalloc(&d_grid, cells() * sizeof(double)));
  CUDA_CHECK(cudaMalloc(&d_spec, nh_ * sizeof(cufftDoubleComplex)));
  CUDA_CHECK(cudaMalloc(&d_max_im, sizeof(unsigned)));
  CUDA_CHECK(cudaMemset(d_max_im, 0, sizeof(unsigned)));

  cufftHandle plan_bake = 0;
  check_cufft_init(cufftCreate(&plan_bake), "cufftCreate(bake)");
  check_cufft_init(cufftSetAutoAllocation(plan_bake, 0), "cufftSetAutoAllocation(bake)");
  int n[2] = {ny_, nx_};
  size_t ws = 0;
  check_cufft_init(cufftMakePlanMany(plan_bake, 2, n, nullptr, 1, 0, nullptr, 1, 0, CUFFT_D2Z, 1, &ws),
                   "cufftMakePlanMany(bake)");
  check_cufft_init(cufftSetWorkArea(plan_bake, d_work_), "cufftSetWorkArea(bake)");

  // For FP32, fold 1/(nx*ny) into Khat. For FP16, keep Khat unnormalized (peak=1.0) so it
  // doesn't underflow, and apply 1/(nx*ny*state_scale_) in growth_update.
  const double spec_scale = fp16_ ? 1.0 : (1.0 / static_cast<double>(cells()));

  const int tpb = 256;
  const int spec_blocks = static_cast<int>((nh_ + tpb - 1) / tpb);

  for (int k = 0; k < nk_; ++k) {
    const BakedKernel& bk = baked_.kernels[k];
    double* d_wk = nullptr;
    CUDA_CHECK(cudaMalloc(&d_wk, bk.w.size() * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_wk, bk.w.data(), bk.w.size() * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_grid, 0, cells() * sizeof(double)));

    const int w_blocks = (static_cast<int>(bk.w.size()) + tpb - 1) / tpb;
    all_fft_embed_kernel<<<w_blocks, tpb>>>(d_wk, bk.rb, nx_, ny_, d_grid);
    CUDA_CHECK_LAST();
    cudaFree(d_wk);

    ALL_CUFFT_CHECK(cufftExecD2Z(plan_bake, d_grid, d_spec));

    if (fp16_) {
      if (real_spectra_) {
        all_fft_store_spec<__half><<<spec_blocks, tpb, tpb * sizeof(float)>>>(
            reinterpret_cast<const double2*>(d_spec), nh_, spec_scale,
            static_cast<__half*>(d_K_) + static_cast<size_t>(k) * nh_, d_max_im);
      } else {
        all_fft_store_spec<__half2><<<spec_blocks, tpb, tpb * sizeof(float)>>>(
            reinterpret_cast<const double2*>(d_spec), nh_, spec_scale,
            static_cast<__half2*>(d_K_) + static_cast<size_t>(k) * nh_, d_max_im);
      }
    } else {
      if (real_spectra_) {
        all_fft_store_spec<float><<<spec_blocks, tpb, tpb * sizeof(float)>>>(
            reinterpret_cast<const double2*>(d_spec), nh_, spec_scale,
            static_cast<float*>(d_K_) + static_cast<size_t>(k) * nh_, d_max_im);
      } else {
        all_fft_store_spec<float2><<<spec_blocks, tpb, tpb * sizeof(float)>>>(
            reinterpret_cast<const double2*>(d_spec), nh_, spec_scale,
            static_cast<float2*>(d_K_) + static_cast<size_t>(k) * nh_, d_max_im);
      }
    }
    CUDA_CHECK_LAST();
  }

  CUDA_CHECK(cudaDeviceSynchronize());
  cufftDestroy(plan_bake);
  cudaFree(d_grid);
  cudaFree(d_spec);
  cudaFree(d_max_im);
}

void GpuAll::init_spatial() {
  // Spatial engine always stores U in FP32 (written once per cell per kernel) so growth stays exact.
  const size_t u_bytes = static_cast<size_t>(nk_) * cells() * sizeof(float);

  // Build row-span RLE nonzero weights and group kernels by source channel (fuse_src=true).
  std::vector<AllSpan> all_spans;
  std::vector<float> all_wf;
  std::vector<__half> all_wh;

  src_groups_.clear();
  for (int c = 0; c < kNumChannels; ++c) {
    SrcGroup grp{};
    grp.src = c;
    for (int k = 0; k < nk_; ++k) {
      const BakedKernel& bk = baked_.kernels[k];
      if (bk.src != c) continue;
      const int g = grp.count++;
      grp.k_idx[g] = k;
      grp.rb[g] = bk.rb;
      grp.max_rb = std::max(grp.max_rb, bk.rb);
      grp.span_off[g] = static_cast<int>(all_spans.size());
      grp.w_off[g] = fp16_ ? static_cast<int>(all_wh.size()) : static_cast<int>(all_wf.size());

      float w_max = 0.0f;
      for (float v : bk.wf) w_max = std::max(w_max, std::fabs(v));
      const float scale_w = (fp16_ && w_max > 0.0f) ? (1.0f / w_max) : 1.0f;
      double sum_q = 0.0;

      const int rb = bk.rb;
      const int side = bk.side;
      for (int dy = -rb; dy <= rb; ++dy) {
        const int row_base = (dy + rb) * side;
        int dx = -rb;
        while (dx <= rb) {
          if (bk.wf[row_base + (dx + rb)] == 0.0f) {
            ++dx;
            continue;
          }
          const int dx_begin = dx;
          while (dx <= rb && bk.wf[row_base + (dx + rb)] != 0.0f) {
            const float wv = bk.wf[row_base + (dx + rb)];
            if (fp16_) {
              const __half h = __float2half(wv * scale_w);
              all_wh.push_back(h);
              sum_q += static_cast<double>(__half2float(h));
            } else {
              all_wf.push_back(wv);
            }
            ++dx;
          }
          all_spans.push_back(AllSpan{static_cast<int16_t>(dy), static_cast<int16_t>(dx_begin),
                                      static_cast<int16_t>(dx - 1), 0});
        }
      }
      grp.span_cnt[g] = static_cast<int>(all_spans.size()) - grp.span_off[g];
      grp.inv_w_sum[g] = (fp16_ && sum_q > 0.0) ? static_cast<float>(1.0 / sum_q) : 1.0f;
    }
    if (grp.count > 0) src_groups_.push_back(grp);
  }

  const size_t span_bytes = all_spans.size() * sizeof(AllSpan);
  const size_t w_bytes = fp16_ ? (all_wh.size() * sizeof(__half)) : (all_wf.size() * sizeof(float));
  require_device_memory(2 * state_bytes() + u_bytes + span_bytes + w_bytes, "gpu_all(spatial)");

  CUDA_CHECK(cudaMalloc(&d_cur_, state_bytes()));
  CUDA_CHECK(cudaMalloc(&d_next_, state_bytes()));
  CUDA_CHECK(cudaMalloc(&d_U_, u_bytes));
  CUDA_CHECK(cudaMalloc(&d_spans_, span_bytes));
  CUDA_CHECK(cudaMemcpy(d_spans_, all_spans.data(), span_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMalloc(&d_w_packed_, w_bytes));
  const void* w_src = fp16_ ? static_cast<const void*>(all_wh.data())
                            : static_cast<const void*>(all_wf.data());
  CUDA_CHECK(cudaMemcpy(d_w_packed_, w_src, w_bytes, cudaMemcpyHostToDevice));

  weights_in_const_ = (w_bytes <= static_cast<size_t>(kMaxConstBytes));
  if (weights_in_const_) {
    CUDA_CHECK(cudaMemcpyToSymbol(c_weights_raw, w_src, w_bytes));
  }
}

void GpuAll::set_state(const HostState& s) {
  if (s.nx != nx_ || s.ny != ny_) throw std::runtime_error("gpu_all: set_state size mismatch");
  void* dst_host = pinned_ ? h_stage_ : h_pageable_.data();
  {
    ScopedWallAccum t(times_.other_ms);
    const size_t n = cells();
    if (fp16_) {
      auto* out = static_cast<__half*>(dst_host);
      for (int c = 0; c < kNumChannels; ++c) {
        __half* plane = out + c * n;
        for (size_t i = 0; i < n; ++i) {
          plane[i] = __float2half(s.data[i * kNumChannels + c] * state_scale_);
        }
      }
    } else {
      auto* out = static_cast<float*>(dst_host);
      for (int c = 0; c < kNumChannels; ++c) {
        float* plane = out + c * n;
        for (size_t i = 0; i < n; ++i) plane[i] = s.data[i * kNumChannels + c];
      }
    }
  }
  LENIA_NVTX("upload_resident");
  t_h2d_->start();
  CUDA_CHECK(cudaMemcpy(d_cur_, dst_host, state_bytes(), cudaMemcpyHostToDevice));
  t_h2d_->stop();
  times_.h2d_ms += t_h2d_->elapsed_ms();
}

void GpuAll::get_state(HostState& s) {
  if (s.nx != nx_ || s.ny != ny_) s.resize(nx_, ny_);
  void* dst_host = pinned_ ? h_stage_ : h_pageable_.data();
  LENIA_NVTX("download_resident");
  t_d2h_->start();
  CUDA_CHECK(cudaMemcpy(dst_host, d_cur_, state_bytes(), cudaMemcpyDeviceToHost));
  t_d2h_->stop();
  times_.d2h_ms += t_d2h_->elapsed_ms();
  {
    ScopedWallAccum t(times_.other_ms);
    const size_t n = cells();
    if (fp16_) {
      const auto* in = static_cast<const __half*>(dst_host);
      for (int c = 0; c < kNumChannels; ++c) {
        const __half* plane = in + c * n;
        for (size_t i = 0; i < n; ++i) {
          s.data[i * kNumChannels + c] = __half2float(plane[i]) * inv_state_scale_;
        }
      }
    } else {
      const auto* in = static_cast<const float*>(dst_host);
      for (int c = 0; c < kNumChannels; ++c) {
        const float* plane = in + c * n;
        for (size_t i = 0; i < n; ++i) s.data[i * kNumChannels + c] = plane[i];
      }
    }
  }
}

void GpuAll::conv_fft() {
  AllSrcTable st{};
  for (int k = 0; k < nk_; ++k) st.src[k] = src_[k];
  const int tpb = static_cast<int>(block_.x * block_.y);
  const int mul_blocks = static_cast<int>((nh_ + tpb - 1) / tpb);

  if (fp16_) {
    ALL_CUFFT_CHECK(cufftXtExec(plan_fwd_, d_cur_, d_S_, CUFFT_FORWARD));
    for (int k0 = 0; k0 < nk_; k0 += inv_batch_) {
      const int nb = std::min(inv_batch_, nk_ - k0);
      if (real_spectra_) {
        all_spectral_mul<__half2, __half><<<mul_blocks, tpb>>>(
            static_cast<const __half2*>(d_S_), static_cast<const __half*>(d_K_), st, k0, nb, nh_,
            static_cast<__half2*>(d_P_));
      } else {
        all_spectral_mul<__half2, __half2><<<mul_blocks, tpb>>>(
            static_cast<const __half2*>(d_S_), static_cast<const __half2*>(d_K_), st, k0, nb, nh_,
            static_cast<__half2*>(d_P_));
      }
      CUDA_CHECK_LAST();
      cufftHandle plan = (nb == inv_batch_) ? plan_inv_ : plan_inv_rem_;
      ALL_CUFFT_CHECK(cufftXtExec(plan, d_P_, static_cast<__half*>(d_U_) + static_cast<size_t>(k0) * cells(),
                                  CUFFT_INVERSE));
    }
  } else {
    ALL_CUFFT_CHECK(cufftExecR2C(plan_fwd_, static_cast<cufftReal*>(d_cur_),
                                 static_cast<cufftComplex*>(d_S_)));
    for (int k0 = 0; k0 < nk_; k0 += inv_batch_) {
      const int nb = std::min(inv_batch_, nk_ - k0);
      if (real_spectra_) {
        all_spectral_mul<float2, float><<<mul_blocks, tpb>>>(
            static_cast<const float2*>(d_S_), static_cast<const float*>(d_K_), st, k0, nb, nh_,
            static_cast<float2*>(d_P_));
      } else {
        all_spectral_mul<float2, float2><<<mul_blocks, tpb>>>(
            static_cast<const float2*>(d_S_), static_cast<const float2*>(d_K_), st, k0, nb, nh_,
            static_cast<float2*>(d_P_));
      }
      CUDA_CHECK_LAST();
      cufftHandle plan = (nb == inv_batch_) ? plan_inv_ : plan_inv_rem_;
      ALL_CUFFT_CHECK(cufftExecC2R(plan, static_cast<cufftComplex*>(d_P_),
                                   static_cast<cufftReal*>(d_U_) + static_cast<size_t>(k0) * cells()));
    }
  }
}

void GpuAll::conv_spatial() {
  constexpr int RX = 4;
  constexpr int RY = 2;
  const int out_w = static_cast<int>(block_.x) * RX;
  const int out_h = static_cast<int>(block_.y) * RY;
  const dim3 grid((nx_ + out_w - 1) / out_w, (ny_ + out_h - 1) / out_h, 1);

  for (const SrcGroup& g : src_groups_) {
    SpatialGroupDesc desc{};
    desc.count = g.count;
    desc.max_rb = g.max_rb;
    for (int i = 0; i < g.count; ++i) {
      desc.k_idx[i] = g.k_idx[i];
      desc.rb[i] = g.rb[i];
      desc.span_off[i] = g.span_off[i];
      desc.span_cnt[i] = g.span_cnt[i];
      desc.w_off[i] = g.w_off[i];
      desc.inv_w_sum[i] = g.inv_w_sum[i];
    }
    const int tile_w = out_w + 2 * g.max_rb;
    const int tile_h = out_h + 2 * g.max_rb;
    // Pad SMEM row pitch away from multiples of 32 banks to reduce bank conflicts.
    int smem_pitch = align_up(tile_w, 4);
    if ((smem_pitch & 31) == 0) smem_pitch += 4;
    const size_t smem_bytes = static_cast<size_t>(tile_h) * smem_pitch * elem_bytes();

    if (fp16_) {
      const auto* plane = static_cast<const __half*>(d_cur_) + static_cast<size_t>(g.src) * cells();
      if (weights_in_const_) {
        all_conv_spatial_fp16<true><<<grid, block_, smem_bytes>>>(
            plane, nx_, ny_, desc, static_cast<const AllSpan*>(d_spans_),
            static_cast<const __half*>(d_w_packed_), smem_pitch, static_cast<float*>(d_U_));
      } else {
        all_conv_spatial_fp16<false><<<grid, block_, smem_bytes>>>(
            plane, nx_, ny_, desc, static_cast<const AllSpan*>(d_spans_),
            static_cast<const __half*>(d_w_packed_), smem_pitch, static_cast<float*>(d_U_));
      }
    } else {
      const auto* plane = static_cast<const float*>(d_cur_) + static_cast<size_t>(g.src) * cells();
      if (weights_in_const_) {
        all_conv_spatial_fp32<true><<<grid, block_, smem_bytes>>>(
            plane, nx_, ny_, desc, static_cast<const AllSpan*>(d_spans_),
            static_cast<const float*>(d_w_packed_), smem_pitch, static_cast<float*>(d_U_));
      } else {
        all_conv_spatial_fp32<false><<<grid, block_, smem_bytes>>>(
            plane, nx_, ny_, desc, static_cast<const AllSpan*>(d_spans_),
            static_cast<const float*>(d_w_packed_), smem_pitch, static_cast<float*>(d_U_));
      }
    }
    CUDA_CHECK_LAST();
  }
}

void GpuAll::growth_update_stage() {
  const int tpb = static_cast<int>(block_.x * block_.y);
  if (fp16_) {
    const size_t pairs = cells() / 2;
    const int blocks = static_cast<int>((pairs + tpb - 1) / tpb);
    if (conv_ == ConvEngine::Fft) {
      all_growth_planar_fp16<true><<<blocks, tpb>>>(
          static_cast<const __half2*>(d_cur_), d_U_, couplings_, pairs, inv_state_scale_,
          state_scale_, u_scale_, static_cast<__half2*>(d_next_));
    } else {
      all_growth_planar_fp16<false><<<blocks, tpb>>>(
          static_cast<const __half2*>(d_cur_), d_U_, couplings_, pairs, inv_state_scale_,
          state_scale_, u_scale_, static_cast<__half2*>(d_next_));
    }
  } else {
    const int blocks = static_cast<int>((cells() + tpb - 1) / tpb);
    all_growth_planar_fp32<<<blocks, tpb>>>(static_cast<const float*>(d_cur_),
                                            static_cast<const float*>(d_U_), couplings_, cells(),
                                            static_cast<float*>(d_next_));
  }
  CUDA_CHECK_LAST();
}

void GpuAll::step(int n) {
  if (n <= 0) return;
  ensure_step_events(n);

  // Zero per-step host-device syncs: queue all n steps asynchronously on the GPU.
  for (int s = 0; s < n; ++s) {
    LENIA_NVTX("gpu_all_step");
    CUDA_CHECK(cudaEventRecord(step_events_[3 * s + 0]));
    {
      LENIA_NVTX("conv");
      if (conv_ == ConvEngine::Fft) {
        conv_fft();
      } else {
        conv_spatial();
      }
    }
    CUDA_CHECK(cudaEventRecord(step_events_[3 * s + 1]));
    {
      LENIA_NVTX("growth");
      growth_update_stage();
    }
    CUDA_CHECK(cudaEventRecord(step_events_[3 * s + 2]));
    std::swap(d_cur_, d_next_);
  }

  CUDA_CHECK(cudaDeviceSynchronize());
  for (int s = 0; s < n; ++s) {
    float c_ms = 0.0f, g_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&c_ms, step_events_[3 * s + 0], step_events_[3 * s + 1]));
    CUDA_CHECK(cudaEventElapsedTime(&g_ms, step_events_[3 * s + 1], step_events_[3 * s + 2]));
    times_.conv_ms += static_cast<double>(c_ms);
    times_.growth_ms += static_cast<double>(g_ms);
  }
}

}  // namespace lenia
