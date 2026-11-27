#include "impls/gpu_precision/gpu_precision.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
#include <cuda_fp4.h>
#define LENIA_HAS_FP4 1
#else
#define LENIA_HAS_FP4 0
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "core/lenia_math.h"
#include "core/preset.h"
#include "util/cuda_check.h"
#include "util/nvtx.h"
#include "util/timer.h"

namespace lenia {

namespace {

// Combine high half of `a` with low half of `b`: (a.y, b.x) in one PRMT instruction.
__device__ __forceinline__ __half2 join_hi_lo(__half2 a, __half2 b) {
  unsigned int ua = *reinterpret_cast<const unsigned int*>(&a);
  unsigned int ub = *reinterpret_cast<const unsigned int*>(&b);
  unsigned int r = __byte_perm(ua, ub, 0x5432);
  return *reinterpret_cast<const __half2*>(&r);
}

// ---- Precision pair traits ----------------------------------------------------------------

template <typename PairT>
struct PairTraits;

template <>
struct PairTraits<float2> {
  __host__ __device__ static __forceinline__ float2 from_float2(float2 v) { return v; }
  __host__ __device__ static __forceinline__ float2 to_float2(float2 v) { return v; }
};

template <>
struct PairTraits<__half2> {
  __host__ __device__ static __forceinline__ __half2 from_float2(float2 v) { return __float22half2_rn(v); }
  __host__ __device__ static __forceinline__ float2 to_float2(__half2 v) { return __half22float2(v); }
  __device__ static __forceinline__ __half2 to_half2(__half2 v) { return v; }
};

template <>
struct PairTraits<__nv_fp8x2_e4m3> {
  __host__ __device__ static __forceinline__ __nv_fp8x2_e4m3 from_float2(float2 v) {
    return __nv_fp8x2_e4m3(v);
  }
  __host__ __device__ static __forceinline__ float2 to_float2(__nv_fp8x2_e4m3 v) {
    return static_cast<float2>(v);
  }
  __device__ static __forceinline__ __half2 to_half2(__nv_fp8x2_e4m3 v) {
    return static_cast<__half2>(v);
  }
};

template <>
struct PairTraits<__nv_fp8x2_e5m2> {
  __host__ __device__ static __forceinline__ __nv_fp8x2_e5m2 from_float2(float2 v) {
    return __nv_fp8x2_e5m2(v);
  }
  __host__ __device__ static __forceinline__ float2 to_float2(__nv_fp8x2_e5m2 v) {
    return static_cast<float2>(v);
  }
  __device__ static __forceinline__ __half2 to_half2(__nv_fp8x2_e5m2 v) {
    return static_cast<__half2>(v);
  }
};

#if LENIA_HAS_FP4
template <>
struct PairTraits<__nv_fp4x2_e2m1> {
  __host__ __device__ static __forceinline__ __nv_fp4x2_e2m1 from_float2(float2 v) {
    return __nv_fp4x2_e2m1(v);
  }
  __host__ __device__ static __forceinline__ float2 to_float2(__nv_fp4x2_e2m1 v) {
    return static_cast<float2>(v);
  }
  __device__ static __forceinline__ __half2 to_half2(__nv_fp4x2_e2m1 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (__CUDA_ARCH_HAS_FEATURE__(SM100_ALL) || __CUDA_ARCH_HAS_FEATURE__(SM101_ALL) || \
     __CUDA_ARCH_HAS_FEATURE__(SM120_ALL))
    return static_cast<__half2>(v);
#else
    // Single-PRMT register-only E2M1x2 -> FP16x2 decode when compiled without sm_120a.
    // Byte 0..7 of (0x3E3C3800, 0x46444240) are the FP16 high bytes for {0, 0.5, 1, 1.5, 2, 3, 4, 6},
    // and byte 0 is 0x00 (the FP16 low byte for all E2M1 values).
    const unsigned int r = static_cast<unsigned int>(v.__x);
    const unsigned int sel = ((r & 0x07U) << 4) | ((r & 0x70U) << 8);
    const unsigned int mag = __byte_perm(0x3E3C3800U, 0x46444240U, sel);
    const unsigned int bits = mag | ((r & 0x08U) << 12) | ((r & 0x80U) << 24);
    return *reinterpret_cast<const __half2*>(&bits);
#endif
  }
};
#endif

// ---- FP32 2-cells-per-thread sliding-window pair convolution ------------------------------

__global__ void conv_pair_fp32(const float2* __restrict__ state_plane, const float2* __restrict__ w_pairs,
                               int rb, int nx2, int ny, float2* __restrict__ U_plane) {
  const int tx = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (tx >= nx2 || y >= ny) return;

  const int row_pairs = rb + 1;
  float u0 = 0.0f, u1 = 0.0f;

  if ((rb & 1) == 0) {
    const int p0 = wrap_once(tx - (rb >> 1), nx2);
    for (int dy = -rb; dy <= rb; ++dy) {
      const int yy = wrap_once(y + dy, ny);
      const float2* row = state_plane + static_cast<size_t>(yy) * nx2;
      const float2* wp = w_pairs + (dy + rb) * row_pairs;
      int p = p0;
      float2 cur = row[p];
      for (int i = 0; i < rb; ++i) {
        p = (p + 1 == nx2) ? 0 : p + 1;
        const float2 nxt = row[p];
        const float2 w = wp[i];
        u0 = fmaf(w.x, cur.x, u0);
        u1 = fmaf(w.x, cur.y, u1);
        u0 = fmaf(w.y, cur.y, u0);
        u1 = fmaf(w.y, nxt.x, u1);
        cur = nxt;
      }
      const float2 wlast = wp[rb];
      u0 = fmaf(wlast.x, cur.x, u0);
      u1 = fmaf(wlast.x, cur.y, u1);
    }
  } else {
    const int p0 = wrap_once(tx - ((rb + 1) >> 1), nx2);
    for (int dy = -rb; dy <= rb; ++dy) {
      const int yy = wrap_once(y + dy, ny);
      const float2* row = state_plane + static_cast<size_t>(yy) * nx2;
      const float2* wp = w_pairs + (dy + rb) * row_pairs;
      int p = p0;
      float2 cur = row[p];
      p = (p + 1 == nx2) ? 0 : p + 1;
      float2 nxt = row[p];
      const float2 w0 = wp[0];
      u0 = fmaf(w0.y, cur.y, u0);
      u1 = fmaf(w0.y, nxt.x, u1);
      cur = nxt;
      for (int i = 1; i <= rb; ++i) {
        p = (p + 1 == nx2) ? 0 : p + 1;
        nxt = row[p];
        const float2 w = wp[i];
        u0 = fmaf(w.x, cur.x, u0);
        u1 = fmaf(w.x, cur.y, u1);
        u0 = fmaf(w.y, cur.y, u0);
        u1 = fmaf(w.y, nxt.x, u1);
        cur = nxt;
      }
    }
  }
  U_plane[static_cast<size_t>(y) * nx2 + tx] = make_float2(u0, u1);
}

// ---- Reduced-precision (FP16 / FP8 / FP4) sliding-window pair convolution -----------------
// AccumFp32 == false: native __hfma2 (2x FP16 FMA throughput per instruction).
// AccumFp32 == true : converts half2 to float2 per tap and accumulates in FP32.
template <bool AccumFp32>
__device__ __forceinline__ void mac_pair_lowp(__half2 w, __half2 cur, __half2 nxt,
                                              __half2& acc_h2, float& u0, float& u1) {
  if constexpr (AccumFp32) {
    float2 wf = __half22float2(w);
    float2 cf = __half22float2(cur);
    float2 nf = __half22float2(nxt);
    u0 = fmaf(wf.x, cf.x, u0);
    u1 = fmaf(wf.x, cf.y, u1);
    u0 = fmaf(wf.y, cf.y, u0);
    u1 = fmaf(wf.y, nf.x, u1);
  } else {
    const __half2 mid = join_hi_lo(cur, nxt);
    acc_h2 = __hfma2(__low2half2(w), cur, acc_h2);
    acc_h2 = __hfma2(__high2half2(w), mid, acc_h2);
  }
}

template <typename PairT, bool AccumFp32>
__global__ void conv_pair_lowp(const PairT* __restrict__ state_plane, const PairT* __restrict__ w_pairs,
                               int rb, int nx2, int ny, float inv_scale, float2* __restrict__ U_plane) {
  const int tx = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (tx >= nx2 || y >= ny) return;

  const int row_pairs = rb + 1;
  float u0 = 0.0f, u1 = 0.0f;

  if ((rb & 1) == 0) {
    const int p0 = wrap_once(tx - (rb >> 1), nx2);
    for (int dy = -rb; dy <= rb; ++dy) {
      const int yy = wrap_once(y + dy, ny);
      const PairT* row = state_plane + static_cast<size_t>(yy) * nx2;
      const PairT* wp = w_pairs + (dy + rb) * row_pairs;
      int p = p0;
      __half2 row_h2 = __float2half2_rn(0.0f);
      __half2 cur = PairTraits<PairT>::to_half2(row[p]);
      for (int i = 0; i < rb; ++i) {
        p = (p + 1 == nx2) ? 0 : p + 1;
        const __half2 nxt = PairTraits<PairT>::to_half2(row[p]);
        const __half2 w = PairTraits<PairT>::to_half2(wp[i]);
        mac_pair_lowp<AccumFp32>(w, cur, nxt, row_h2, u0, u1);
        cur = nxt;
      }
      const __half2 wlast = PairTraits<PairT>::to_half2(wp[rb]);
      if constexpr (AccumFp32) {
        float2 wf = __half22float2(wlast);
        float2 cf = __half22float2(cur);
        u0 = fmaf(wf.x, cf.x, u0);
        u1 = fmaf(wf.x, cf.y, u1);
      } else {
        row_h2 = __hfma2(__low2half2(wlast), cur, row_h2);
        float2 rf = __half22float2(row_h2);
        u0 += rf.x;
        u1 += rf.y;
      }
    }
  } else {
    const int p0 = wrap_once(tx - ((rb + 1) >> 1), nx2);
    for (int dy = -rb; dy <= rb; ++dy) {
      const int yy = wrap_once(y + dy, ny);
      const PairT* row = state_plane + static_cast<size_t>(yy) * nx2;
      const PairT* wp = w_pairs + (dy + rb) * row_pairs;
      int p = p0;
      __half2 row_h2 = __float2half2_rn(0.0f);
      __half2 cur = PairTraits<PairT>::to_half2(row[p]);
      p = (p + 1 == nx2) ? 0 : p + 1;
      __half2 nxt = PairTraits<PairT>::to_half2(row[p]);
      const __half2 w0 = PairTraits<PairT>::to_half2(wp[0]);
      if constexpr (AccumFp32) {
        float2 wf = __half22float2(w0);
        float2 cf = __half22float2(cur);
        float2 nf = __half22float2(nxt);
        u0 = fmaf(wf.y, cf.y, u0);
        u1 = fmaf(wf.y, nf.x, u1);
      } else {
        row_h2 = __hfma2(__high2half2(w0), join_hi_lo(cur, nxt), row_h2);
      }
      cur = nxt;
      for (int i = 1; i <= rb; ++i) {
        p = (p + 1 == nx2) ? 0 : p + 1;
        nxt = PairTraits<PairT>::to_half2(row[p]);
        const __half2 w = PairTraits<PairT>::to_half2(wp[i]);
        mac_pair_lowp<AccumFp32>(w, cur, nxt, row_h2, u0, u1);
        cur = nxt;
      }
      if constexpr (!AccumFp32) {
        float2 rf = __half22float2(row_h2);
        u0 += rf.x;
        u1 += rf.y;
      }
    }
  }

  float2 out_f = make_float2(u0 * inv_scale, u1 * inv_scale);
  U_plane[static_cast<size_t>(y) * nx2 + tx] = out_f;
}

// ---- Growth + state update (2 cells per thread, SoA packed pairs) -------------------------

template <typename StatePairT, typename UPairT>
__global__ void growth_update_pair(const StatePairT* __restrict__ state, const UPairT* __restrict__ U,
                                   CouplingTable cp, int nx2, int ny, float inv_scale_a, float scale_a,
                                   StatePairT* __restrict__ next) {
  const int tx = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (tx >= nx2 || y >= ny) return;

  const size_t plane_pairs = static_cast<size_t>(nx2) * ny;
  const size_t idx = static_cast<size_t>(y) * nx2 + tx;

  float acc0[kNumChannels] = {0.0f, 0.0f, 0.0f};
  float acc1[kNumChannels] = {0.0f, 0.0f, 0.0f};
  for (int k = 0; k < cp.n; ++k) {
    const float2 u = PairTraits<UPairT>::to_float2(U[k * plane_pairs + idx]);
    const int d = cp.dst[k];
    acc0[d] += cp.coef[k] * growth_quad4(u.x, cp.m[k], cp.s[k]);
    acc1[d] += cp.coef[k] * growth_quad4(u.y, cp.m[k], cp.s[k]);
  }
  for (int c = 0; c < kNumChannels; ++c) {
    const float2 a_q = PairTraits<StatePairT>::to_float2(state[c * plane_pairs + idx]);
    const float a0 = a_q.x * inv_scale_a;
    const float a1 = a_q.y * inv_scale_a;
    const float n0 = clip01(cp.h_sum[c] > 0.0f ? a0 + acc0[c] / cp.h_sum[c] : a0);
    const float n1 = clip01(cp.h_sum[c] > 0.0f ? a1 + acc1[c] / cp.h_sum[c] : a1);
    next[c * plane_pairs + idx] =
        PairTraits<StatePairT>::from_float2(make_float2(n0 * scale_a, n1 * scale_a));
  }
}

// ---- Host packing helpers -----------------------------------------------------------------

template <typename PairT>
void pack_weights_host(const BakedModel& baked, float scale_a, float max_w_repr, float max_accum,
                       bool accum_fp32, std::vector<uint8_t>& out_bytes,
                       std::vector<size_t>& out_offsets, std::vector<float>& out_inv_scale) {
  const size_t nk = baked.kernels.size();
  out_offsets.assign(nk, 0);
  out_inv_scale.assign(nk, 1.0f);
  std::vector<PairT> all_pairs;

  for (size_t k = 0; k < nk; ++k) {
    const BakedKernel& bk = baked.kernels[k];
    const int rb = bk.rb;
    const int side = bk.side;

    float w_max = 0.0f;
    for (float v : bk.wf) w_max = std::max(w_max, std::fabs(v));

    float scale_w = 1.0f;
    if (w_max > 0.0f && max_w_repr > 0.0f) {
      scale_w = max_w_repr / w_max;
      if (!accum_fp32 && max_accum > 0.0f) {
        scale_w = std::min(scale_w, max_accum / scale_a);
      }
    }

    out_offsets[k] = all_pairs.size();
    double sum_q = 0.0;

    for (int dy = -rb; dy <= rb; ++dy) {
      const int row_base = (dy + rb) * side;
      if ((rb & 1) == 0) {
        for (int j = 0; j < 2 * rb; j += 2) {
          const float2 f2 = make_float2(bk.wf[row_base + j] * scale_w,
                                        bk.wf[row_base + j + 1] * scale_w);
          const PairT pq = PairTraits<PairT>::from_float2(f2);
          const float2 dq = PairTraits<PairT>::to_float2(pq);
          sum_q += static_cast<double>(dq.x) + static_cast<double>(dq.y);
          all_pairs.push_back(pq);
        }
        const float2 f2 = make_float2(bk.wf[row_base + 2 * rb] * scale_w, 0.0f);
        const PairT pq = PairTraits<PairT>::from_float2(f2);
        const float2 dq = PairTraits<PairT>::to_float2(pq);
        sum_q += static_cast<double>(dq.x);
        all_pairs.push_back(pq);
      } else {
        {
          const float2 f2 = make_float2(0.0f, bk.wf[row_base] * scale_w);
          const PairT pq = PairTraits<PairT>::from_float2(f2);
          const float2 dq = PairTraits<PairT>::to_float2(pq);
          sum_q += static_cast<double>(dq.y);
          all_pairs.push_back(pq);
        }
        for (int j = 1; j < side; j += 2) {
          const float2 f2 = make_float2(bk.wf[row_base + j] * scale_w,
                                        bk.wf[row_base + j + 1] * scale_w);
          const PairT pq = PairTraits<PairT>::from_float2(f2);
          const float2 dq = PairTraits<PairT>::to_float2(pq);
          sum_q += static_cast<double>(dq.x) + static_cast<double>(dq.y);
          all_pairs.push_back(pq);
        }
      }
    }

    if (max_w_repr > 0.0f && sum_q > 0.0) {
      out_inv_scale[k] = static_cast<float>(1.0 / (sum_q * static_cast<double>(scale_a)));
    } else {
      out_inv_scale[k] = 1.0f;
    }
  }

  out_bytes.resize(all_pairs.size() * sizeof(PairT));
  if (!out_bytes.empty()) std::memcpy(out_bytes.data(), all_pairs.data(), out_bytes.size());
}

template <typename PairT>
void host_aos_to_soa_pair(const HostState& s, int nx, int ny, int nx2, float scale_a,
                          std::vector<uint8_t>& out_bytes) {
  auto* dst = reinterpret_cast<PairT*>(out_bytes.data());
  const size_t plane_pairs = static_cast<size_t>(nx2) * ny;
  for (int c = 0; c < kNumChannels; ++c) {
    PairT* plane = dst + c * plane_pairs;
    for (int y = 0; y < ny; ++y) {
      const float* src_row = s.data.data() + static_cast<size_t>(y) * nx * kNumChannels + c;
      PairT* dst_row = plane + static_cast<size_t>(y) * nx2;
      for (int tx = 0; tx < nx2; ++tx) {
        const float v0 = src_row[static_cast<size_t>(2 * tx) * kNumChannels] * scale_a;
        const float v1 = src_row[static_cast<size_t>(2 * tx + 1) * kNumChannels] * scale_a;
        dst_row[tx] = PairTraits<PairT>::from_float2(make_float2(v0, v1));
      }
    }
  }
}

template <typename PairT>
void host_soa_pair_to_aos(const std::vector<uint8_t>& in_bytes, int nx, int ny, int nx2,
                          float inv_scale_a, HostState& s) {
  const auto* src = reinterpret_cast<const PairT*>(in_bytes.data());
  const size_t plane_pairs = static_cast<size_t>(nx2) * ny;
  for (int c = 0; c < kNumChannels; ++c) {
    const PairT* plane = src + c * plane_pairs;
    for (int y = 0; y < ny; ++y) {
      const PairT* src_row = plane + static_cast<size_t>(y) * nx2;
      float* dst_row = s.data.data() + static_cast<size_t>(y) * nx * kNumChannels + c;
      for (int tx = 0; tx < nx2; ++tx) {
        const float2 v = PairTraits<PairT>::to_float2(src_row[tx]);
        dst_row[static_cast<size_t>(2 * tx) * kNumChannels] = v.x * inv_scale_a;
        dst_row[static_cast<size_t>(2 * tx + 1) * kNumChannels] = v.y * inv_scale_a;
      }
    }
  }
}

}  // namespace

// ---- GpuPrecision methods -----------------------------------------------------------------

GpuPrecision::GpuPrecision(Precision base_precision)
    : base_prec_(base_precision), prec_(base_precision) {}

GpuPrecision::~GpuPrecision() { release(); }

void GpuPrecision::release() {
  cudaFree(d_cur_);
  cudaFree(d_next_);
  cudaFree(d_U_);
  cudaFree(d_weights_);
  d_cur_ = d_next_ = d_U_ = d_weights_ = nullptr;
  t_h2d_.reset();
  t_conv_.reset();
  t_growth_.reset();
  t_d2h_.reset();
}

size_t GpuPrecision::pair_bytes() const {
  switch (prec_) {
    case Precision::FP32: return sizeof(float2);
    case Precision::FP16: return sizeof(__half2);
    case Precision::FP8_E4M3: return sizeof(__nv_fp8x2_e4m3);
    case Precision::FP8_E5M2: return sizeof(__nv_fp8x2_e5m2);
    case Precision::FP4_E2M1: return 1;  // 2 FP4 values packed per byte
    default: return sizeof(float2);
  }
}

size_t GpuPrecision::u_pair_bytes() const {
  return sizeof(float2);
}

std::string GpuPrecision::knob_string() const {
  std::string s = "block=" + std::to_string(block_.x) + "x" + std::to_string(block_.y);
  if (base_prec_ != Precision::FP32) {
    s += ";accum=" + std::string(accum_fp32_ ? "fp32" : "fp16");
  }
  if (base_prec_ == Precision::FP8_E4M3 || base_prec_ == Precision::FP8_E5M2) {
    s += ";format=" + std::string(prec_ == Precision::FP8_E5M2 ? "e5m2" : "e4m3");
  }
  return s;
}

void GpuPrecision::init(const LeniaModel& model, int nx, int ny, const Knobs& knobs) {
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

  prec_ = base_prec_;
  if (base_prec_ == Precision::FP8_E4M3 || base_prec_ == Precision::FP8_E5M2) {
    const std::string fmt = knobs.get_str("format", "e4m3");
    if (fmt == "e4m3") {
      prec_ = Precision::FP8_E4M3;
    } else if (fmt == "e5m2") {
      prec_ = Precision::FP8_E5M2;
    } else {
      throw std::runtime_error("gpu_fp8: unknown format '" + fmt + "' (expected e4m3|e5m2)");
    }
  }

  if (!device_supports(prec_, cc)) {
    throw UnsupportedConfig(std::string(precision_name(prec_)) + " requires newer GPU/toolkit (device sm_" +
                            std::to_string(cc) + ")");
  }

  if ((nx & 1) != 0) {
    throw UnsupportedConfig("gpu_precision requires even grid width nx");
  }

  validate_model_for_grid(model, nx, ny);
  nx_ = nx;
  ny_ = ny;
  nx2_ = nx / 2;
  baked_ = bake_kernels(model);
  if (baked_.kernels.size() > static_cast<size_t>(kMaxKernels)) {
    throw std::runtime_error("gpu_precision: more than kMaxKernels kernels");
  }

  block_ = parse_block(knobs.get_str("block", "16x16"));
  grid_ = dim3((nx2_ + block_.x - 1) / block_.x, (ny_ + block_.y - 1) / block_.y, 1);

  if (base_prec_ == Precision::FP32) {
    accum_fp32_ = true;
  } else {
    const std::string acc = knobs.get_str("accum", "fp16");
    if (acc == "fp16") {
      accum_fp32_ = false;
    } else if (acc == "fp32") {
      accum_fp32_ = true;
    } else {
      throw std::runtime_error("gpu_precision: unknown accum '" + acc + "' (expected fp16|fp32)");
    }
  }

  couplings_ = CouplingTable{};
  couplings_.n = static_cast<int>(baked_.kernels.size());
  for (int k = 0; k < couplings_.n; ++k) {
    const BakedKernel& bk = baked_.kernels[k];
    couplings_.dst[k] = bk.dst;
    couplings_.m[k] = static_cast<float>(bk.m);
    couplings_.s[k] = static_cast<float>(bk.s);
    couplings_.coef[k] = static_cast<float>(baked_.dt * bk.h);
  }
  for (int c = 0; c < kNumChannels; ++c) couplings_.h_sum[c] = static_cast<float>(baked_.h_sum[c]);

  // Pack & scale weights on host according to target precision.
  std::vector<uint8_t> h_weights;
  switch (prec_) {
    case Precision::FP32:
      scale_a_ = 1.0f;
      pack_weights_host<float2>(baked_, scale_a_, 0.0f, 0.0f, true, h_weights, w_pair_offsets_,
                                inv_scale_u_);
      break;
    case Precision::FP16:
      scale_a_ = 1.0f;
      pack_weights_host<__half2>(baked_, scale_a_, 256.0f, 16384.0f, accum_fp32_, h_weights,
                                 w_pair_offsets_, inv_scale_u_);
      break;
    case Precision::FP8_E4M3:
      scale_a_ = 16.0f;
      pack_weights_host<__nv_fp8x2_e4m3>(baked_, scale_a_, 448.0f, 16384.0f, accum_fp32_, h_weights,
                                         w_pair_offsets_, inv_scale_u_);
      break;
    case Precision::FP8_E5M2:
      scale_a_ = 16.0f;
      pack_weights_host<__nv_fp8x2_e5m2>(baked_, scale_a_, 448.0f, 16384.0f, accum_fp32_, h_weights,
                                         w_pair_offsets_, inv_scale_u_);
      break;
    case Precision::FP4_E2M1:
#if LENIA_HAS_FP4
      scale_a_ = 6.0f;
      pack_weights_host<__nv_fp4x2_e2m1>(baked_, scale_a_, 6.0f, 32768.0f, accum_fp32_, h_weights,
                                         w_pair_offsets_, inv_scale_u_);
      break;
#else
      throw UnsupportedConfig("FP4 requires CUDA >= 12.8");
#endif
    default:
      throw UnsupportedConfig("unsupported precision");
  }
  inv_scale_a_ = 1.0f / scale_a_;

  const size_t total_bytes = 2 * state_bytes() + u_bytes() + h_weights.size();
  require_device_memory(total_bytes, std::string("gpu_") + precision_name(prec_));

  h_state_.assign(state_bytes(), 0);
  CUDA_CHECK(cudaMalloc(&d_cur_, state_bytes()));
  CUDA_CHECK(cudaMalloc(&d_next_, state_bytes()));
  CUDA_CHECK(cudaMalloc(&d_U_, u_bytes()));
  CUDA_CHECK(cudaMalloc(&d_weights_, h_weights.size()));
  CUDA_CHECK(cudaMemcpy(d_weights_, h_weights.data(), h_weights.size(), cudaMemcpyHostToDevice));

  t_h2d_.reset(new GpuTimer());
  t_conv_.reset(new GpuTimer());
  t_growth_.reset(new GpuTimer());
  t_d2h_.reset(new GpuTimer());
  times_ = {};
}

void GpuPrecision::set_state(const HostState& s) {
  if (s.nx != nx_ || s.ny != ny_) throw std::runtime_error("gpu_precision: set_state size mismatch");
  ScopedWallAccum t(times_.other_ms);
  switch (prec_) {
    case Precision::FP32:
      host_aos_to_soa_pair<float2>(s, nx_, ny_, nx2_, scale_a_, h_state_);
      break;
    case Precision::FP16:
      host_aos_to_soa_pair<__half2>(s, nx_, ny_, nx2_, scale_a_, h_state_);
      break;
    case Precision::FP8_E4M3:
      host_aos_to_soa_pair<__nv_fp8x2_e4m3>(s, nx_, ny_, nx2_, scale_a_, h_state_);
      break;
    case Precision::FP8_E5M2:
      host_aos_to_soa_pair<__nv_fp8x2_e5m2>(s, nx_, ny_, nx2_, scale_a_, h_state_);
      break;
    case Precision::FP4_E2M1:
#if LENIA_HAS_FP4
      host_aos_to_soa_pair<__nv_fp4x2_e2m1>(s, nx_, ny_, nx2_, scale_a_, h_state_);
#endif
      break;
    default: break;
  }
}

void GpuPrecision::get_state(HostState& s) {
  ScopedWallAccum t(times_.other_ms);
  if (s.nx != nx_ || s.ny != ny_) s.resize(nx_, ny_);
  switch (prec_) {
    case Precision::FP32:
      host_soa_pair_to_aos<float2>(h_state_, nx_, ny_, nx2_, inv_scale_a_, s);
      break;
    case Precision::FP16:
      host_soa_pair_to_aos<__half2>(h_state_, nx_, ny_, nx2_, inv_scale_a_, s);
      break;
    case Precision::FP8_E4M3:
      host_soa_pair_to_aos<__nv_fp8x2_e4m3>(h_state_, nx_, ny_, nx2_, inv_scale_a_, s);
      break;
    case Precision::FP8_E5M2:
      host_soa_pair_to_aos<__nv_fp8x2_e5m2>(h_state_, nx_, ny_, nx2_, inv_scale_a_, s);
      break;
    case Precision::FP4_E2M1:
#if LENIA_HAS_FP4
      host_soa_pair_to_aos<__nv_fp4x2_e2m1>(h_state_, nx_, ny_, nx2_, inv_scale_a_, s);
#endif
      break;
    default: break;
  }
}

void GpuPrecision::step(int n) {
  const size_t plane_pairs = static_cast<size_t>(nx2_) * ny_;

  for (int s = 0; s < n; ++s) {
    LENIA_NVTX("gpu_step");
    {
      LENIA_NVTX("upload");
      t_h2d_->start();
      CUDA_CHECK(cudaMemcpy(d_cur_, h_state_.data(), state_bytes(), cudaMemcpyHostToDevice));
      t_h2d_->stop();
    }
    {
      LENIA_NVTX("conv");
      t_conv_->start();
      for (size_t k = 0; k < baked_.kernels.size(); ++k) {
        const BakedKernel& bk = baked_.kernels[k];
        switch (prec_) {
          case Precision::FP32: {
            const auto* st = static_cast<const float2*>(d_cur_) + bk.src * plane_pairs;
            const auto* wp = static_cast<const float2*>(d_weights_) + w_pair_offsets_[k];
            auto* up = static_cast<float2*>(d_U_) + k * plane_pairs;
            conv_pair_fp32<<<grid_, block_>>>(st, wp, bk.rb, nx2_, ny_, up);
            break;
          }
          case Precision::FP16: {
            const auto* st = static_cast<const __half2*>(d_cur_) + bk.src * plane_pairs;
            const auto* wp = static_cast<const __half2*>(d_weights_) + w_pair_offsets_[k];
            auto* up = static_cast<float2*>(d_U_) + k * plane_pairs;
            if (accum_fp32_)
              conv_pair_lowp<__half2, true><<<grid_, block_>>>(st, wp, bk.rb, nx2_, ny_, inv_scale_u_[k], up);
            else
              conv_pair_lowp<__half2, false><<<grid_, block_>>>(st, wp, bk.rb, nx2_, ny_, inv_scale_u_[k], up);
            break;
          }
          case Precision::FP8_E4M3: {
            const auto* st = static_cast<const __nv_fp8x2_e4m3*>(d_cur_) + bk.src * plane_pairs;
            const auto* wp = static_cast<const __nv_fp8x2_e4m3*>(d_weights_) + w_pair_offsets_[k];
            auto* up = static_cast<float2*>(d_U_) + k * plane_pairs;
            if (accum_fp32_)
              conv_pair_lowp<__nv_fp8x2_e4m3, true>
                  <<<grid_, block_>>>(st, wp, bk.rb, nx2_, ny_, inv_scale_u_[k], up);
            else
              conv_pair_lowp<__nv_fp8x2_e4m3, false>
                  <<<grid_, block_>>>(st, wp, bk.rb, nx2_, ny_, inv_scale_u_[k], up);
            break;
          }
          case Precision::FP8_E5M2: {
            const auto* st = static_cast<const __nv_fp8x2_e5m2*>(d_cur_) + bk.src * plane_pairs;
            const auto* wp = static_cast<const __nv_fp8x2_e5m2*>(d_weights_) + w_pair_offsets_[k];
            auto* up = static_cast<float2*>(d_U_) + k * plane_pairs;
            if (accum_fp32_)
              conv_pair_lowp<__nv_fp8x2_e5m2, true>
                  <<<grid_, block_>>>(st, wp, bk.rb, nx2_, ny_, inv_scale_u_[k], up);
            else
              conv_pair_lowp<__nv_fp8x2_e5m2, false>
                  <<<grid_, block_>>>(st, wp, bk.rb, nx2_, ny_, inv_scale_u_[k], up);
            break;
          }
          case Precision::FP4_E2M1: {
#if LENIA_HAS_FP4
            const auto* st = static_cast<const __nv_fp4x2_e2m1*>(d_cur_) + bk.src * plane_pairs;
            const auto* wp = static_cast<const __nv_fp4x2_e2m1*>(d_weights_) + w_pair_offsets_[k];
            auto* up = static_cast<float2*>(d_U_) + k * plane_pairs;
            if (accum_fp32_)
              conv_pair_lowp<__nv_fp4x2_e2m1, true>
                  <<<grid_, block_>>>(st, wp, bk.rb, nx2_, ny_, inv_scale_u_[k], up);
            else
              conv_pair_lowp<__nv_fp4x2_e2m1, false>
                  <<<grid_, block_>>>(st, wp, bk.rb, nx2_, ny_, inv_scale_u_[k], up);
#endif
            break;
          }
          default: break;
        }
        CUDA_CHECK_LAST();
      }
      t_conv_->stop();
    }
    {
      LENIA_NVTX("growth");
      t_growth_->start();
      switch (prec_) {
        case Precision::FP32:
          growth_update_pair<float2, float2><<<grid_, block_>>>(
              static_cast<const float2*>(d_cur_), static_cast<const float2*>(d_U_), couplings_,
              nx2_, ny_, inv_scale_a_, scale_a_, static_cast<float2*>(d_next_));
          break;
        case Precision::FP16:
          growth_update_pair<__half2, float2><<<grid_, block_>>>(
              static_cast<const __half2*>(d_cur_), static_cast<const float2*>(d_U_), couplings_,
              nx2_, ny_, inv_scale_a_, scale_a_, static_cast<__half2*>(d_next_));
          break;
        case Precision::FP8_E4M3:
          growth_update_pair<__nv_fp8x2_e4m3, float2><<<grid_, block_>>>(
              static_cast<const __nv_fp8x2_e4m3*>(d_cur_), static_cast<const float2*>(d_U_),
              couplings_, nx2_, ny_, inv_scale_a_, scale_a_,
              static_cast<__nv_fp8x2_e4m3*>(d_next_));
          break;
        case Precision::FP8_E5M2:
          growth_update_pair<__nv_fp8x2_e5m2, float2><<<grid_, block_>>>(
              static_cast<const __nv_fp8x2_e5m2*>(d_cur_), static_cast<const float2*>(d_U_),
              couplings_, nx2_, ny_, inv_scale_a_, scale_a_,
              static_cast<__nv_fp8x2_e5m2*>(d_next_));
          break;
        case Precision::FP4_E2M1:
#if LENIA_HAS_FP4
          growth_update_pair<__nv_fp4x2_e2m1, float2><<<grid_, block_>>>(
              static_cast<const __nv_fp4x2_e2m1*>(d_cur_), static_cast<const float2*>(d_U_),
              couplings_, nx2_, ny_, inv_scale_a_, scale_a_,
              static_cast<__nv_fp4x2_e2m1*>(d_next_));
#endif
          break;
        default: break;
      }
      CUDA_CHECK_LAST();
      t_growth_->stop();
    }
    {
      LENIA_NVTX("download");
      t_d2h_->start();
      CUDA_CHECK(cudaMemcpy(h_state_.data(), d_next_, state_bytes(), cudaMemcpyDeviceToHost));
      t_d2h_->stop();
    }
    std::swap(d_cur_, d_next_);
    times_.h2d_ms += t_h2d_->elapsed_ms();
    times_.conv_ms += t_conv_->elapsed_ms();
    times_.growth_ms += t_growth_->elapsed_ms();
    times_.d2h_ms += t_d2h_->elapsed_ms();
  }
  CUDA_CHECK(cudaDeviceSynchronize());
}

}  // namespace lenia
