#include "impls/gpu_coalesced/gpu_coalesced.cuh"

#include <stdexcept>
#include <utility>

#include "core/lenia_math.h"
#include "core/preset.h"
#include "util/cuda_check.h"
#include "util/nvtx.h"
#include "util/timer.h"

namespace lenia {

namespace {

int align_up(int v, int a) { return ((v + a - 1) / a) * a; }

template <bool UseLdg>
__device__ __forceinline__ float load_ro(const float* __restrict__ p) {
  return UseLdg ? __ldg(p) : *p;
}

// Planar SoA convolution: adjacent threads in x read unit-stride floats (4 B stride vs 12 B AoS).
// Identical (dy, dx) summation order as cpu_ref and gpu_naive.
template <bool UseLdg>
__global__ void conv_soa(const float* __restrict__ plane, const float* __restrict__ w, int rb, int nx, int ny,
                         float* __restrict__ U) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= nx || y >= ny) return;
  const int side = 2 * rb + 1;
  float u = 0.0f;
  for (int dy = -rb; dy <= rb; ++dy) {
    const int yy = wrap_once(y + dy, ny);
    const float* __restrict__ row = plane + static_cast<size_t>(yy) * nx;
    const float* __restrict__ wrow = w + (dy + rb) * side + rb;
    for (int dx = -rb; dx <= rb; ++dx) {
      const int xx = wrap_once(x + dx, nx);
      u += load_ro<UseLdg>(&wrow[dx]) * load_ro<UseLdg>(&row[xx]);
    }
  }
  U[static_cast<size_t>(y) * nx + x] = u;
}

// Copies all 3 SoA planes into 128B-aligned rows with periodic left/right ghost halos in global memory.
__global__ void pack_halo_soa(const float* __restrict__ src, float* __restrict__ dst, int nx, int ny, int pad_l,
                              int active_w, int pitch) {
  const int x_out = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  const int c = blockIdx.z;
  if (x_out >= active_w || y >= ny) return;
  const int sx = wrap_once(x_out - pad_l, nx);
  const size_t src_off = (static_cast<size_t>(c) * ny + y) * nx + sx;
  const size_t dst_off = (static_cast<size_t>(c) * ny + y) * pitch + x_out;
  dst[dst_off] = src[src_off];
}

// Ghost-padded planar SoA convolution: zero inner-loop wrap_once and 100% contiguous warp loads
// across the entire grid including left/right boundaries (pure global memory, no shared memory).
template <bool UseLdg>
__global__ void conv_soa_padded(const float* __restrict__ padded_plane, int pitch, int pad_l,
                                const float* __restrict__ w, int rb, int nx, int ny, float* __restrict__ U) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= nx || y >= ny) return;
  const int side = 2 * rb + 1;
  const int x0 = x + pad_l;
  float u = 0.0f;
  for (int dy = -rb; dy <= rb; ++dy) {
    const int yy = wrap_once(y + dy, ny);
    const float* __restrict__ row = padded_plane + static_cast<size_t>(yy) * pitch + x0;
    const float* __restrict__ wrow = w + (dy + rb) * side + rb;
    for (int dx = -rb; dx <= rb; ++dx) {
      u += load_ro<UseLdg>(&wrow[dx]) * load_ro<UseLdg>(&row[dx]);
    }
  }
  U[static_cast<size_t>(y) * nx + x] = u;
}

// Coalesced SoA growth + update: unit-stride reads from U and state, unit-stride writes to next.
__global__ void growth_update_soa(const float* __restrict__ state, const float* __restrict__ U, CouplingTable cp,
                                  int nx, int ny, float* __restrict__ next) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= nx || y >= ny) return;
  const size_t cells = static_cast<size_t>(nx) * ny;
  const size_t i = static_cast<size_t>(y) * nx + x;
  float acc[kNumChannels] = {0.0f, 0.0f, 0.0f};
  for (int k = 0; k < cp.n; ++k) acc[cp.dst[k]] += cp.coef[k] * growth_quad4(U[k * cells + i], cp.m[k], cp.s[k]);
  for (int c = 0; c < kNumChannels; ++c) {
    const float a = state[c * cells + i];
    next[c * cells + i] = clip01(cp.h_sum[c] > 0.0f ? a + acc[c] / cp.h_sum[c] : a);
  }
}

}  // namespace

GpuCoalesced::~GpuCoalesced() { release(); }

void GpuCoalesced::release() {
  cudaFree(d_cur_);
  cudaFree(d_next_);
  cudaFree(d_padded_);
  cudaFree(d_U_);
  cudaFree(d_weights_);
  d_cur_ = d_next_ = d_padded_ = d_U_ = d_weights_ = nullptr;
  t_h2d_.reset();
  t_conv_.reset();
  t_growth_.reset();
  t_d2h_.reset();
}

std::string GpuCoalesced::knob_string() const {
  return "block=" + std::to_string(block_.x) + "x" + std::to_string(block_.y) +
         ";halo_pad=" + (halo_pad_ ? "true" : "false") + ";ldg=" + (ldg_ ? "true" : "false");
}

void GpuCoalesced::init(const LeniaModel& model, int nx, int ny, const Knobs& knobs) {
  release();
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    cudaGetLastError();
    throw UnsupportedConfig("no CUDA device");
  }
  validate_model_for_grid(model, nx, ny);
  nx_ = nx;
  ny_ = ny;
  baked_ = bake_kernels(model);
  if (baked_.kernels.size() > static_cast<size_t>(kMaxKernels))
    throw std::runtime_error("gpu_coalesced: more than kMaxKernels kernels");

  block_ = parse_block(knobs.get_str("block", "32x8"));
  ldg_ = knobs.get_bool("ldg", false);
  halo_pad_ = knobs.get_bool("halo_pad", true);
  grid_ = dim3((nx + block_.x - 1) / block_.x, (ny + block_.y - 1) / block_.y, 1);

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

  const int max_rb = baked_.max_rb();
  pad_l_ = align_up(max_rb, 32);  // keeps x=0 aligned to 128 bytes
  pad_r_ = max_rb;
  pitch_ = align_up(pad_l_ + nx_ + pad_r_, 32);
  if (halo_pad_ && pad_l_ > nx_)
    throw UnsupportedConfig("gpu_coalesced: halo_pad requires nx >= " + std::to_string(pad_l_));

  const size_t weight_bytes = baked_.flat_f.size() * sizeof(float);
  const size_t u_bytes = baked_.kernels.size() * cells() * sizeof(float);
  const size_t padded_bytes =
      halo_pad_ ? static_cast<size_t>(kNumChannels) * ny_ * pitch_ * sizeof(float) : 0;
  require_device_memory(2 * state_bytes() + u_bytes + weight_bytes + padded_bytes, "gpu_coalesced");

  h_soa_.assign(cells() * kNumChannels, 0.0f);
  CUDA_CHECK(cudaMalloc(&d_cur_, state_bytes()));
  CUDA_CHECK(cudaMalloc(&d_next_, state_bytes()));
  if (halo_pad_) CUDA_CHECK(cudaMalloc(&d_padded_, padded_bytes));
  CUDA_CHECK(cudaMalloc(&d_U_, u_bytes));
  CUDA_CHECK(cudaMalloc(&d_weights_, weight_bytes));
  CUDA_CHECK(cudaMemcpy(d_weights_, baked_.flat_f.data(), weight_bytes, cudaMemcpyHostToDevice));
  t_h2d_.reset(new GpuTimer());
  t_conv_.reset(new GpuTimer());
  t_growth_.reset(new GpuTimer());
  t_d2h_.reset(new GpuTimer());
  times_ = {};
}

void GpuCoalesced::set_state(const HostState& s) {
  if (s.nx != nx_ || s.ny != ny_) throw std::runtime_error("gpu_coalesced: set_state size mismatch");
  ScopedWallAccum t(times_.other_ms);
  const size_t n = cells();
  const float* src = s.data.data();
  float* c0 = h_soa_.data();
  float* c1 = c0 + n;
  float* c2 = c1 + n;
  for (size_t i = 0; i < n; ++i) {
    c0[i] = src[i * kNumChannels + 0];
    c1[i] = src[i * kNumChannels + 1];
    c2[i] = src[i * kNumChannels + 2];
  }
}

void GpuCoalesced::get_state(HostState& s) {
  ScopedWallAccum t(times_.other_ms);
  if (s.nx != nx_ || s.ny != ny_) s.resize(nx_, ny_);
  const size_t n = cells();
  float* dst = s.data.data();
  const float* c0 = h_soa_.data();
  const float* c1 = c0 + n;
  const float* c2 = c1 + n;
  for (size_t i = 0; i < n; ++i) {
    dst[i * kNumChannels + 0] = c0[i];
    dst[i * kNumChannels + 1] = c1[i];
    dst[i * kNumChannels + 2] = c2[i];
  }
}

void GpuCoalesced::step(int n) {
  const size_t plane_elems = cells();
  const size_t padded_plane_elems = static_cast<size_t>(ny_) * pitch_;
  const int active_w = pad_l_ + nx_ + pad_r_;
  const dim3 pack_grid((active_w + block_.x - 1) / block_.x,
                       (ny_ + block_.y - 1) / block_.y, kNumChannels);

  for (int s = 0; s < n; ++s) {
    LENIA_NVTX("gpu_step");
    {
      LENIA_NVTX("upload");
      t_h2d_->start();
      CUDA_CHECK(cudaMemcpy(d_cur_, h_soa_.data(), state_bytes(), cudaMemcpyHostToDevice));
      t_h2d_->stop();
    }
    {
      LENIA_NVTX("conv");
      t_conv_->start();
      if (halo_pad_) {
        pack_halo_soa<<<pack_grid, block_>>>(d_cur_, d_padded_, nx_, ny_, pad_l_, active_w, pitch_);
        CUDA_CHECK_LAST();
        for (size_t k = 0; k < baked_.kernels.size(); ++k) {
          const BakedKernel& bk = baked_.kernels[k];
          const float* plane = d_padded_ + static_cast<size_t>(bk.src) * padded_plane_elems;
          if (ldg_) {
            conv_soa_padded<true><<<grid_, block_>>>(plane, pitch_, pad_l_, d_weights_ + baked_.offsets[k], bk.rb, nx_,
                                                     ny_, d_U_ + k * plane_elems);
          } else {
            conv_soa_padded<false><<<grid_, block_>>>(plane, pitch_, pad_l_, d_weights_ + baked_.offsets[k], bk.rb, nx_,
                                                      ny_, d_U_ + k * plane_elems);
          }
          CUDA_CHECK_LAST();
        }
      } else {
        for (size_t k = 0; k < baked_.kernels.size(); ++k) {
          const BakedKernel& bk = baked_.kernels[k];
          const float* plane = d_cur_ + static_cast<size_t>(bk.src) * plane_elems;
          if (ldg_) {
            conv_soa<true><<<grid_, block_>>>(plane, d_weights_ + baked_.offsets[k], bk.rb, nx_, ny_,
                                              d_U_ + k * plane_elems);
          } else {
            conv_soa<false><<<grid_, block_>>>(plane, d_weights_ + baked_.offsets[k], bk.rb, nx_, ny_,
                                               d_U_ + k * plane_elems);
          }
          CUDA_CHECK_LAST();
        }
      }
      t_conv_->stop();
    }
    {
      LENIA_NVTX("growth");
      t_growth_->start();
      growth_update_soa<<<grid_, block_>>>(d_cur_, d_U_, couplings_, nx_, ny_, d_next_);
      CUDA_CHECK_LAST();
      t_growth_->stop();
    }
    {
      LENIA_NVTX("download");
      t_d2h_->start();
      CUDA_CHECK(cudaMemcpy(h_soa_.data(), d_next_, state_bytes(), cudaMemcpyDeviceToHost));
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
