#include "impls/gpu_naive/gpu_naive.cuh"

#include <cstring>
#include <stdexcept>
#include <utility>

#include "core/lenia_math.h"
#include "core/preset.h"
#include "util/cuda_check.h"
#include "util/nvtx.h"
#include "util/timer.h"

namespace lenia {

// ---- kernels ------------------------------------------------------------------------------

// U[y][x] = sum_{dy,dx in [-rb,rb]} w[dy][dx] * A[(y+dy) mod ny][(x+dx) mod nx][src]
// One thread per cell; full box (zero taps included); weights and state from global memory;
// AoS stride-3 state reads. Same per-cell summation order as cpu_ref (dy outer, dx inner).
__global__ void conv_naive(const float* state, int src, const float* w, int rb, int nx, int ny, float* U) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= nx || y >= ny) return;
  const int side = 2 * rb + 1;
  float u = 0.0f;
  for (int dy = -rb; dy <= rb; ++dy) {
    const int yy = wrap_once(y + dy, ny);
    const float* row = state + static_cast<size_t>(yy) * nx * kNumChannels + src;
    const float* wrow = w + (dy + rb) * side + rb;
    for (int dx = -rb; dx <= rb; ++dx) {
      const int xx = wrap_once(x + dx, nx);
      u += wrow[dx] * row[static_cast<size_t>(xx) * kNumChannels];
    }
  }
  U[static_cast<size_t>(y) * nx + x] = u;
}

// next = clip(A + (sum_{k: dst=c} dt*h_k*G_k(U_k)) / sum_h[c], 0, 1) per channel.
__global__ void growth_update(const float* state, const float* U, CouplingTable cp, int nx, int ny, float* next) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= nx || y >= ny) return;
  const size_t cells = static_cast<size_t>(nx) * ny;
  const size_t i = static_cast<size_t>(y) * nx + x;
  float acc[kNumChannels] = {0.0f, 0.0f, 0.0f};
  for (int k = 0; k < cp.n; ++k) acc[cp.dst[k]] += cp.coef[k] * growth_quad4(U[k * cells + i], cp.m[k], cp.s[k]);
  for (int c = 0; c < kNumChannels; ++c) {
    const float a = state[i * kNumChannels + c];
    next[i * kNumChannels + c] = clip01(cp.h_sum[c] > 0.0f ? a + acc[c] / cp.h_sum[c] : a);
  }
}

// ---- host side ----------------------------------------------------------------------------

dim3 parse_block(const std::string& s) {
  size_t xpos = s.find('x');
  int bx = 0, by = 0;
  try {
    if (xpos == std::string::npos) throw std::invalid_argument("no x");
    size_t p1 = 0, p2 = 0;
    bx = std::stoi(s.substr(0, xpos), &p1);
    by = std::stoi(s.substr(xpos + 1), &p2);
    if (p1 != xpos || p2 != s.size() - xpos - 1) throw std::invalid_argument("trailing");
  } catch (const std::exception&) {
    throw std::runtime_error("knob block: expected '<bx>x<by>', got '" + s + "'");
  }
  if (bx <= 0 || by <= 0 || bx * by > 1024) throw std::runtime_error("knob block: invalid block size '" + s + "'");
  return dim3(static_cast<unsigned>(bx), static_cast<unsigned>(by), 1);
}

GpuNaive::~GpuNaive() { release(); }

void GpuNaive::release() {
  // Destructors must not abort: ignore errors (e.g. device already reset).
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

std::string GpuNaive::knob_string() const {
  return "block=" + std::to_string(block_.x) + "x" + std::to_string(block_.y);
}

void GpuNaive::init(const LeniaModel& model, int nx, int ny, const Knobs& knobs) {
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
    throw std::runtime_error("gpu_naive: more than kMaxKernels kernels");

  block_ = parse_block(knobs.get_str("block", "16x16"));
  grid_ = dim3((nx + block_.x - 1) / block_.x, (ny + block_.y - 1) / block_.y, 1);

  couplings_ = CouplingTable{};
  couplings_.n = static_cast<int>(baked_.kernels.size());
  for (int k = 0; k < couplings_.n; ++k) {
    const BakedKernel& bk = baked_.kernels[k];
    couplings_.dst[k] = bk.dst;
    couplings_.m[k] = static_cast<float>(bk.m);
    couplings_.s[k] = static_cast<float>(bk.s);
    couplings_.coef[k] = static_cast<float>(baked_.dt * bk.h);  // dt*h, as in cpu_ref
  }
  for (int c = 0; c < kNumChannels; ++c) couplings_.h_sum[c] = static_cast<float>(baked_.h_sum[c]);

  const size_t weight_bytes = baked_.flat_f.size() * sizeof(float);
  const size_t u_bytes = baked_.kernels.size() * cells() * sizeof(float);
  require_device_memory(2 * state_bytes() + u_bytes + weight_bytes + extra_device_bytes(), "gpu_naive");

  h_state_.assign(cells() * kNumChannels, 0.0f);
  CUDA_CHECK(cudaMalloc(&d_cur_, state_bytes()));
  CUDA_CHECK(cudaMalloc(&d_next_, state_bytes()));
  CUDA_CHECK(cudaMalloc(&d_U_, u_bytes));
  CUDA_CHECK(cudaMalloc(&d_weights_, weight_bytes));
  CUDA_CHECK(cudaMemcpy(d_weights_, baked_.flat_f.data(), weight_bytes, cudaMemcpyHostToDevice));  // once
  t_h2d_.reset(new GpuTimer());
  t_conv_.reset(new GpuTimer());
  t_growth_.reset(new GpuTimer());
  t_d2h_.reset(new GpuTimer());
  times_ = {};
  init_extra(knobs);
}

void GpuNaive::set_state(const HostState& s) {
  if (s.nx != nx_ || s.ny != ny_) throw std::runtime_error("gpu_naive: set_state size mismatch");
  ScopedWallAccum t(times_.other_ms);
  std::memcpy(h_state_.data(), s.data.data(), state_bytes());
}

void GpuNaive::get_state(HostState& s) {
  ScopedWallAccum t(times_.other_ms);
  if (s.nx != nx_ || s.ny != ny_) s.resize(nx_, ny_);
  std::memcpy(s.data.data(), h_state_.data(), state_bytes());
}

void GpuNaive::upload_state() {
  CUDA_CHECK(cudaMemcpy(d_cur_, h_state_.data(), state_bytes(), cudaMemcpyHostToDevice));
}

void GpuNaive::conv_stage() {
  for (size_t k = 0; k < baked_.kernels.size(); ++k) {
    const BakedKernel& bk = baked_.kernels[k];
    conv_naive<<<grid_, block_>>>(d_cur_, bk.src, d_weights_ + baked_.offsets[k], bk.rb, nx_, ny_, d_U_ + k * cells());
    CUDA_CHECK_LAST();
  }
}

void GpuNaive::growth_update_stage() {
  growth_update<<<grid_, block_>>>(d_cur_, d_U_, couplings_, nx_, ny_, d_next_);
  CUDA_CHECK_LAST();
}

void GpuNaive::download_state() {
  CUDA_CHECK(cudaMemcpy(h_state_.data(), d_next_, state_bytes(), cudaMemcpyDeviceToHost));
}

void GpuNaive::step(int n) {
  for (int s = 0; s < n; ++s) {
    LENIA_NVTX("gpu_step");
    {
      LENIA_NVTX("upload");
      t_h2d_->start();
      upload_state();
      t_h2d_->stop();
    }
    {
      LENIA_NVTX("conv");
      t_conv_->start();
      conv_stage();
      t_conv_->stop();
    }
    {
      LENIA_NVTX("growth");
      t_growth_->start();
      growth_update_stage();
      t_growth_->stop();
    }
    {
      LENIA_NVTX("download");
      t_d2h_->start();
      download_state();
      t_d2h_->stop();
    }
    std::swap(d_cur_, d_next_);
    // Read the four stage timers after the step's last stage: no syncs between stages.
    times_.h2d_ms += t_h2d_->elapsed_ms();
    times_.conv_ms += t_conv_->elapsed_ms();
    times_.growth_ms += t_growth_->elapsed_ms();
    times_.d2h_ms += t_d2h_->elapsed_ms();
  }
  CUDA_CHECK(cudaDeviceSynchronize());
}

}  // namespace lenia
