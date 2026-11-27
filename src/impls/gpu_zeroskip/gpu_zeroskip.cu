#include "impls/gpu_zeroskip/gpu_zeroskip.cuh"

#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "core/lenia_math.h"
#include "util/cuda_check.h"

namespace lenia {

namespace {

// Mode 1 (default): Warp-coherent row-span RLE.
// Every thread in a warp reads the exact same NonzeroSpan and executes the exact same inner
// dx loop [dx_begin, dx_end] with zero divergence and sequential packed weight reads.
__global__ void conv_zeroskip_spans(const float* __restrict__ state, int src,
                                    const NonzeroSpan* __restrict__ spans, int num_spans,
                                    const float* __restrict__ w_packed, int nx, int ny,
                                    float* __restrict__ U) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= nx || y >= ny) return;

  float u = 0.0f;
  const float* wp = w_packed;
  for (int s = 0; s < num_spans; ++s) {
    const NonzeroSpan sp = spans[s];
    const int yy = wrap_once(y + sp.dy, ny);
    const float* row = state + static_cast<size_t>(yy) * nx * kNumChannels + src;
    for (int dx = sp.dx_begin; dx <= sp.dx_end; ++dx) {
      const int xx = wrap_once(x + dx, nx);
      u += (*wp++) * row[static_cast<size_t>(xx) * kNumChannels];
    }
  }
  U[static_cast<size_t>(y) * nx + x] = u;
}

// Mode 2: Warp-coherent flat compacted (dx, dy, w) nonzero tap list.
__global__ void conv_zeroskip_compact(const float* __restrict__ state, int src,
                                      const NonzeroTap* __restrict__ taps, int num_taps,
                                      int nx, int ny, float* __restrict__ U) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= nx || y >= ny) return;

  float u = 0.0f;
  for (int t = 0; t < num_taps; ++t) {
    const NonzeroTap tap = taps[t];
    const int yy = wrap_once(y + tap.dy, ny);
    const int xx = wrap_once(x + tap.dx, nx);
    u += tap.w * state[(static_cast<size_t>(yy) * nx + xx) * kNumChannels + src];
  }
  U[static_cast<size_t>(y) * nx + x] = u;
}

// Mode 3: Full-box loop with warp-uniform runtime zero-weight branch (ablation).
// All 32 threads read the exact same wval, so the branch is warp-coherent (zero divergence),
// skipping state loads and FMAs for zero weights while keeping full-box loop overhead.
__global__ void conv_zeroskip_branch(const float* __restrict__ state, int src,
                                     const float* __restrict__ w, int rb, int nx, int ny,
                                     float* __restrict__ U) {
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
      const float wval = wrow[dx];
      if (wval != 0.0f) {
        const int xx = wrap_once(x + dx, nx);
        u += wval * row[static_cast<size_t>(xx) * kNumChannels];
      }
    }
  }
  U[static_cast<size_t>(y) * nx + x] = u;
}

std::string format_threshold(float t) {
  if (t == 0.0f) return "0";
  std::ostringstream oss;
  oss << std::setprecision(4) << t;
  return oss.str();
}

}  // namespace

GpuZeroSkip::~GpuZeroSkip() { release_extra(); }

void GpuZeroSkip::release_extra() {
  cudaFree(d_spans_);
  cudaFree(d_w_packed_);
  cudaFree(d_taps_);
  cudaFree(d_w_thresh_);
  d_spans_ = nullptr;
  d_w_packed_ = nullptr;
  d_taps_ = nullptr;
  d_w_thresh_ = nullptr;
}

size_t GpuZeroSkip::extra_device_bytes() const {
  // Upper bound on packed spans/taps/weights (< 300 KiB for aquarium).
  return baked_.flat_f.size() * (sizeof(NonzeroTap) + sizeof(NonzeroSpan) + 2 * sizeof(float));
}

std::string GpuZeroSkip::knob_string() const {
  const char* mstr = mode_ == Mode::Spans ? "spans" : (mode_ == Mode::Compact ? "compact" : "branch");
  return GpuNaive::knob_string() + ";mode=" + mstr + ";threshold=" + format_threshold(threshold_);
}

void GpuZeroSkip::init_extra(const Knobs& knobs) {
  release_extra();

  const std::string mstr = knobs.get_str("mode", "spans");
  if (mstr == "spans") {
    mode_ = Mode::Spans;
  } else if (mstr == "compact") {
    mode_ = Mode::Compact;
  } else if (mstr == "branch") {
    mode_ = Mode::Branch;
  } else {
    throw std::runtime_error("gpu_zeroskip: unknown mode '" + mstr + "' (expected spans|compact|branch)");
  }

  threshold_ = static_cast<float>(knobs.get_float("threshold", 0.0));
  if (threshold_ < 0.0f) {
    throw std::runtime_error("gpu_zeroskip: threshold must be >= 0");
  }

  const size_t nk = baked_.kernels.size();
  span_offsets_.assign(nk, 0);
  span_counts_.assign(nk, 0);
  w_offsets_.assign(nk, 0);
  tap_offsets_.assign(nk, 0);
  tap_counts_.assign(nk, 0);

  std::vector<NonzeroSpan> all_spans;
  std::vector<float> all_w_packed;
  std::vector<NonzeroTap> all_taps;
  std::vector<float> all_w_thresh;

  for (size_t k = 0; k < nk; ++k) {
    const BakedKernel& bk = baked_.kernels[k];
    const int rb = bk.rb;
    const int side = bk.side;

    // Build thresholded weight copy; renormalize only when threshold > 0 so threshold == 0
    // stays bit-identical to baked_.flat_f and gpu_naive.
    std::vector<float> wk(bk.wf.size(), 0.0f);
    double kept_sum = 0.0;
    for (size_t i = 0; i < bk.wf.size(); ++i) {
      if (std::fabs(bk.wf[i]) > threshold_) {
        wk[i] = bk.wf[i];
        kept_sum += static_cast<double>(bk.wf[i]);
      }
    }
    if (threshold_ > 0.0f && kept_sum > 0.0) {
      const double inv = 1.0 / kept_sum;
      for (float& v : wk) {
        if (v != 0.0f) v = static_cast<float>(static_cast<double>(v) * inv);
      }
    }

    span_offsets_[k] = all_spans.size();
    w_offsets_[k] = all_w_packed.size();
    tap_offsets_[k] = all_taps.size();

    for (int dy = -rb; dy <= rb; ++dy) {
      const int row_base = (dy + rb) * side;
      int dx = -rb;
      while (dx <= rb) {
        if (wk[row_base + (dx + rb)] == 0.0f) {
          ++dx;
          continue;
        }
        const int dx_begin = dx;
        while (dx <= rb && wk[row_base + (dx + rb)] != 0.0f) {
          const float wv = wk[row_base + (dx + rb)];
          all_w_packed.push_back(wv);
          all_taps.push_back(NonzeroTap{static_cast<int16_t>(dx), static_cast<int16_t>(dy), wv});
          ++dx;
        }
        const int dx_end = dx - 1;
        all_spans.push_back(NonzeroSpan{static_cast<int16_t>(dy), static_cast<int16_t>(dx_begin),
                                        static_cast<int16_t>(dx_end), 0});
      }
    }

    span_counts_[k] = static_cast<int>(all_spans.size() - span_offsets_[k]);
    tap_counts_[k] = static_cast<int>(all_taps.size() - tap_offsets_[k]);
    all_w_thresh.insert(all_w_thresh.end(), wk.begin(), wk.end());
  }

  if (mode_ == Mode::Spans && !all_spans.empty()) {
    CUDA_CHECK(cudaMalloc(&d_spans_, all_spans.size() * sizeof(NonzeroSpan)));
    CUDA_CHECK(cudaMemcpy(d_spans_, all_spans.data(), all_spans.size() * sizeof(NonzeroSpan),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_w_packed_, all_w_packed.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_w_packed_, all_w_packed.data(), all_w_packed.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
  } else if (mode_ == Mode::Compact && !all_taps.empty()) {
    CUDA_CHECK(cudaMalloc(&d_taps_, all_taps.size() * sizeof(NonzeroTap)));
    CUDA_CHECK(cudaMemcpy(d_taps_, all_taps.data(), all_taps.size() * sizeof(NonzeroTap),
                          cudaMemcpyHostToDevice));
  } else if (mode_ == Mode::Branch && !all_w_thresh.empty()) {
    CUDA_CHECK(cudaMalloc(&d_w_thresh_, all_w_thresh.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_w_thresh_, all_w_thresh.data(), all_w_thresh.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
  }
}

void GpuZeroSkip::conv_stage() {
  for (size_t k = 0; k < baked_.kernels.size(); ++k) {
    const BakedKernel& bk = baked_.kernels[k];
    float* dst_U = d_U_ + k * cells();
    if (mode_ == Mode::Spans) {
      conv_zeroskip_spans<<<grid_, block_>>>(d_cur_, bk.src, d_spans_ + span_offsets_[k],
                                             span_counts_[k], d_w_packed_ + w_offsets_[k],
                                             nx_, ny_, dst_U);
    } else if (mode_ == Mode::Compact) {
      conv_zeroskip_compact<<<grid_, block_>>>(d_cur_, bk.src, d_taps_ + tap_offsets_[k],
                                               tap_counts_[k], nx_, ny_, dst_U);
    } else {
      conv_zeroskip_branch<<<grid_, block_>>>(d_cur_, bk.src, d_w_thresh_ + baked_.offsets[k],
                                              bk.rb, nx_, ny_, dst_U);
    }
    CUDA_CHECK_LAST();
  }
}

}  // namespace lenia
