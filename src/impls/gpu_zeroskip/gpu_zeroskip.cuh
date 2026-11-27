// gpu_zeroskip: Warp-coherent zero-weight skipping for Lenia 2D spatial convolution.
//
// Subclasses GpuNaive and overrides only conv_stage() so all other stages (host-owned AoS
// state, H2D/D2H, growth/update, timing) match gpu_naive identically.
//
// Because Lenia kernel weights K_k(dy, dx) are spatially invariant across the grid, all 32
// threads in a warp share the exact same sparsity pattern (~30.3% exact zeros in aquarium).
// Pre-compacting nonzero weights on the host eliminates zero taps with ZERO warp divergence.
//
// Knobs:
//   block     = '<bx>x<by>' (default 16x16, inherited)
//   mode      = 'spans' (default) | 'compact' | 'branch'
//               spans   : row-grouped contiguous nonzero runs (dy, dx_begin, dx_end) + packed
//                         weights; computes row pointer once per span, zero branch divergence
//               compact : flat compacted (dx, dy, w) nonzero tap list, zero branch divergence
//               branch  : full-box loop with warp-uniform if (w != 0) check (ablation baseline)
//   threshold = float >= 0 (default 0.0; exact zero skipping when 0.0; if > 0, weights with
//               |w| <= threshold are skipped and remaining weights are renormalized to sum 1)
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "impls/gpu_naive/gpu_naive.cuh"

namespace lenia {

// 8-byte aligned row span: single 64-bit warp-uniform load.
struct alignas(8) NonzeroSpan {
  int16_t dy;
  int16_t dx_begin;
  int16_t dx_end;
  int16_t pad;
};

// 8-byte aligned compacted tap: single 64-bit warp-uniform load.
struct alignas(8) NonzeroTap {
  int16_t dx;
  int16_t dy;
  float w;
};

class GpuZeroSkip : public GpuNaive {
 public:
  GpuZeroSkip() = default;
  ~GpuZeroSkip() override;

  std::string knob_string() const override;

 protected:
  void init_extra(const Knobs& knobs) override;
  size_t extra_device_bytes() const override;
  void conv_stage() override;

 private:
  void release_extra();

  enum class Mode { Spans, Compact, Branch };
  Mode mode_ = Mode::Spans;
  float threshold_ = 0.0f;

  // Per-kernel slice descriptors into the flat device arrays.
  std::vector<size_t> span_offsets_;
  std::vector<int> span_counts_;
  std::vector<size_t> w_offsets_;
  std::vector<size_t> tap_offsets_;
  std::vector<int> tap_counts_;

  NonzeroSpan* d_spans_ = nullptr;
  float* d_w_packed_ = nullptr;
  NonzeroTap* d_taps_ = nullptr;
  float* d_w_thresh_ = nullptr;  // full-box thresholded weights for mode=branch
};

}  // namespace lenia
