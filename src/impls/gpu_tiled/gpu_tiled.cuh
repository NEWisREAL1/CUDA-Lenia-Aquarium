// gpu_tiled: Shared-memory tiled 2D spatial convolution.
//
// Baseline vs. new code:
//   Inherited unchanged from GpuNaive: host-owned AoS state (h_state_), H2D/D2H transfers
//   (upload_state, download_state), growth_update_stage, GpuTimer stage timing, and NVTX ranges.
//   Overridden here: init_extra() and conv_stage() using shared-memory apron tiling,
//   register-blocked output tiles, source-channel grouping, and constant-memory weights.
//
// Knobs:
//   block    = "<bx>x<by>"               (default "32x8", warp-aligned tile width)
//   coarsen  = "1x1|2x1|4x1|2x2|4x2"     (default "2x2", outputs per thread)
//   fuse_src = true|false                (default true, reuse one SMEM tile per src channel)
//   const_w  = true|false                (default true, cache weights in __constant__ memory)
#pragma once
#include <array>
#include <string>
#include <vector>

#include "impls/gpu_naive/gpu_naive.cuh"

namespace lenia {

class GpuTiled : public GpuNaive {
 public:
  std::string knob_string() const override;

 protected:
  void init_extra(const Knobs& knobs) override;
  void conv_stage() override;

 private:
  struct ChannelGroup {
    int src = 0;
    int max_rb = 0;
    std::vector<int> kernel_indices;
  };

  int rx_ = 2;
  int ry_ = 2;
  bool fuse_src_ = true;
  bool const_w_ = true;
  dim3 tiled_grid_{1, 1, 1};
  int max_optin_smem_ = 49152;

  // Constant-memory offset (in floats) per kernel, or -1 if stored only in d_weights_.
  std::vector<int> const_offsets_;
  std::array<ChannelGroup, kNumChannels> channel_groups_;
};

}  // namespace lenia
