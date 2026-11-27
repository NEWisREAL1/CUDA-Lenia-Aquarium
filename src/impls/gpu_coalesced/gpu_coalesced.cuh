// gpu_coalesced: Coalesced global memory access optimization over gpu_naive.
//
// Replaces gpu_naive's stride-3 AoS layout ([y][x][c]) with planar SoA ([c][y][x]) so threads in
// a warp read/write unit-stride contiguous floats instead of stride-12-byte accesses. Uses
// warp-aligned block shapes (default 32x8), __restrict__/__ldg read-only cache loads, and an
// optional wrap-free global ghost-halo row padding mode (no shared memory).
//
// Keeps per-step H2D/D2H of the full state (same byte count as gpu_naive) so the benchmark
// isolates coalesced memory access independently of persistent VRAM residency.
//
// Knobs:
//   block    = "<bx>x<by>" (default "32x8")
//   ldg      = bool (default false): force __ldg() loads (ablation; plain __restrict__ is faster on Turing)
//   halo_pad = bool (default true): pack periodic left/right ghost halos into 128B-aligned global
//              rows before conv to remove inner-loop wrap_once and boundary warp splits
#pragma once
#include <cuda_runtime.h>

#include <memory>
#include <string>
#include <vector>

#include "core/kernel_bake.h"
#include "impls/gpu_naive/gpu_naive.cuh"
#include "sim/simulator.h"
#include "util/gpu_timer.cuh"

namespace lenia {

class GpuCoalesced : public Simulator {
 public:
  GpuCoalesced() = default;
  ~GpuCoalesced() override;
  GpuCoalesced(const GpuCoalesced&) = delete;
  GpuCoalesced& operator=(const GpuCoalesced&) = delete;

  void init(const LeniaModel& model, int nx, int ny, const Knobs& knobs) override;
  void set_state(const HostState& s) override;
  void step(int n) override;
  void get_state(HostState& s) override;

  StageTimes stage_times() const override { return times_; }
  void reset_stage_times() override { times_ = {}; }
  Precision precision() const override { return Precision::FP32; }
  std::string knob_string() const override;

 private:
  void release();
  size_t cells() const { return static_cast<size_t>(nx_) * ny_; }
  size_t state_bytes() const { return cells() * kNumChannels * sizeof(float); }

  int nx_ = 0, ny_ = 0;
  int pad_l_ = 0, pad_r_ = 0, pitch_ = 0;
  bool ldg_ = false;
  bool halo_pad_ = true;
  BakedModel baked_;
  CouplingTable couplings_{};
  dim3 block_{32, 8, 1}, grid_{1, 1, 1};
  std::vector<float> h_soa_;    // host-owned SoA state [c][y][x]
  float* d_cur_ = nullptr;      // device SoA state [c][y][x]
  float* d_next_ = nullptr;     // device SoA state [c][y][x]
  float* d_padded_ = nullptr;   // optional [c][y][pitch_] ghost-padded global state
  float* d_U_ = nullptr;        // num_kernels potential planes
  float* d_weights_ = nullptr;  // baked_.flat_f
  StageTimes times_;
  std::unique_ptr<GpuTimer> t_h2d_, t_conv_, t_growth_, t_d2h_;
};

}  // namespace lenia
