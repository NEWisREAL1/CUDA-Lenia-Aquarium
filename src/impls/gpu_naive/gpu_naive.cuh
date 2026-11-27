// gpu_naive: the second baseline. Every GPU optimization is compared against it.
//
// The state is HOST-OWNED (pageable std::vector<float>, AoS [y][x][c]). Every step:
//   1. upload_state()        cudaMemcpy H2D of the full AoS state (pageable)        -> h2d_ms
//   2. conv_stage()          15 x conv_naive<<<>>>: one thread per cell, full (2rb+1)^2
//                            box (zero taps included), weights in plain global memory,
//                            stride-3 AoS reads; writes one float U plane per coupling -> conv_ms
//   3. growth_update_stage() growth_update<<<>>>: per cell sum dt*h_k*G_k(U_k) per dst
//                            channel, A + acc/sum_h, clip -> d_next_ (AoS)              -> growth_ms
//   4. download_state()      cudaMemcpy D2H of d_next_ into the host state             -> d2h_ms
//   then d_cur_/d_next_ are swapped, so d_cur_ always holds the newest device state.
// Stage times come from cudaEvent pairs (GpuTimer) read once per step after the D2H, so no
// extra synchronization is inserted between stages.
//
// Deliberately NOT done (each is someone's optimization): zero-tap skipping, __constant__ /
// shared memory / __ldg / __restrict__, pinned memory, streams/overlap, SoA layout, FFT,
// fused kernels, reduced precision, -use_fast_math.
//
// Extending: subclass and override one protected stage hook, e.g.
//   tiling / zero-skip / cuFFT -> conv_stage()      (read d_cur_, write d_U_ planes)
//   residency                   -> upload_state()/download_state() as no-ops and move the
//                                  transfers into set_state()/get_state() (d_cur_ is current)
// Knobs: block = "<bx>x<by>" (default 16x16), used by both kernels.
// DO NOT modify without team agreement.
#pragma once
#include <cuda_runtime.h>

#include <memory>
#include <string>
#include <vector>

#include "core/kernel_bake.h"
#include "sim/simulator.h"
#include "util/gpu_timer.cuh"

namespace lenia {

// Coupling table passed BY VALUE to growth_update (fits easily in kernel parameter space).
constexpr int kMaxKernels = 32;
struct CouplingTable {
  int n = 0;
  int dst[kMaxKernels];
  float m[kMaxKernels], s[kMaxKernels], coef[kMaxKernels];  // coef = dt*h
  float h_sum[kNumChannels];
};

class GpuNaive : public Simulator {
 public:
  GpuNaive() = default;
  ~GpuNaive() override;
  GpuNaive(const GpuNaive&) = delete;
  GpuNaive& operator=(const GpuNaive&) = delete;

  void init(const LeniaModel& model, int nx, int ny, const Knobs& knobs) override;
  void set_state(const HostState& s) override;
  void step(int n) override;
  void get_state(HostState& s) override;

  StageTimes stage_times() const override { return times_; }
  void reset_stage_times() override { times_ = {}; }
  Precision precision() const override { return Precision::FP32; }
  std::string knob_string() const override;

 protected:
  // ---- stage hooks (called once per step, in this order) --------------------------------
  virtual void upload_state();         // h_state_ -> d_cur_
  virtual void conv_stage();           // d_cur_ -> d_U_ (num_kernels planes of nx*ny floats)
  virtual void growth_update_stage();  // d_cur_, d_U_ -> d_next_
  virtual void download_state();       // d_next_ -> h_state_
  // Extra device bytes a subclass will allocate (added to the memory check in init()).
  virtual size_t extra_device_bytes() const { return 0; }
  // Called at the end of init() after the base buffers exist (allocate subclass buffers here).
  virtual void init_extra(const Knobs& knobs) { (void)knobs; }

  size_t cells() const { return static_cast<size_t>(nx_) * ny_; }
  size_t state_bytes() const { return cells() * kNumChannels * sizeof(float); }

  // ---- shared state, available to subclasses --------------------------------------------
  int nx_ = 0, ny_ = 0;
  BakedModel baked_;
  CouplingTable couplings_{};
  dim3 block_{16, 16, 1}, grid_{1, 1, 1};
  std::vector<float> h_state_;  // host-owned state (pageable), AoS [y][x][c]
  float* d_cur_ = nullptr;      // AoS state read by the step
  float* d_next_ = nullptr;     // AoS state written by the step
  float* d_U_ = nullptr;        // num_kernels potential planes, plane k at d_U_ + k*cells()
  float* d_weights_ = nullptr;  // baked_.flat_f (kernel k at baked_.offsets[k])
  StageTimes times_;

 private:
  void release();
  std::unique_ptr<GpuTimer> t_h2d_, t_conv_, t_growth_, t_d2h_;
};

// "16x16" -> dim3(16,16). Throws std::runtime_error on malformed / oversized blocks.
dim3 parse_block(const std::string& s);

}  // namespace lenia
