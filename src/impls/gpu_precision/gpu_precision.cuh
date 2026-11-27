// gpu_precision: End-to-end FP32 / FP16 / FP8 / FP4 precision implementations of Lenia.
//
// All four precisions share the exact same SoA 2-cells-per-thread sliding-window pair
// convolution and per-step host <-> device transfer structure, differing only in numeric
// representation and arithmetic precision:
//   - gpu_fp32 : float2 state & weights, FP32 accumulation (precision-study control)
//   - gpu_fp16 : __half2 state & weights, __hfma2 (or FP32) accumulation, 2x less memory/BW
//   - gpu_fp8  : __nv_fp8x2_{e4m3,e5m2} state & weights, native cvt->half2 + __hfma2, 4x less BW
//   - gpu_fp4  : __nv_fp4x2_e2m1 packed (2 vals/byte) state & weights, native Blackwell
//                cvt.rn.f16x2.e2m1x2 + __hfma2, 8x less memory/BW
//
// Per-kernel weight scaling and state scaling keep Lenia's small normalized weights (~1e-3)
// and [0, 1] state values within the representable dynamic range of FP16/FP8/FP4, with exact
// quantized-sum renormalization to eliminate systematic potential bias.
//
// Knobs:
//   block  = '<bx>x<by>' (default 16x16)
//   accum  = 'fp16' | 'fp32' (default 'fp32' for gpu_fp32, 'fp16' for gpu_fp16/fp8/fp4)
//   format = 'e4m3' | 'e5m2' (gpu_fp8 only, default 'e4m3')
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/kernel_bake.h"
#include "impls/gpu_naive/gpu_naive.cuh"
#include "sim/simulator.h"
#include "util/gpu_timer.cuh"
#include "util/precision.h"

namespace lenia {

class GpuPrecision : public Simulator {
 public:
  explicit GpuPrecision(Precision base_precision);
  ~GpuPrecision() override;
  GpuPrecision(const GpuPrecision&) = delete;
  GpuPrecision& operator=(const GpuPrecision&) = delete;

  void init(const LeniaModel& model, int nx, int ny, const Knobs& knobs) override;
  void set_state(const HostState& s) override;
  void step(int n) override;
  void get_state(HostState& s) override;

  StageTimes stage_times() const override { return times_; }
  void reset_stage_times() override { times_ = {}; }
  Precision precision() const override { return prec_; }
  std::string knob_string() const override;

 private:
  void release();
  size_t pair_bytes() const;
  size_t u_pair_bytes() const;
  size_t state_bytes() const { return static_cast<size_t>(kNumChannels) * ny_ * nx2_ * pair_bytes(); }
  size_t u_bytes() const { return baked_.kernels.size() * ny_ * nx2_ * u_pair_bytes(); }

  Precision base_prec_;
  Precision prec_;
  bool accum_fp32_ = false;
  int nx_ = 0, ny_ = 0, nx2_ = 0;
  BakedModel baked_;
  CouplingTable couplings_{};
  dim3 block_{16, 16, 1}, grid_{1, 1, 1};

  float scale_a_ = 1.0f;
  float inv_scale_a_ = 1.0f;
  std::vector<float> inv_scale_u_;  // per-kernel 1 / (sum_q * scale_a)
  std::vector<size_t> w_pair_offsets_;

  std::vector<uint8_t> h_state_;  // host-owned quantized SoA packed-pair state
  void* d_cur_ = nullptr;
  void* d_next_ = nullptr;
  void* d_U_ = nullptr;
  void* d_weights_ = nullptr;

  StageTimes times_;
  std::unique_ptr<GpuTimer> t_h2d_, t_conv_, t_growth_, t_d2h_;
};

}  // namespace lenia
