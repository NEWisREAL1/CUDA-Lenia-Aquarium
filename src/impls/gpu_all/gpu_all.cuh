// gpu_all: Combined implementation integrating the best variation of every optimization:
//   1. Persistent VRAM residency (gpu_resident): state stays in VRAM across step(n),
//      zero per-step H2D/D2H, async per-step cudaEvent timing, optional pinned staging.
//   2. Coalesced planar SoA layout (gpu_coalesced): native [c][y][x] VRAM planes,
//      warp-aligned 32x8 blocks, coalesced growth_update, zero deinterleave for FFT.
//   3. Precision (gpu_precision): FP16 (native cufftXt FP16 / __half2 SMEM + __hfma2)
//      or FP32, selectable via `prec`.
//   4. Convolution engine (selectable via `conv`):
//      - conv=fft (default): batched R2C x3 directly on planar VRAM, real-spectrum
//        multiply, batched C2R (inv_batch=15) into U planes (FP16 or FP32).
//      - conv=spatial: combines ALL spatial optimizations in one kernel — planar SoA
//        loads + SMEM apron tiling + 4x2 register coarsening + src-channel fusion
//        (gpu_tiled) + warp-coherent row-span zero-weight skipping in __constant__
//        memory (gpu_zeroskip) + FP16 __hfma2 / FP32 (gpu_precision).
//
// Knobs:
//   block  = "<bx>x<by>" (default "32x8")
//   conv   = "fft" (default) | "spatial"
//   prec   = "fp32" (default) | "fp16"
//   pinned = bool (default true): pinned host staging for set_state/get_state
#pragma once
#include <cuda_runtime.h>
#include <cufft.h>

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

class GpuAll : public Simulator {
 public:
  GpuAll() = default;
  ~GpuAll() override;
  GpuAll(const GpuAll&) = delete;
  GpuAll& operator=(const GpuAll&) = delete;

  void init(const LeniaModel& model, int nx, int ny, const Knobs& knobs) override;
  void set_state(const HostState& s) override;
  void step(int n) override;
  void get_state(HostState& s) override;

  StageTimes stage_times() const override { return times_; }
  void reset_stage_times() override { times_ = {}; }
  Precision precision() const override { return fp16_ ? Precision::FP16 : Precision::FP32; }
  std::string knob_string() const override;

 private:
  enum class ConvEngine { Fft, Spatial };

  void release();
  void destroy_fft_plans();
  void ensure_step_events(int n);
  void init_fft();
  void init_spatial();
  void bake_spectra_fft();
  void conv_fft();
  void conv_spatial();
  void growth_update_stage();

  size_t cells() const { return static_cast<size_t>(nx_) * ny_; }
  size_t elem_bytes() const { return fp16_ ? 2 : 4; }
  size_t state_bytes() const { return static_cast<size_t>(kNumChannels) * cells() * elem_bytes(); }

  // Resolved knobs & model state.
  ConvEngine conv_ = ConvEngine::Fft;
  bool fp16_ = false;
  bool pinned_ = true;
  dim3 block_{32, 8, 1};
  int nx_ = 0, ny_ = 0;
  int nk_ = 0;
  BakedModel baked_;
  CouplingTable couplings_{};

  // FP16 FFT scaling: s_in = min(1, 32768 / cells) (power-of-2) guarantees zero DC overflow
  // in unnormalized FP16 R2C/C2R; growth_update rescales U by inv_u_scale_ = 1 / (cells * s_in).
  float state_scale_ = 1.0f;
  float inv_state_scale_ = 1.0f;
  float u_scale_ = 1.0f;  // multiplier applied to raw U in growth_update

  // Planar SoA VRAM state [c][y][x] + U planes [k][y][x].
  void* d_cur_ = nullptr;
  void* d_next_ = nullptr;
  void* d_U_ = nullptr;

  // Host staging buffer (pinned or pageable) for set_state / get_state only.
  void* h_stage_ = nullptr;
  std::vector<uint8_t> h_pageable_;

  // FFT engine state.
  size_t nh_ = 0;
  int inv_batch_ = 1;
  bool real_spectra_ = true;
  int src_[kMaxKernels] = {};
  cufftHandle plan_fwd_ = 0, plan_inv_ = 0, plan_inv_rem_ = 0;
  bool have_fwd_ = false, have_inv_ = false, have_rem_ = false;
  size_t ws_fwd_ = 0, ws_inv_ = 0, ws_bake_ = 0;
  void* d_work_ = nullptr;
  void* d_S_ = nullptr;
  void* d_K_ = nullptr;
  void* d_P_ = nullptr;

  // Spatial engine state (src-fused SMEM tiled + warp-coherent row-span zero-skip).
  struct SrcGroup {
    int src = 0;
    int count = 0;
    int max_rb = 0;
    int k_idx[kMaxKernels] = {};
    int rb[kMaxKernels] = {};
    int span_off[kMaxKernels] = {};
    int span_cnt[kMaxKernels] = {};
    int w_off[kMaxKernels] = {};
    float inv_w_sum[kMaxKernels] = {};
  };
  std::vector<SrcGroup> src_groups_;
  void* d_spans_ = nullptr;
  void* d_w_packed_ = nullptr;
  bool weights_in_const_ = false;
  bool spans_in_const_ = false;

  // Timing (zero per-step sync during step(n)).
  StageTimes times_;
  std::unique_ptr<GpuTimer> t_h2d_, t_d2h_;
  std::vector<cudaEvent_t> step_events_;
};

}  // namespace lenia
