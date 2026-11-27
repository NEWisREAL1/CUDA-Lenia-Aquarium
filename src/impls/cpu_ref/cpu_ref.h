// cpu_ref: the correctness reference and the speedup denominator.
//   - single thread, double precision, internal AoS state [y][x][c]
//   - spatial convolution over the FULL (2*rb+1)^2 box of every kernel (zero taps included),
//     periodic wrap by conditional add/subtract (hoisted out of the innermost loop)
//   - plain portable C++ compiled /O2 /fp:precise or -O2: no threads, no SIMD intrinsics, no FFT,
//     no fast-math. Not deliberately slow either: loops are ordered so the compiler can
//     pipeline independent cells, while each cell's sum keeps the fixed (dy, dx) order.
//   - staged like the GPU baseline: per coupling k, conv into one U plane, then
//     acc[dst] += dt*h_k*G_k(U); finally A = clip(A + acc/sum_h, 0, 1)
// DO NOT optimize or modify without team agreement: every implementation is verified against it.
#pragma once
#include <vector>

#include "core/kernel_bake.h"
#include "sim/simulator.h"

namespace lenia {

class CpuRef : public Simulator {
 public:
  void init(const LeniaModel& model, int nx, int ny, const Knobs& knobs) override;
  void set_state(const HostState& s) override;
  void step(int n) override;
  void get_state(HostState& s) override;

  StageTimes stage_times() const override { return times_; }
  void reset_stage_times() override { times_ = {}; }
  Precision precision() const override { return Precision::FP64; }
  std::string knob_string() const override { return ""; }

  // Double-precision state access (tests / analysis).
  const std::vector<double>& state_double() const { return A_; }

 private:
  void conv(const BakedKernel& k);
  void growth_accumulate(const BakedKernel& k);
  void update();

  BakedModel baked_;
  int nx_ = 0, ny_ = 0;
  std::vector<double> A_;    // nx*ny*3
  std::vector<double> P_;    // nx*ny (source channel of the current coupling, as a plane)
  std::vector<double> U_;    // nx*ny (potential of the current coupling)
  std::vector<double> acc_;  // nx*ny*3 (sum of dt*h*G per destination channel)
  StageTimes times_;
};

}  // namespace lenia
