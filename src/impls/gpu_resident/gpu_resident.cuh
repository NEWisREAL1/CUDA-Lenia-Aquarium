// gpu_resident: Persistent VRAM residency optimization over gpu_naive.
//
// Keeps the simulation state in device VRAM across step(n) instead of copying the full state
// H2D and D2H on every step, and avoids per-step host-device synchronization during step(n).
// Uses the exact same conv_naive and growth_update kernels (AoS layout) as gpu_naive so the
// speedup isolates persistent VRAM residency alone.
//
// Knobs:
//   block          = "<bx>x<by>" (default "16x16", inherited from GpuNaive)
//   pinned         = bool (default false): use cudaHostAlloc pinned staging for host transfers
//   transfer_every = int (default 0): 0 = fully resident (upload in set_state, download in
//                    get_state); k > 0 = force a D2H+H2D round-trip every k steps (k=1 matches
//                    gpu_naive's transfer cadence).
#pragma once
#include <cuda_runtime.h>

#include <memory>
#include <string>
#include <vector>

#include "impls/gpu_naive/gpu_naive.cuh"
#include "util/gpu_timer.cuh"

namespace lenia {

class GpuResident : public GpuNaive {
 public:
  GpuResident() = default;
  ~GpuResident() override;

  void set_state(const HostState& s) override;
  void step(int n) override;
  void get_state(HostState& s) override;
  std::string knob_string() const override;

 protected:
  void init_extra(const Knobs& knobs) override;

 private:
  void release_extra();
  void ensure_step_events(int n);

  bool pinned_ = false;
  int transfer_every_ = 0;
  float* h_pinned_ = nullptr;
  std::unique_ptr<GpuTimer> t_h2d_res_, t_d2h_res_;
  // 3 events per step: [3*s + 0] conv start, [3*s + 1] conv stop / growth start, [3*s + 2] growth stop.
  std::vector<cudaEvent_t> step_events_;
};

}  // namespace lenia
