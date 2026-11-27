// COPY-ME SKELETON for a new optimization (not registered; folders starting with "_" are not
// linked into lenia -- CMake only compile-checks this one).
//
//   1. cp -r src/impls/_template src/impls/gpu_<opt>; rename files, class (GpuTemplate) and id.
//   2. Override only the stage(s) your optimization changes. Everything else (host-owned state,
//      H2D/D2H each step, growth/update, stage timing, NVTX, memory guard) is inherited from
//      GpuNaive, so the comparison against gpu_naive isolates your change.
//      Need a different layout/precision end to end? Implement Simulator directly instead.
//   3. Register in src/sim/registry.cpp (list every knob you read):
//        {"gpu_<opt>", "one line", ImplKind::GPU, {"block", "my_knob"},
//         [] { return std::unique_ptr<Simulator>(new GpuMyOpt()); }},
//   4. Re-run CMake configure, build, ctest (test_conformance checks it vs cpu_ref automatically),
//      then write experiments/<opt>.json (see docs/ADDING_AN_IMPLEMENTATION.md).
#pragma once
#include "impls/gpu_naive/gpu_naive.cuh"

namespace lenia {

class GpuTemplate : public GpuNaive {
 public:
  std::string knob_string() const override;
  // Precision precision() const override { return Precision::FP16; }  // if it changes precision

 protected:
  void init_extra(const Knobs& knobs) override;  // read your knobs, allocate your buffers
  size_t extra_device_bytes() const override;    // so the OOM guard accounts for them
  void conv_stage() override;                    // reads d_cur_ (AoS), writes d_U_ planes

 private:
  int my_knob_ = 1;
};

}  // namespace lenia
