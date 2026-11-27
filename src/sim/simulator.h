// The interface every implementation plugs into (CPU reference, naive GPU, optimizations).
// See docs/ADDING_AN_IMPLEMENTATION.md.
#pragma once
#include <memory>
#include <string>

#include "core/model.h"
#include "core/state.h"
#include "util/knobs.h"
#include "util/precision.h"

namespace lenia {

// Per-stage times summed over all steps since the last reset (ms).
// GPU implementations measure with cudaEvents; the CPU reference with a wall clock.
struct StageTimes {
  double h2d_ms = 0, conv_ms = 0, growth_ms = 0, d2h_ms = 0, other_ms = 0;
  double compute_ms() const { return conv_ms + growth_ms; }
};

class Simulator {
 public:
  virtual ~Simulator() = default;

  // Bake/upload weights, allocate buffers. May throw OutOfDeviceMemory / UnsupportedConfig.
  virtual void init(const LeniaModel& model, int nx, int ny, const Knobs& knobs) = 0;
  // Host -> implementation (start of a run).
  virtual void set_state(const HostState& s) = 0;
  // Advance n steps; all work must be complete (synchronized) on return.
  virtual void step(int n) = 0;
  // Implementation -> host (result readable on the host when this returns).
  virtual void get_state(HostState& s) = 0;

  virtual StageTimes stage_times() const { return {}; }
  virtual void reset_stage_times() {}
  virtual Precision precision() const { return Precision::FP32; }
  // Effective knobs (including defaults) for the CSV, canonical "k=v;k=v" form.
  virtual std::string knob_string() const { return ""; }
};

}  // namespace lenia
