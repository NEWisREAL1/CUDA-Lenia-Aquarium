// Wall-clock timer (host). GPU event timer is in gpu_timer.cuh.
#pragma once
#include <chrono>

namespace lenia {

class WallTimer {
 public:
  using clock = std::chrono::steady_clock;
  WallTimer() { start(); }
  void start() { t0_ = clock::now(); }
  double elapsed_ms() const { return std::chrono::duration<double, std::milli>(clock::now() - t0_).count(); }

 private:
  clock::time_point t0_;
};

// Accumulates wall time into a double (ms) for the lifetime of the scope.
class ScopedWallAccum {
 public:
  explicit ScopedWallAccum(double& acc_ms) : acc_(acc_ms) {}
  ~ScopedWallAccum() { acc_ += t_.elapsed_ms(); }
  ScopedWallAccum(const ScopedWallAccum&) = delete;
  ScopedWallAccum& operator=(const ScopedWallAccum&) = delete;

 private:
  double& acc_;
  WallTimer t_;
};

}  // namespace lenia
