// Kernel bake: every implementation gets its weights from here (double-baked, sum-normalized).
//   dist = |(dx,dy)|/R; nonzero only where dist < r_k;
//   Br = B*dist/r_k; weight = core(Br mod 1) * b[min(floor(Br), B-1)];  normalized to sum 1.
// Box: dx,dy in [-rb, rb] with rb = ceil(r_k*R); taps outside the disc are stored as exact zeros.
#pragma once
#include <cstddef>
#include <vector>

#include "core/model.h"

namespace lenia {

struct BakedKernel {
  int rb = 0;                // box half-width
  int side = 0;              // 2*rb+1
  int src = 0, dst = 0;      // coupling
  double m = 0, s = 0, h = 0;
  std::vector<double> w;     // side*side, row-major [dy+rb][dx+rb], sum = 1
  std::vector<float> wf;     // float copy of w (what GPU implementations use)
  double raw_sum = 0;        // sum before normalization
  int nonzero = 0;           // taps with w != 0 (zero-skip analysis)
  int taps() const { return side * side; }
  double at(int dx, int dy) const { return w[static_cast<size_t>(dy + rb) * side + (dx + rb)]; }
};

struct BakedModel {
  int R = 0;
  double dt = 1.0;
  std::vector<BakedKernel> kernels;
  std::vector<float> flat_f;     // all kernels' float weights back to back (GPU upload)
  std::vector<size_t> offsets;   // start of kernel k in flat_f
  double h_sum[kNumChannels] = {0, 0, 0};  // sum of h over kernels with dst = c

  long long taps_per_cell() const;     // sum of full-box taps (work definition for Gtaps/s)
  long long nonzero_per_cell() const;  // sum of nonzero taps
  int max_rb() const;
};

BakedModel bake_kernels(const LeniaModel& m);

}  // namespace lenia
