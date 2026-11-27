#include "core/kernel_bake.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "core/lenia_math.h"
#include "core/preset.h"

namespace lenia {

long long BakedModel::taps_per_cell() const {
  long long t = 0;
  for (const auto& k : kernels) t += k.taps();
  return t;
}
long long BakedModel::nonzero_per_cell() const {
  long long t = 0;
  for (const auto& k : kernels) t += k.nonzero;
  return t;
}
int BakedModel::max_rb() const {
  int r = 0;
  for (const auto& k : kernels) r = std::max(r, k.rb);
  return r;
}

BakedModel bake_kernels(const LeniaModel& m) {
  if (m.kn != 1) throw std::runtime_error("bake_kernels: only kn=1 supported");
  BakedModel bm;
  bm.R = m.R;
  bm.dt = m.dt();
  for (int k = 0; k < m.num_kernels(); ++k) {
    const KernelParams& p = m.kernels[k];
    BakedKernel bk;
    bk.rb = kernel_box_radius(m, k);
    bk.side = 2 * bk.rb + 1;
    bk.src = p.src;
    bk.dst = p.dst;
    bk.m = p.m;
    bk.s = p.s;
    bk.h = p.h;
    bk.w.assign(static_cast<size_t>(bk.side) * bk.side, 0.0);
    const int B = static_cast<int>(p.b.size());
    double sum = 0;
    for (int dy = -bk.rb; dy <= bk.rb; ++dy) {
      for (int dx = -bk.rb; dx <= bk.rb; ++dx) {
        // Same operation order as LeniaNDKC.py: X = d/R, D = sqrt(X^2 + Y^2).
        double X = static_cast<double>(dx) / m.R, Y = static_cast<double>(dy) / m.R;
        double D = std::sqrt(X * X + Y * Y);
        if (!(D < p.r)) continue;
        double Br = B * D / p.r;
        int ring = std::min(static_cast<int>(std::floor(Br)), B - 1);
        double frac = std::min(Br - std::floor(Br), 1.0);
        double v = kernel_core_quad4(frac) * p.b[ring];
        bk.w[static_cast<size_t>(dy + bk.rb) * bk.side + (dx + bk.rb)] = v;
        sum += v;
      }
    }
    if (!(sum > 0)) throw std::runtime_error("bake_kernels: kernel " + std::to_string(k) + " has zero sum");
    bk.raw_sum = sum;
    bk.wf.resize(bk.w.size());
    for (size_t i = 0; i < bk.w.size(); ++i) {
      bk.w[i] /= sum;
      bk.wf[i] = static_cast<float>(bk.w[i]);
      if (bk.w[i] != 0.0) ++bk.nonzero;
    }
    bm.offsets.push_back(bm.flat_f.size());
    bm.flat_f.insert(bm.flat_f.end(), bk.wf.begin(), bk.wf.end());
    bm.h_sum[bk.dst] += bk.h;
    bm.kernels.push_back(std::move(bk));
  }
  return bm;
}

}  // namespace lenia
