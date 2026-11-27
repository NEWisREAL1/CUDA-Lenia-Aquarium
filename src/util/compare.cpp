#include "util/compare.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace lenia {

CompareResult compare_states(const HostState& cand, const HostState& ref) {
  if (cand.nx != ref.nx || cand.ny != ref.ny || cand.nc != ref.nc || cand.size() != ref.size())
    throw std::runtime_error("compare_states: dimension mismatch");
  CompareResult r;
  std::array<double, kNumChannels> sum_abs{}, sum_sq{};
  const size_t n = ref.cells();
  for (int y = 0; y < ref.ny; ++y) {
    for (int x = 0; x < ref.nx; ++x) {
      for (int c = 0; c < kNumChannels; ++c) {
        size_t i = ref.idx(x, y, c);
        double a = cand.data[i], b = ref.data[i];
        ChannelDiff& d = r.ch[c];
        d.ref_mass += b;
        if (!std::isfinite(a)) {
          ++d.nan_inf;
          continue;
        }
        d.mass += a;
        double e = std::fabs(a - b);
        sum_abs[c] += e;
        sum_sq[c] += e * e;
        if (e > d.max_abs || d.argmax_x < 0) {
          d.max_abs = e;
          d.argmax_x = x;
          d.argmax_y = y;
        }
      }
    }
  }
  double tot_abs = 0, tot_sq = 0;
  for (int c = 0; c < kNumChannels; ++c) {
    ChannelDiff& d = r.ch[c];
    d.mean_abs = sum_abs[c] / static_cast<double>(n);
    d.rmse = std::sqrt(sum_sq[c] / static_cast<double>(n));
    d.rel_mass_diff = std::fabs(d.mass - d.ref_mass) / std::max(std::fabs(d.ref_mass), 1e-12);
    tot_abs += sum_abs[c];
    tot_sq += sum_sq[c];
    r.nan_inf += d.nan_inf;
    if (d.max_abs > r.max_abs || r.argmax_c < 0) {
      r.max_abs = d.max_abs;
      r.argmax_x = d.argmax_x;
      r.argmax_y = d.argmax_y;
      r.argmax_c = c;
    }
    r.max_rel_mass_diff = std::max(r.max_rel_mass_diff, d.rel_mass_diff);
  }
  r.mean_abs = tot_abs / static_cast<double>(n * kNumChannels);
  r.rmse = std::sqrt(tot_sq / static_cast<double>(n * kNumChannels));
  return r;
}

std::string CompareResult::summary() const {
  char buf[256];
  std::snprintf(buf, sizeof(buf), "max_abs=%.3e @(%d,%d,c%d) mean_abs=%.3e rmse=%.3e mass_rel=%.3e nan_inf=%lld",
                max_abs, argmax_x, argmax_y, argmax_c, mean_abs, rmse, max_rel_mass_diff, nan_inf);
  return buf;
}

}  // namespace lenia
