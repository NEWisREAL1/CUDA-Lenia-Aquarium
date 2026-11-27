// State comparison (candidate vs reference), per channel and overall.
#pragma once
#include <array>
#include <string>

#include "core/model.h"
#include "core/state.h"

namespace lenia {

struct ChannelDiff {
  double max_abs = 0, mean_abs = 0, rmse = 0;
  double mass = 0, ref_mass = 0, rel_mass_diff = 0;  // |mass-ref|/max(ref,eps)
  long long nan_inf = 0;                            // non-finite values in candidate
  int argmax_x = -1, argmax_y = -1;
};

struct CompareResult {
  std::array<ChannelDiff, kNumChannels> ch{};
  double max_abs = 0, mean_abs = 0, rmse = 0, max_rel_mass_diff = 0;
  long long nan_inf = 0;
  int argmax_x = -1, argmax_y = -1, argmax_c = -1;

  // max_abs <= tol and no NaN/Inf. tol < 0 means report-only (only NaN/Inf fail).
  bool passes(double tol) const { return nan_inf == 0 && (tol < 0 || max_abs <= tol); }
  std::string summary() const;
};

// Throws std::runtime_error if dimensions differ.
CompareResult compare_states(const HostState& cand, const HostState& ref);

}  // namespace lenia
