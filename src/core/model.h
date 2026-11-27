// Lenia model description (what the preset file contains, already parsed).
// Semantics follow Chakazul's LeniaNDKC.py: world-level R, T, kn, gn come from params[0].
#pragma once
#include <array>
#include <map>
#include <string>
#include <vector>

namespace lenia {

constexpr int kNumChannels = 3;

// One kernel / coupling: conv(A[src], K) -> growth G(m,s) -> weighted by h into A[dst].
struct KernelParams {
  double r = 1.0;               // relative radius (kernel extends to r*R cells)
  std::vector<double> b;        // ring heights (parsed from "1,1/4")
  std::string b_str;            // verbatim string from the preset
  double m = 0.0, s = 0.0;      // growth center / width
  double h = 1.0;               // growth weight
  int src = 0, dst = 0;         // channel coupling c=[src,dst]
};

struct Creature {
  std::string name;                                // e.g. "**M limus"
  std::array<std::string, kNumChannels> cells;     // verbatim RLE per channel
};

struct LeniaModel {
  std::string name;
  std::string source;
  int R = 24;        // space resolution (cells per unit radius)
  double T = 1.0;    // time resolution, dt = 1/T
  int kn = 1;        // kernel core: 1 = polynomial (4x(1-x))^4
  int gn = 1;        // growth: 1 = polynomial max(0,1-(u-m)^2/(9s^2))^4*2-1
  std::vector<KernelParams> kernels;
  std::map<std::string, Creature> creatures;       // key: short name ("limus")
  std::vector<std::string> creature_order;         // order as written in the preset (used by "mix")

  double dt() const { return 1.0 / T; }
  int num_kernels() const { return static_cast<int>(kernels.size()); }
};

}  // namespace lenia
