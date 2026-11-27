// Host-facing simulation state: float32, AoS interleaved [y][x][c], c = 3 channels.
// This is the exchange format between the harness and every implementation.
#pragma once
#include <array>
#include <cstddef>
#include <vector>

#include "core/model.h"

namespace lenia {

struct HostState {
  int nx = 0, ny = 0;
  int nc = kNumChannels;
  std::vector<float> data;  // size nx*ny*nc

  HostState() = default;
  HostState(int nx_, int ny_) { resize(nx_, ny_); }

  void resize(int nx_, int ny_) {
    nx = nx_;
    ny = ny_;
    nc = kNumChannels;
    data.assign(static_cast<size_t>(nx) * ny * nc, 0.0f);
  }
  size_t cells() const { return static_cast<size_t>(nx) * ny; }
  size_t size() const { return data.size(); }
  size_t idx(int x, int y, int c) const {
    return (static_cast<size_t>(y) * nx + x) * nc + c;
  }
  float& at(int x, int y, int c) { return data[idx(x, y, c)]; }
  float at(int x, int y, int c) const { return data[idx(x, y, c)]; }

  static int wrap(int i, int n) {
    int r = i % n;
    return r < 0 ? r + n : r;
  }

  // Sum of values per channel (computed in double).
  std::array<double, kNumChannels> mass() const {
    std::array<double, kNumChannels> m{};
    for (size_t i = 0; i < cells(); ++i)
      for (int c = 0; c < kNumChannels; ++c) m[c] += data[i * nc + c];
    return m;
  }
};

}  // namespace lenia
