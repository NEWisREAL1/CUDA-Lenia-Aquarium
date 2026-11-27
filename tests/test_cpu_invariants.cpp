// cpu_ref invariants: range, finiteness, empty world, determinism, periodic translation
// equivariance (exercises the wrap segments), and one step against an independent, obviously
// naive per-cell re-derivation of the update rule.
#include <cmath>

#include "check.h"
#include "core/kernel_bake.h"
#include "core/lenia_math.h"
#include "core/preset.h"
#include "core/scenario.h"
#include "impls/cpu_ref/cpu_ref.h"

using namespace lenia;

static HostState run(const LeniaModel& m, const HostState& init, int steps) {
  CpuRef sim;
  sim.init(m, init.nx, init.ny, Knobs());
  sim.set_state(init);
  sim.step(steps);
  HostState out;
  sim.get_state(out);
  return out;
}

static HostState shifted(const HostState& s, int sx, int sy) {
  HostState o(s.nx, s.ny);
  for (int y = 0; y < s.ny; ++y)
    for (int x = 0; x < s.nx; ++x)
      for (int c = 0; c < 3; ++c) o.at(HostState::wrap(x + sx, s.nx), HostState::wrap(y + sy, s.ny), c) = s.at(x, y, c);
  return o;
}

// Straight from the model definition, no shared loop code with cpu_ref.
static HostState naive_step(const LeniaModel& m, const HostState& s) {
  BakedModel b = bake_kernels(m);
  HostState o(s.nx, s.ny);
  for (int y = 0; y < s.ny; ++y) {
    for (int x = 0; x < s.nx; ++x) {
      double acc[3] = {0, 0, 0};
      for (const auto& k : b.kernels) {
        double u = 0;
        for (int dy = -k.rb; dy <= k.rb; ++dy)
          for (int dx = -k.rb; dx <= k.rb; ++dx)
            u += k.at(dx, dy) * static_cast<double>(s.at(HostState::wrap(x + dx, s.nx), HostState::wrap(y + dy, s.ny), k.src));
        acc[k.dst] += b.dt * k.h * growth_quad4(u, k.m, k.s);
      }
      for (int c = 0; c < 3; ++c)
        o.at(x, y, c) = static_cast<float>(clip01(static_cast<double>(s.at(x, y, c)) + acc[c] / b.h_sum[c]));
    }
  }
  return o;
}

int main() {
  LeniaModel m = load_preset("presets/aquarium.json");
  const int n = 64;  // smallest power of two that fits the 49x49 kernel box
  HostState init = make_initial_state(parse_scenario_string("centered:limus"), m, n, n);

  // Range, finiteness, life.
  HostState a = run(m, init, 5);
  for (float v : a.data) CHECK(std::isfinite(v) && v >= 0.0f && v <= 1.0f);
  auto mass = a.mass();
  CHECK(mass[0] > 1 && mass[1] > 1 && mass[2] > 1);

  // Determinism (two independent instances).
  CHECK(run(m, init, 5).data == a.data);

  // Empty world stays empty (G(0) = -1 for every kernel since m > 0, then clip at 0).
  {
    HostState empty(n, n);
    HostState e = run(m, empty, 3);
    auto em = e.mass();
    CHECK(em[0] == 0 && em[1] == 0 && em[2] == 0);
  }

  // Periodic translation equivariance, shift crosses both wrap edges: bit-exact.
  {
    const int sx = 37, sy = -23;
    HostState b = run(m, shifted(init, sx, sy), 3);
    CHECK(b.data == shifted(run(m, init, 3), sx, sy).data);
  }

  // One step vs the naive re-derivation (non-square to catch x/y mix-ups).
  {
    HostState rect = make_initial_state(parse_scenario_string("soup:3,density=0.6,region=0.8"), m, 80, 56);
    HostState got = run(m, rect, 1);
    HostState want = naive_step(m, rect);
    double maxd = 0;
    for (size_t i = 0; i < got.size(); ++i) maxd = std::fmax(maxd, std::fabs(got.data[i] - want.data[i]));
    CHECK(maxd <= 1e-6);  // float32 output rounding (both computed in double)
    std::printf("cpu_ref vs naive re-derivation (80x56, 1 step): max_abs = %.3e\n", maxd);
  }

  // Grid smaller than the largest kernel box is rejected.
  {
    CpuRef sim;
    CHECK_THROWS(sim.init(m, 32, 32, Knobs()));
  }
  return TEST_RESULT();
}
