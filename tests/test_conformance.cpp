// Conformance: EVERY registered implementation must match cpu_ref at 128^2 (tiled:mix) at
// steps 1 and 10 within its precision's default tolerance. New implementations are picked up
// automatically from the registry. UNSUPPORTED / OOM configurations are reported, not failed.
#include <cstdio>
#include <new>

#include "check.h"
#include "core/preset.h"
#include "core/scenario.h"
#include "sim/registry.h"
#include "util/compare.h"
#include "util/cuda_check.h"
#include "util/precision.h"

using namespace lenia;

int main() {
  LeniaModel m = load_preset("presets/aquarium.json");
  const int n = 128;
  const int checkpoints[] = {1, 10};
  HostState init = make_initial_state(parse_scenario_string("tiled:mix,spacing=128"), m, n, n);

  // Reference states.
  HostState ref[2];
  {
    auto r = create_impl("cpu_ref");
    r->init(m, n, n, Knobs());
    r->set_state(init);
    r->step(checkpoints[0]);
    r->get_state(ref[0]);
    r->step(checkpoints[1] - checkpoints[0]);
    r->get_state(ref[1]);
  }

  for (const auto& info : list_impls()) {
    try {
      auto sim = info.factory();
      sim->init(m, n, n, Knobs());
      sim->set_state(init);
      double tol = default_tolerance(sim->precision());
      int cur = 0;
      for (int i = 0; i < 2; ++i) {
        sim->step(checkpoints[i] - cur);
        cur = checkpoints[i];
        HostState got;
        sim->get_state(got);
        CompareResult r = compare_states(got, ref[i]);
        std::printf("%-14s %-5s step %2d  %s  tol=%g  %s\n", info.id.c_str(), precision_name(sim->precision()),
                    checkpoints[i], r.summary().c_str(), tol, r.passes(tol) ? "PASS" : "FAIL");
        CHECK(r.passes(tol));
      }
    } catch (const UnsupportedConfig& e) {
      std::printf("%-14s UNSUPPORTED on this device: %s\n", info.id.c_str(), e.what());
    } catch (const OutOfDeviceMemory& e) {
      std::printf("%-14s OOM_SKIPPED: %s\n", info.id.c_str(), e.what());
    } catch (const std::exception& e) {
      std::printf("%-14s ERROR: %s\n", info.id.c_str(), e.what());
      CHECK(false);
    }
  }
  return TEST_RESULT();
}
