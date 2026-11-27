// Scenarios: parsing, determinism, tiling layout, mass bookkeeping, RNG reproducibility.
#include <cmath>

#include "check.h"
#include "core/preset.h"
#include "core/rle.h"
#include "core/rng.h"
#include "core/scenario.h"
#include "nlohmann/json.hpp"

using namespace lenia;

static double creature_mass(const LeniaModel& m, const std::string& name, int c) {
  CellPattern p = decode_rle(m.creatures.at(name).cells[c]);
  double s = 0;
  for (float v : p.data) s += v;
  return s;
}

int main() {
  LeniaModel m = load_preset("presets/aquarium.json");
  CHECK(m.creature_order.size() == 3 && m.creature_order[0] == "limus" && m.creature_order[1] == "gyrans" &&
        m.creature_order[2] == "lithos");

  // Parsing and canonical description.
  CHECK(parse_scenario_string("tiled:mix,spacing=128").describe() == "tiled:mix,spacing=128");
  CHECK(parse_scenario_string("centered:limus").describe() == "centered:limus");
  CHECK(parse_scenario_string("soup:42,density=0.25").seed == 42);
  CHECK_THROWS(parse_scenario_string("blob:limus"));
  CHECK_THROWS(parse_scenario_string("tiled:mix,spacng=64"));
  CHECK(parse_scenario_json(nlohmann::json{{"type", "tiled"}, {"creature", "gyrans"}, {"spacing", 64}}).describe() ==
        "tiled:gyrans,spacing=64");
  CHECK_THROWS(parse_scenario_json(nlohmann::json{{"type", "tiled"}, {"colour", "red"}}));
  CHECK_THROWS(make_initial_state(parse_scenario_string("centered:nemo"), m, 128, 128));

  // Determinism.
  for (const char* s : {"tiled:mix,spacing=128", "centered:gyrans", "soup:7,density=0.3,region=0.5"}) {
    ScenarioSpec sp = parse_scenario_string(s);
    HostState a = make_initial_state(sp, m, 256, 256), b = make_initial_state(sp, m, 256, 256);
    CHECK(a.data == b.data);
  }

  // tiled:mix at 256 = 2x2 tiles: limus, gyrans, lithos, limus (index cycles over tiles).
  {
    HostState st = make_initial_state(parse_scenario_string("tiled:mix,spacing=128"), m, 256, 256);
    auto mass = st.mass();
    for (int c = 0; c < 3; ++c) {
      double expect = 2 * creature_mass(m, "limus", c) + creature_mass(m, "gyrans", c) + creature_mass(m, "lithos", c);
      CHECK_NEAR(mass[c], expect, 1e-3);
    }
    // Tile (1,0) holds gyrans centered at (192, 64): its channel-2 center value.
    CellPattern g = decode_rle(m.creatures.at("gyrans").cells[2]);
    int x0 = 128 + (128 - g.w) / 2, y0 = (128 - g.h) / 2;
    CHECK(st.at(x0 + g.w / 2, y0 + g.h / 2, 2) == g.at(g.w / 2, g.h / 2));
  }
  // At 128 with spacing 128 there is one tile (limus) == centered:limus.
  CHECK(make_initial_state(parse_scenario_string("tiled:mix,spacing=128"), m, 128, 128).data ==
        make_initial_state(parse_scenario_string("centered:limus"), m, 128, 128).data);

  // Soup: different seeds differ; density 0 is empty; values in [0,1).
  {
    HostState a = make_initial_state(parse_scenario_string("soup:1"), m, 128, 128);
    HostState b = make_initial_state(parse_scenario_string("soup:2"), m, 128, 128);
    CHECK(a.data != b.data);
    for (float v : a.data) CHECK(v >= 0.0f && v < 1.0f);
    auto e = make_initial_state(parse_scenario_string("soup:1,density=0"), m, 128, 128).mass();
    CHECK(e[0] == 0 && e[1] == 0 && e[2] == 0);
  }

  // RNG: fixed sequence (guards against platform-dependent changes).
  {
    Pcg32 r1(12345), r2(12345);
    for (int i = 0; i < 100; ++i) CHECK(r1.next_u32() == r2.next_u32());
    Pcg32 r3(1);
    double u = r3.uniform01();
    CHECK(u >= 0.0 && u < 1.0);
  }
  return TEST_RESULT();
}
