// Deterministic initial states. Generated on the host; every implementation receives the
// identical HostState.
//   centered:<creature>                  one creature in the middle of the world
//   tiled:<mix|creature>[,spacing=128]   lattice of creatures, one per spacing x spacing tile
//                                        ("mix" cycles the preset's creatures by tile index)
//   soup:<seed>[,density=0.5,region=0.5] random values in a centered region (fraction of side)
#pragma once
#include <cstdint>
#include <string>

#include "core/model.h"
#include "core/state.h"
#include "nlohmann/json_fwd.hpp"

namespace lenia {

struct ScenarioSpec {
  std::string type = "tiled";    // centered | tiled | soup
  std::string creature = "mix";  // centered/tiled
  int spacing = 128;             // tiled
  uint64_t seed = 1;             // soup
  double density = 0.5;          // soup: probability a cell is filled
  double region = 0.5;           // soup: side fraction of the filled square

  std::string describe() const;  // canonical string, e.g. "tiled:mix,spacing=128"
};

// From "tiled:mix,spacing=128" style strings. Throws std::runtime_error.
ScenarioSpec parse_scenario_string(const std::string& s);
// From {"type":"tiled","creature":"mix","spacing":128} or a string. Unknown keys are errors.
ScenarioSpec parse_scenario_json(const nlohmann::json& j);

HostState make_initial_state(const ScenarioSpec& spec, const LeniaModel& model, int nx, int ny);

// Write a creature into the state, centered in the rectangle [rx, rx+rw) x [ry, ry+rh),
// with periodic wrap. Overwrites (does not add to) existing values.
void place_creature(HostState& st, const Creature& c, int rx, int ry, int rw, int rh);

}  // namespace lenia
