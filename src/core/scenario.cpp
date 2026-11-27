#include "core/scenario.h"

#include <algorithm>
#include <sstream>
#include <stdexcept>

#include "core/rle.h"
#include "core/rng.h"
#include "nlohmann/json.hpp"

namespace lenia {

namespace {

int floor_div(int a, int b) {
  int q = a / b;
  if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
  return q;
}

std::string fmt_double(double v) {
  std::ostringstream os;
  os << v;
  return os.str();
}

void check_spec(const ScenarioSpec& s) {
  if (s.type != "centered" && s.type != "tiled" && s.type != "soup")
    throw std::runtime_error("scenario: unknown type '" + s.type + "' (centered|tiled|soup)");
  if (s.type == "tiled" && s.spacing <= 0) throw std::runtime_error("scenario: spacing must be > 0");
  if (s.type == "soup" && (s.density < 0 || s.density > 1 || s.region <= 0 || s.region > 1))
    throw std::runtime_error("scenario: soup needs density in [0,1] and region in (0,1]");
}

}  // namespace

std::string ScenarioSpec::describe() const {
  if (type == "centered") return "centered:" + creature;
  if (type == "tiled") return "tiled:" + creature + ",spacing=" + std::to_string(spacing);
  return "soup:" + std::to_string(seed) + ",density=" + fmt_double(density) + ",region=" + fmt_double(region);
}

ScenarioSpec parse_scenario_string(const std::string& s) {
  ScenarioSpec sp;
  size_t colon = s.find(':');
  sp.type = s.substr(0, colon);
  std::string rest = colon == std::string::npos ? "" : s.substr(colon + 1);
  std::stringstream ss(rest);
  std::string item;
  bool first = true;
  while (std::getline(ss, item, ',')) {
    size_t eq = item.find('=');
    if (eq == std::string::npos) {
      if (!first) throw std::runtime_error("scenario '" + s + "': expected key=value, got '" + item + "'");
      if (sp.type == "soup")
        sp.seed = std::stoull(item);
      else
        sp.creature = item;
    } else {
      std::string k = item.substr(0, eq), v = item.substr(eq + 1);
      if (k == "spacing") sp.spacing = std::stoi(v);
      else if (k == "density") sp.density = std::stod(v);
      else if (k == "region") sp.region = std::stod(v);
      else if (k == "seed") sp.seed = std::stoull(v);
      else if (k == "creature") sp.creature = v;
      else throw std::runtime_error("scenario '" + s + "': unknown option '" + k + "'");
    }
    first = false;
  }
  check_spec(sp);
  return sp;
}

ScenarioSpec parse_scenario_json(const nlohmann::json& j) {
  if (j.is_string()) return parse_scenario_string(j.get<std::string>());
  if (!j.is_object()) throw std::runtime_error("scenario must be an object or a string");
  ScenarioSpec sp;
  for (auto it = j.begin(); it != j.end(); ++it) {
    const std::string& k = it.key();
    if (k == "type") sp.type = it->get<std::string>();
    else if (k == "creature") sp.creature = it->get<std::string>();
    else if (k == "spacing") sp.spacing = it->get<int>();
    else if (k == "seed") sp.seed = it->get<uint64_t>();
    else if (k == "density") sp.density = it->get<double>();
    else if (k == "region") sp.region = it->get<double>();
    else throw std::runtime_error("scenario: unknown key '" + k + "' (type, creature, spacing, seed, density, region)");
  }
  check_spec(sp);
  return sp;
}

void place_creature(HostState& st, const Creature& c, int rx, int ry, int rw, int rh) {
  for (int ch = 0; ch < kNumChannels; ++ch) {
    CellPattern p = decode_rle(c.cells[ch]);
    // Same centering rule as LeniaNDKC.py Board.add: start = (outer - inner) // 2.
    int x0 = rx + floor_div(rw - p.w, 2);
    int y0 = ry + floor_div(rh - p.h, 2);
    for (int y = 0; y < p.h; ++y)
      for (int x = 0; x < p.w; ++x)
        st.at(HostState::wrap(x0 + x, st.nx), HostState::wrap(y0 + y, st.ny), ch) = p.at(x, y);
  }
}

static const Creature& find_creature(const LeniaModel& m, const std::string& name) {
  auto it = m.creatures.find(name);
  if (it == m.creatures.end()) {
    std::string avail;
    for (const auto& n : m.creature_order) avail += (avail.empty() ? "" : ", ") + n;
    throw std::runtime_error("scenario: creature '" + name + "' not in preset (available: " + avail + ", mix)");
  }
  return it->second;
}

HostState make_initial_state(const ScenarioSpec& spec, const LeniaModel& model, int nx, int ny) {
  check_spec(spec);
  HostState st(nx, ny);
  if (spec.type == "centered") {
    place_creature(st, find_creature(model, spec.creature), 0, 0, nx, ny);
  } else if (spec.type == "tiled") {
    if (spec.creature == "mix" && model.creature_order.empty())
      throw std::runtime_error("scenario: preset has no creatures for 'mix'");
    int tx = std::max(1, nx / spec.spacing), ty = std::max(1, ny / spec.spacing);
    for (int j = 0; j < ty; ++j) {
      for (int i = 0; i < tx; ++i) {
        // Tile bounds split the world evenly (exactly spacing when it divides the size).
        int x0 = static_cast<int>(static_cast<long long>(i) * nx / tx);
        int x1 = static_cast<int>(static_cast<long long>(i + 1) * nx / tx);
        int y0 = static_cast<int>(static_cast<long long>(j) * ny / ty);
        int y1 = static_cast<int>(static_cast<long long>(j + 1) * ny / ty);
        const std::string& name =
            spec.creature == "mix" ? model.creature_order[(j * tx + i) % model.creature_order.size()] : spec.creature;
        place_creature(st, find_creature(model, name), x0, y0, x1 - x0, y1 - y0);
      }
    }
  } else {  // soup
    Pcg32 rng(spec.seed);
    int rw = std::max(1, static_cast<int>(spec.region * nx + 0.5));
    int rh = std::max(1, static_cast<int>(spec.region * ny + 0.5));
    int x0 = (nx - rw) / 2, y0 = (ny - rh) / 2;
    for (int y = y0; y < y0 + rh; ++y) {
      for (int x = x0; x < x0 + rw; ++x) {
        bool fill = rng.uniform01() < spec.density;
        for (int c = 0; c < kNumChannels; ++c) {
          float v = static_cast<float>(rng.uniform01());  // always drawn: stream independent of density
          st.at(x, y, c) = fill ? v : 0.0f;
        }
      }
    }
  }
  return st;
}

}  // namespace lenia
