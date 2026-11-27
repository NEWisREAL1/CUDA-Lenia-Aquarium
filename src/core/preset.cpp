#include "core/preset.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "nlohmann/json.hpp"

namespace lenia {

using json = nlohmann::ordered_json;  // keep creature order as written in the file

std::vector<double> parse_fraction_list(const std::string& s) {
  std::vector<double> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    item.erase(std::remove_if(item.begin(), item.end(), [](char c) { return c == ' ' || c == '[' || c == ']'; }),
               item.end());
    if (item.empty()) throw std::runtime_error("empty fraction in '" + s + "'");
    size_t slash = item.find('/');
    try {
      if (slash == std::string::npos) {
        out.push_back(std::stod(item));
      } else {
        double num = std::stod(item.substr(0, slash));
        double den = std::stod(item.substr(slash + 1));
        if (den == 0) throw std::runtime_error("zero denominator");
        out.push_back(num / den);
      }
    } catch (const std::exception&) {
      throw std::runtime_error("bad fraction '" + item + "' in '" + s + "'");
    }
  }
  if (out.empty()) throw std::runtime_error("empty ring list '" + s + "'");
  return out;
}

int kernel_box_radius(const LeniaModel& m, int k) {
  // Small epsilon guard so r*R = 24.000000000001 does not become 25.
  return static_cast<int>(std::ceil(m.kernels[k].r * m.R - 1e-9));
}

void validate_model_for_grid(const LeniaModel& m, int nx, int ny) {
  for (int k = 0; k < m.num_kernels(); ++k) {
    int side = 2 * kernel_box_radius(m, k) + 1;
    if (side > std::min(nx, ny)) {
      throw std::runtime_error("grid " + std::to_string(nx) + "x" + std::to_string(ny) + " is smaller than kernel " +
                               std::to_string(k) + " box (" + std::to_string(side) + ")");
    }
  }
}

LeniaModel load_preset(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open preset '" + path + "'");
  json j;
  try {
    f >> j;
  } catch (const std::exception& e) {
    throw std::runtime_error("preset '" + path + "': JSON parse error: " + e.what());
  }
  auto fail = [&](const std::string& msg) { throw std::runtime_error("preset '" + path + "': " + msg); };

  LeniaModel m;
  m.name = j.value("name", std::string("unnamed"));
  m.source = j.value("source", std::string());
  if (!j.contains("params") || !j["params"].is_array() || j["params"].empty()) fail("missing 'params' array");

  const json& p0 = j["params"][0];
  m.R = p0.at("R").get<int>();
  m.T = p0.at("T").get<double>();
  m.kn = p0.value("kn", 1);
  m.gn = p0.value("gn", 1);
  if (m.R <= 0 || m.T <= 0) fail("R and T must be positive");

  for (size_t k = 0; k < j["params"].size(); ++k) {
    const json& p = j["params"][k];
    try {
      KernelParams kp;
      kp.r = p.value("r", 1.0);
      kp.b_str = p.at("b").get<std::string>();
      kp.b = parse_fraction_list(kp.b_str);
      kp.m = p.at("m").get<double>();
      kp.s = p.at("s").get<double>();
      kp.h = p.value("h", 1.0);
      auto c = p.value("c", std::vector<int>{0, 0});
      if (c.size() != 2) fail("kernel " + std::to_string(k) + ": 'c' must be [src,dst]");
      kp.src = c[0];
      kp.dst = c[1];
      if (kp.src < 0 || kp.src >= kNumChannels || kp.dst < 0 || kp.dst >= kNumChannels)
        fail("kernel " + std::to_string(k) + ": channel out of range");
      if (kp.r <= 0 || kp.s <= 0) fail("kernel " + std::to_string(k) + ": r and s must be positive");
      // Only the polynomial core/growth are implemented; Chakazul stores kn/gn per kernel
      // but uses params[0] for the world. Reject mixed presets instead of silently ignoring.
      if (p.value("kn", m.kn) != m.kn || p.value("gn", m.gn) != m.gn)
        fail("kernel " + std::to_string(k) + ": per-kernel kn/gn differ from params[0]");
      if (p.value("R", m.R) != m.R) fail("kernel " + std::to_string(k) + ": per-kernel R differs from params[0]");
      m.kernels.push_back(kp);
    } catch (const json::exception& e) {
      fail("kernel " + std::to_string(k) + ": " + e.what());
    }
  }
  if (m.kn != 1) fail("only kn=1 (polynomial kernel core) is supported");
  if (m.gn != 1) fail("only gn=1 (polynomial growth) is supported");

  if (j.contains("creatures")) {
    for (auto it = j["creatures"].begin(); it != j["creatures"].end(); ++it) {
      Creature c;
      c.name = it.value().value("name", it.key());
      const json& cells = it.value().at("cells");
      if (!cells.is_array() || cells.size() != kNumChannels)
        fail("creature '" + it.key() + "': 'cells' must have " + std::to_string(kNumChannels) + " RLE strings");
      for (int ch = 0; ch < kNumChannels; ++ch) c.cells[ch] = cells[ch].get<std::string>();
      m.creatures[it.key()] = c;
      m.creature_order.push_back(it.key());
    }
  }
  return m;
}

}  // namespace lenia
