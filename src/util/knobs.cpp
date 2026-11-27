#include "util/knobs.h"

#include <algorithm>
#include <cctype>
#include <sstream>
#include <stdexcept>

namespace lenia {

Knobs Knobs::parse(const std::string& s) {
  Knobs k;
  std::string item;
  std::string norm = s;
  std::replace(norm.begin(), norm.end(), ',', ';');
  std::stringstream ss(norm);
  while (std::getline(ss, item, ';')) {
    if (item.empty()) continue;
    size_t eq = item.find('=');
    if (eq == std::string::npos || eq == 0) throw std::runtime_error("knobs: expected key=value, got '" + item + "'");
    k.set(item.substr(0, eq), item.substr(eq + 1));
  }
  return k;
}

int Knobs::get_int(const std::string& key, int def) const {
  auto it = kv_.find(key);
  if (it == kv_.end()) return def;
  used_.insert(key);
  try {
    size_t pos = 0;
    int v = std::stoi(it->second, &pos);
    if (pos != it->second.size()) throw std::invalid_argument("trailing");
    return v;
  } catch (const std::exception&) {
    throw std::runtime_error("knob '" + key + "': expected integer, got '" + it->second + "'");
  }
}

double Knobs::get_float(const std::string& key, double def) const {
  auto it = kv_.find(key);
  if (it == kv_.end()) return def;
  used_.insert(key);
  try {
    size_t pos = 0;
    double v = std::stod(it->second, &pos);
    if (pos != it->second.size()) throw std::invalid_argument("trailing");
    return v;
  } catch (const std::exception&) {
    throw std::runtime_error("knob '" + key + "': expected number, got '" + it->second + "'");
  }
}

std::string Knobs::get_str(const std::string& key, const std::string& def) const {
  auto it = kv_.find(key);
  if (it == kv_.end()) return def;
  used_.insert(key);
  return it->second;
}

bool Knobs::get_bool(const std::string& key, bool def) const {
  auto it = kv_.find(key);
  if (it == kv_.end()) return def;
  used_.insert(key);
  std::string v = it->second;
  std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (v == "1" || v == "true" || v == "on" || v == "yes") return true;
  if (v == "0" || v == "false" || v == "off" || v == "no") return false;
  throw std::runtime_error("knob '" + key + "': expected bool, got '" + it->second + "'");
}

std::vector<std::string> Knobs::unused_keys() const {
  std::vector<std::string> out;
  for (const auto& kv : kv_)
    if (!used_.count(kv.first)) out.push_back(kv.first);
  return out;
}

std::string Knobs::to_string() const {
  std::string s;
  for (const auto& kv : kv_) {
    if (!s.empty()) s += ';';
    s += kv.first + "=" + kv.second;
  }
  return s;
}

std::vector<Knobs> expand_knob_grid(const std::map<std::string, std::vector<std::string>>& grid) {
  std::vector<Knobs> out(1);
  for (const auto& kv : grid) {
    if (kv.second.empty()) throw std::runtime_error("knob '" + kv.first + "': empty value list");
    std::vector<Knobs> next;
    for (const Knobs& base : out) {
      for (const auto& v : kv.second) {
        Knobs k = base;
        k.set(kv.first, v);
        next.push_back(k);
      }
    }
    out.swap(next);
  }
  return out;
}

}  // namespace lenia
