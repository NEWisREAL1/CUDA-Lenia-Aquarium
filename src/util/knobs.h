// Implementation knobs: a string map with typed getters, defaults, and used-key tracking.
// An experiment's "knobs": {"gpu_naive": {"block": ["16x16","32x8"]}} expands to one Knobs per
// cartesian-product combination.
#pragma once
#include <map>
#include <set>
#include <string>
#include <vector>

namespace lenia {

class Knobs {
 public:
  Knobs() = default;
  // Parses "key=value;key2=value2" (also accepts ',' as separator).
  static Knobs parse(const std::string& s);

  void set(const std::string& key, const std::string& value) { kv_[key] = value; }
  bool has(const std::string& key) const { return kv_.count(key) != 0; }
  bool empty() const { return kv_.empty(); }
  const std::map<std::string, std::string>& values() const { return kv_; }

  // Typed getters mark the key as used. Throw std::runtime_error on a malformed value.
  int get_int(const std::string& key, int def) const;
  double get_float(const std::string& key, double def) const;
  std::string get_str(const std::string& key, const std::string& def) const;
  bool get_bool(const std::string& key, bool def) const;

  // Keys that were set but never read by the implementation (likely typos).
  std::vector<std::string> unused_keys() const;

  // Canonical form: keys sorted, "k1=v1;k2=v2" ("" when empty).
  std::string to_string() const;

 private:
  std::map<std::string, std::string> kv_;
  mutable std::set<std::string> used_;
};

// Cartesian product of knob value lists (keys iterate in sorted order, last key fastest).
// An empty grid yields exactly one empty Knobs.
std::vector<Knobs> expand_knob_grid(const std::map<std::string, std::vector<std::string>>& grid);

}  // namespace lenia
