// Explicit list of implementations. Adding one = adding one line in registry.cpp.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "sim/simulator.h"

namespace lenia {

enum class ImplKind { CPU, GPU };

struct ImplInfo {
  std::string id;           // used in experiment files, e.g. "gpu_naive"
  std::string description;  // one line for `lenia list`
  ImplKind kind;            // CPU impls are subject to bench "cpu_limits"
  std::vector<std::string> knob_names;  // knobs it accepts (unknown knobs in an experiment are errors)
  std::function<std::unique_ptr<Simulator>()> factory;
};

const std::vector<ImplInfo>& list_impls();
const ImplInfo* find_impl(const std::string& id);  // nullptr if unknown
std::unique_ptr<Simulator> create_impl(const std::string& id);  // throws if unknown

}  // namespace lenia
