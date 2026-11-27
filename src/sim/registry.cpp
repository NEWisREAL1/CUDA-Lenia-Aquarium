#include "sim/registry.h"

#include <stdexcept>

#include "impls/cpu_ref/cpu_ref.h"
#include "impls/gpu_naive/gpu_naive.cuh"
#include "impls/gpu_zeroskip/gpu_zeroskip.cuh"

namespace lenia {

const std::vector<ImplInfo>& list_impls() {
  static const std::vector<ImplInfo> impls = {
      // id, description, kind, accepted knobs, factory
      {"cpu_ref", "CPU reference: single thread, double precision, full-box spatial conv", ImplKind::CPU, {},
       [] { return std::unique_ptr<Simulator>(new CpuRef()); }},
      {"gpu_naive", "Naive GPU: 1 thread/cell, AoS global memory, H2D/D2H every step", ImplKind::GPU,
       {"block"}, [] { return std::unique_ptr<Simulator>(new GpuNaive()); }},
      {"gpu_zeroskip", "Warp-coherent zero-weight skipping (row-spans / compact taps / uniform branch)",
       ImplKind::GPU, {"block", "mode", "threshold"},
       [] { return std::unique_ptr<Simulator>(new GpuZeroSkip()); }},
  };
  return impls;
}

const ImplInfo* find_impl(const std::string& id) {
  for (const auto& i : list_impls())
    if (i.id == id) return &i;
  return nullptr;
}

std::unique_ptr<Simulator> create_impl(const std::string& id) {
  const ImplInfo* i = find_impl(id);
  if (!i) throw std::runtime_error("unknown implementation '" + id + "' (see `lenia list`)");
  return i->factory();
}

}  // namespace lenia
