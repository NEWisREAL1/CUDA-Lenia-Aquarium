#include "sim/registry.h"

#include <stdexcept>

#include "impls/cpu_ref/cpu_ref.h"
#include "impls/gpu_coalesced/gpu_coalesced.cuh"
#include "impls/gpu_all/gpu_all.cuh"
#include "impls/gpu_fft/gpu_fft.cuh"
#include "impls/gpu_naive/gpu_naive.cuh"
#include "impls/gpu_tiled/gpu_tiled.cuh"
#include "impls/gpu_zeroskip/gpu_zeroskip.cuh"
#include "impls/gpu_precision/gpu_precision.cuh"
#include "impls/gpu_resident/gpu_resident.cuh"

namespace lenia {

const std::vector<ImplInfo>& list_impls() {
  static const std::vector<ImplInfo> impls = {
      // id, description, kind, accepted knobs, factory
      {"cpu_ref", "CPU reference: single thread, double precision, full-box spatial conv", ImplKind::CPU, {},
       [] { return std::unique_ptr<Simulator>(new CpuRef()); }},
      {"gpu_naive", "Naive GPU: 1 thread/cell, AoS global memory, H2D/D2H every step", ImplKind::GPU,
       {"block"}, [] { return std::unique_ptr<Simulator>(new GpuNaive()); }},
      {"gpu_tiled", "Shared-memory tiled 2D conv: SMEM apron staging, RXxRY register blocking, src-channel fusion, const weights",
       ImplKind::GPU, {"block", "coarsen", "fuse_src", "const_w"},
       [] { return std::unique_ptr<Simulator>(new GpuTiled()); }},
      {"gpu_zeroskip", "Warp-coherent zero-weight skipping (row-spans / compact taps / uniform branch)",
       ImplKind::GPU, {"block", "mode", "threshold"},
       [] { return std::unique_ptr<Simulator>(new GpuZeroSkip()); }},
      {"gpu_fp32", "Precision study (FP32): SoA 2-cell/thread sliding-window pair conv, FP32 state/weights",
       ImplKind::GPU, {"block"}, [] { return std::unique_ptr<Simulator>(new GpuPrecision(Precision::FP32)); }},
      {"gpu_fp16", "Precision study (FP16): SoA __half2 state/weights, __hfma2 conv, 2x less memory/BW",
       ImplKind::GPU, {"block", "accum"},
       [] { return std::unique_ptr<Simulator>(new GpuPrecision(Precision::FP16)); }},
      {"gpu_fp8", "Precision study (FP8): SoA __nv_fp8x2 (e4m3/e5m2) state/weights, native cvt+__hfma2, 4x less BW",
       ImplKind::GPU, {"block", "accum", "format"},
       [] { return std::unique_ptr<Simulator>(new GpuPrecision(Precision::FP8_E4M3)); }},
      {"gpu_fp4", "Precision study (FP4): SoA __nv_fp4x2_e2m1 (2/byte) state/weights, Blackwell cvt+__hfma2, 8x less BW",
       ImplKind::GPU, {"block", "accum"},
       [] { return std::unique_ptr<Simulator>(new GpuPrecision(Precision::FP4_E2M1)); }},
      {"gpu_resident", "Persistent VRAM residency: state stays on GPU across steps (AoS kernels)", ImplKind::GPU,
       {"block", "pinned", "transfer_every"}, [] { return std::unique_ptr<Simulator>(new GpuResident()); }},
      {"gpu_coalesced", "Coalesced memory access: planar SoA, warp-aligned blocks, __ldg, optional halo_pad",
       ImplKind::GPU, {"block", "halo_pad", "ldg"}, [] { return std::unique_ptr<Simulator>(new GpuCoalesced()); }},
      {"gpu_all", "All optimizations combined: VRAM resident + planar SoA + FP16/FP32 + cuFFT or tiled+zeroskip",
       ImplKind::GPU, {"block", "conv", "prec", "pinned"},
       [] { return std::unique_ptr<Simulator>(new GpuAll()); }},
      {"gpu_fft", "cuFFT circular convolution: R2C x3, real-spectrum multiply, batched C2R into U planes",
       ImplKind::GPU, {"block", "fft_prec", "input", "inv_batch"},
       [] { return std::unique_ptr<Simulator>(new GpuFft()); }},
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
