// CUDA error checking and device-memory guard.
#pragma once
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

// Wrap every CUDA runtime call: CUDA_CHECK(cudaMalloc(&p, n));
#define CUDA_CHECK(expr)                                                                          \
  do {                                                                                            \
    cudaError_t _e = (expr);                                                                      \
    if (_e != cudaSuccess) {                                                                      \
      std::fprintf(stderr, "CUDA error %s (%d) at %s:%d\n  in: %s\n", cudaGetErrorString(_e),     \
                   static_cast<int>(_e), __FILE__, __LINE__, #expr);                              \
      std::abort();                                                                               \
    }                                                                                             \
  } while (0)

// Call right after every kernel launch: kernel<<<g,b>>>(...); CUDA_CHECK_LAST();
#define CUDA_CHECK_LAST() CUDA_CHECK(cudaGetLastError())

namespace lenia {

// Thrown by implementations when a configuration does not fit in device (or host) memory.
// The bench harness turns it into a status=OOM_SKIPPED row and continues the sweep.
struct OutOfDeviceMemory : std::runtime_error {
  explicit OutOfDeviceMemory(const std::string& m) : std::runtime_error(m) {}
};

// Thrown when an implementation cannot run a configuration on this device/toolkit
// (e.g. FP8 on sm_86). The harness writes a status=UNSUPPORTED row.
struct UnsupportedConfig : std::runtime_error {
  explicit UnsupportedConfig(const std::string& m) : std::runtime_error(m) {}
};

// True if `bytes` can be allocated on the current device, leaving `headroom` fraction of
// total memory (default 5%) plus 64 MiB free for the context / other processes.
inline bool fits_on_device(size_t bytes, double headroom = 0.05) {
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
    cudaGetLastError();  // clear sticky-free error state
    return false;
  }
  double reserve = headroom * static_cast<double>(total_b) + 64.0 * 1024 * 1024;
  return static_cast<double>(bytes) + reserve <= static_cast<double>(free_b);
}

// Throws OutOfDeviceMemory with a readable message if `bytes` does not fit.
inline void require_device_memory(size_t bytes, const std::string& what) {
  if (!fits_on_device(bytes)) {
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    throw OutOfDeviceMemory(what + ": needs " + std::to_string(bytes >> 20) + " MiB, device has " +
                            std::to_string(free_b >> 20) + " MiB free of " + std::to_string(total_b >> 20) + " MiB");
  }
}

}  // namespace lenia
