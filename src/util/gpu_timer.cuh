// GPU stage timer: RAII cudaEvent pair recorded on a stream.
// Usage (per-stage accumulation into StageTimes):
//   GpuTimer t;  t.start(stream);  kernel<<<...>>>();  t.stop(stream);
//   times.conv_ms += t.elapsed_ms();   // synchronizes on the stop event
#pragma once
#include <cuda_runtime.h>

#include "util/cuda_check.h"

namespace lenia {

class GpuTimer {
 public:
  GpuTimer() {
    CUDA_CHECK(cudaEventCreate(&start_));
    CUDA_CHECK(cudaEventCreate(&stop_));
  }
  ~GpuTimer() {
    cudaEventDestroy(start_);
    cudaEventDestroy(stop_);
  }
  GpuTimer(const GpuTimer&) = delete;
  GpuTimer& operator=(const GpuTimer&) = delete;

  void start(cudaStream_t s = 0) { CUDA_CHECK(cudaEventRecord(start_, s)); }
  void stop(cudaStream_t s = 0) { CUDA_CHECK(cudaEventRecord(stop_, s)); }
  float elapsed_ms() {
    CUDA_CHECK(cudaEventSynchronize(stop_));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
    return ms;
  }

 private:
  cudaEvent_t start_{}, stop_{};
};

}  // namespace lenia
