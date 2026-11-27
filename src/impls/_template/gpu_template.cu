#include "impls/_template/gpu_template.cuh"

#include "core/lenia_math.h"
#include "util/cuda_check.h"

namespace lenia {

// Replace with your kernel. Contract of conv_stage: for every kernel k,
//   d_U_[k*cells + y*nx + x] = sum_{dy,dx} w_k[dy][dx] * A[(y+dy) mod ny][(x+dx) mod nx][src_k]
// with A = d_cur_ (float AoS [y][x][3]) and w_k = d_weights_ + baked_.offsets[k] ((2rb+1)^2, row-major).
__global__ void conv_template(const float* state, int src, const float* w, int rb, int nx, int ny, float* U) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= nx || y >= ny) return;
  const int side = 2 * rb + 1;
  float u = 0.0f;
  for (int dy = -rb; dy <= rb; ++dy) {
    const int yy = wrap_once(y + dy, ny);
    for (int dx = -rb; dx <= rb; ++dx) {
      const int xx = wrap_once(x + dx, nx);
      u += w[(dy + rb) * side + (dx + rb)] * state[(static_cast<size_t>(yy) * nx + xx) * kNumChannels + src];
    }
  }
  U[static_cast<size_t>(y) * nx + x] = u;
}

void GpuTemplate::init_extra(const Knobs& knobs) {
  my_knob_ = knobs.get_int("my_knob", 1);  // every knob you read must be listed in the registry
  // Allocate extra device buffers here (CUDA_CHECK(cudaMalloc(...))) and free them in a destructor.
}

size_t GpuTemplate::extra_device_bytes() const { return 0; }

std::string GpuTemplate::knob_string() const {
  return GpuNaive::knob_string() + ";my_knob=" + std::to_string(my_knob_);
}

void GpuTemplate::conv_stage() {
  for (size_t k = 0; k < baked_.kernels.size(); ++k) {
    const BakedKernel& bk = baked_.kernels[k];
    conv_template<<<grid_, block_>>>(d_cur_, bk.src, d_weights_ + baked_.offsets[k], bk.rb, nx_, ny_,
                                     d_U_ + k * cells());
    CUDA_CHECK_LAST();
  }
}

}  // namespace lenia
