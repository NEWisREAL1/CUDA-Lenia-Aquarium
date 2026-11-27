#include "impls/gpu_resident/gpu_resident.cuh"

#include <cstring>
#include <stdexcept>
#include <utility>

#include "util/cuda_check.h"
#include "util/nvtx.h"
#include "util/timer.h"

namespace lenia {

GpuResident::~GpuResident() { release_extra(); }

void GpuResident::release_extra() {
  if (h_pinned_) {
    cudaFreeHost(h_pinned_);
    h_pinned_ = nullptr;
  }
  for (cudaEvent_t ev : step_events_) cudaEventDestroy(ev);
  step_events_.clear();
  t_h2d_res_.reset();
  t_d2h_res_.reset();
}

void GpuResident::ensure_step_events(int n) {
  const size_t need = static_cast<size_t>(n) * 3;
  while (step_events_.size() < need) {
    cudaEvent_t ev{};
    CUDA_CHECK(cudaEventCreate(&ev));
    step_events_.push_back(ev);
  }
}

void GpuResident::init_extra(const Knobs& knobs) {
  release_extra();
  pinned_ = knobs.get_bool("pinned", false);
  transfer_every_ = knobs.get_int("transfer_every", 0);
  if (transfer_every_ < 0)
    throw std::runtime_error("gpu_resident: knob 'transfer_every' must be >= 0");

  if (pinned_) {
    CUDA_CHECK(cudaHostAlloc(&h_pinned_, state_bytes(), cudaHostAllocDefault));
  }
  t_h2d_res_.reset(new GpuTimer());
  t_d2h_res_.reset(new GpuTimer());
}

std::string GpuResident::knob_string() const {
  return GpuNaive::knob_string() + ";pinned=" + (pinned_ ? "true" : "false") +
         ";transfer_every=" + std::to_string(transfer_every_);
}

void GpuResident::set_state(const HostState& s) {
  if (s.nx != nx_ || s.ny != ny_) throw std::runtime_error("gpu_resident: set_state size mismatch");
  LENIA_NVTX("resident_set_state");
  const float* src = s.data.data();
  if (pinned_) {
    ScopedWallAccum t(times_.other_ms);
    std::memcpy(h_pinned_, s.data.data(), state_bytes());
    src = h_pinned_;
  }
  t_h2d_res_->start();
  CUDA_CHECK(cudaMemcpy(d_cur_, src, state_bytes(), cudaMemcpyHostToDevice));
  t_h2d_res_->stop();
  times_.h2d_ms += t_h2d_res_->elapsed_ms();
}

void GpuResident::get_state(HostState& s) {
  LENIA_NVTX("resident_get_state");
  if (s.nx != nx_ || s.ny != ny_) s.resize(nx_, ny_);
  float* dst = pinned_ ? h_pinned_ : s.data.data();
  t_d2h_res_->start();
  CUDA_CHECK(cudaMemcpy(dst, d_cur_, state_bytes(), cudaMemcpyDeviceToHost));
  t_d2h_res_->stop();
  times_.d2h_ms += t_d2h_res_->elapsed_ms();
  if (pinned_) {
    ScopedWallAccum t(times_.other_ms);
    std::memcpy(s.data.data(), h_pinned_, state_bytes());
  }
}

void GpuResident::step(int n) {
  if (n <= 0) return;
  ensure_step_events(n);
  float* host_buf = pinned_ ? h_pinned_ : h_state_.data();

  for (int s = 0; s < n; ++s) {
    LENIA_NVTX("gpu_step");
    CUDA_CHECK(cudaEventRecord(step_events_[3 * s + 0], 0));
    {
      LENIA_NVTX("conv");
      conv_stage();
    }
    CUDA_CHECK(cudaEventRecord(step_events_[3 * s + 1], 0));
    {
      LENIA_NVTX("growth");
      growth_update_stage();
    }
    CUDA_CHECK(cudaEventRecord(step_events_[3 * s + 2], 0));
    std::swap(d_cur_, d_next_);

    // Optional periodic round-trip (knob sweep: transfer_every=1 matches gpu_naive cadence).
    // Skip after the final step because get_state() performs the concluding D2H.
    if (transfer_every_ > 0 && (s + 1) % transfer_every_ == 0 && (s + 1) < n) {
      {
        LENIA_NVTX("download");
        t_d2h_res_->start();
        CUDA_CHECK(cudaMemcpy(host_buf, d_cur_, state_bytes(), cudaMemcpyDeviceToHost));
        t_d2h_res_->stop();
        times_.d2h_ms += t_d2h_res_->elapsed_ms();
      }
      {
        LENIA_NVTX("upload");
        t_h2d_res_->start();
        CUDA_CHECK(cudaMemcpy(d_cur_, host_buf, state_bytes(), cudaMemcpyHostToDevice));
        t_h2d_res_->stop();
        times_.h2d_ms += t_h2d_res_->elapsed_ms();
      }
    }
  }

  CUDA_CHECK(cudaDeviceSynchronize());
  for (int s = 0; s < n; ++s) {
    float c_ms = 0.0f, g_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&c_ms, step_events_[3 * s + 0], step_events_[3 * s + 1]));
    CUDA_CHECK(cudaEventElapsedTime(&g_ms, step_events_[3 * s + 1], step_events_[3 * s + 2]));
    times_.conv_ms += c_ms;
    times_.growth_ms += g_ms;
  }
}

}  // namespace lenia
