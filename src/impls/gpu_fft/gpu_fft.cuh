// gpu_fft: convolution by cuFFT (periodic/circular convolution in the frequency domain).
//
// gpu_naive's conv is already a periodic cross-correlation (wrap_once), so over the full nx x ny
// grid an FFT circular convolution computes the same U_k up to rounding:
//
//   U_k = IFFT( FFT(A_src(k)) * Khat_k ),   Khat_k = FFT(w_k embedded at ((-dy) mod ny, (-dx) mod nx)) / (nx*ny)
//
// Per step (3 source channels, K kernels):
//   [pack]        planar/fp64 only: AoS d_cur_ -> 3 planes (float or double)
//   fft_fwd       1 batched R2C (D2Z) of the 3 channels           -> S   (3 x H complex)
//   spectral_mul  P_j = S_src(k) * Khat_k, chunk of inv_batch kernels -> P (b x H complex)
//   fft_inv       1 batched C2R (Z2D) per chunk straight into d_U_ planes (fp64: via scratch + narrow)
// with H = ny*(nx/2+1). growth_update, host-owned AoS state, per-step H2D/D2H, stage timing and
// NVTX are inherited from GpuNaive, so the comparison isolates the convolution change.
//
// Kernel spectra are computed once at init on the GPU in double (D2Z) and cast. The baked kernels
// are point-symmetric (w(-d) == w(d) bit-exactly), so Khat is real: init checks that and stores
// only the real part (half the memory, complex x real multiply); otherwise full complex spectra.
//
// Knobs:
//   block     = "<bx>x<by>" (default 16x16; inherited, threads/block for the helper kernels too)
//   fft_prec  = fp32 (default) | fp64        per-step FFT precision (state/U/growth stay FP32)
//   input     = auto (default) | strided | planar
//               strided: AoS d_cur_ fed to cuFFT directly (istride=3, idist=1, no extra kernel)
//               planar : deinterleave kernel first; auto = strided for fp32, planar for fp64
//               fp64 + strided -> UnsupportedConfig (D2Z needs double input)
//   inv_batch = auto (default) | 1..K       inverse FFTs per cufftExec; auto = largest that fits
//               device memory; explicit values are strict (OOM_SKIPPED if they do not fit)
// knob_string() reports the effective (resolved) values. See docs/gpu_fft.md.
#pragma once
#include <cufft.h>

#include <algorithm>
#include <string>

#include "impls/gpu_naive/gpu_naive.cuh"

namespace lenia {

class GpuFft : public GpuNaive {
 public:
  GpuFft() = default;
  ~GpuFft() override;

  void init(const LeniaModel& model, int nx, int ny, const Knobs& knobs) override;
  std::string knob_string() const override;

 protected:
  void init_extra(const Knobs& knobs) override;
  size_t extra_device_bytes() const override;
  void conv_stage() override;

 private:
  enum class Input { Strided, Planar };

  void release_extra();
  void destroy_plans();
  void destroy_inv_plans();
  size_t make_fwd_plan();          // returns its workspace bytes
  size_t make_inv_plans(int b);    // batch b (+ remainder K % b); returns max workspace bytes
  size_t bake_plan_workspace();    // workspace of the init-only D2Z spectra plan (plan not kept)
  size_t ws_total() const { return std::max(std::max(ws_fwd_, ws_inv_), ws_bake_); }
  size_t buffer_bytes(int b) const;  // device buffers beyond the naive base, excluding workspace
  void bake_spectra();
  void conv_fp32();
  void conv_fp64();

  // Resolved knobs / geometry.
  bool fp64_ = false;
  Input input_ = Input::Strided;
  bool batch_auto_ = true;
  int inv_batch_ = 1;
  bool real_spectra_ = true;
  int nk_ = 0;
  size_t nh_ = 0;  // ny * (nx/2 + 1) half-spectrum bins
  int src_[kMaxKernels] = {};

  // cuFFT plans (workspace shared, allocated by us).
  cufftHandle plan_fwd_ = 0, plan_inv_ = 0, plan_inv_rem_ = 0;
  bool have_fwd_ = false, have_inv_ = false, have_rem_ = false;
  // One shared work area sized for every plan, including the init-only bake plan, so the memory
  // check in init() covers the peak (bake) and not just the steady state.
  size_t ws_fwd_ = 0, ws_inv_ = 0, ws_bake_ = 0;
  void* d_work_ = nullptr;

  // Device buffers.
  void* d_planar_ = nullptr;  // 3 planes of cells (float or double), planar/fp64 only
  void* d_S_ = nullptr;       // 3 x nh complex source spectra
  void* d_K_ = nullptr;       // nk x nh kernel spectra (real or complex, float or double)
  void* d_P_ = nullptr;       // inv_batch x nh complex products
  double* d_Ud_ = nullptr;    // fp64 only: inv_batch x cells Z2D output before narrowing
};

}  // namespace lenia
