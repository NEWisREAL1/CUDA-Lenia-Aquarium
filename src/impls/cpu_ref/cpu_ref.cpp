#include "impls/cpu_ref/cpu_ref.h"

#include <algorithm>
#include <stdexcept>

#include "core/lenia_math.h"
#include "core/preset.h"
#include "util/nvtx.h"
#include "util/timer.h"

namespace lenia {

void CpuRef::init(const LeniaModel& model, int nx, int ny, const Knobs& knobs) {
  (void)knobs;  // no knobs
  validate_model_for_grid(model, nx, ny);
  baked_ = bake_kernels(model);
  nx_ = nx;
  ny_ = ny;
  const size_t cells = static_cast<size_t>(nx) * ny;
  // std::bad_alloc propagates; the harness records it as OOM_SKIPPED.
  A_.assign(cells * kNumChannels, 0.0);
  U_.assign(cells, 0.0);
  P_.assign(cells, 0.0);
  acc_.assign(cells * kNumChannels, 0.0);
  times_ = {};
}

void CpuRef::set_state(const HostState& s) {
  if (s.nx != nx_ || s.ny != ny_) throw std::runtime_error("cpu_ref: set_state size mismatch");
  ScopedWallAccum t(times_.other_ms);
  for (size_t i = 0; i < A_.size(); ++i) A_[i] = static_cast<double>(s.data[i]);
}

void CpuRef::get_state(HostState& s) {
  ScopedWallAccum t(times_.other_ms);
  if (s.nx != nx_ || s.ny != ny_) s.resize(nx_, ny_);
  for (size_t i = 0; i < A_.size(); ++i) s.data[i] = static_cast<float>(A_[i]);
}

// U[y][x] = sum_{dy,dx in [-rb,rb]} w[dy][dx] * A[(y+dy) mod ny][(x+dx) mod nx][src]
//
// Every cell accumulates its taps in the fixed order dy = -rb..rb (outer), dx = -rb..rb (inner),
// starting from 0.0, with a separate multiply and add (no FMA, no reassociation). The loop
// over x is innermost only so the compiler can pipeline/vectorize independent cells; the
// per-cell arithmetic is exactly the naive "for each cell: for dy: for dx: u += w*a".
// The periodic wrap (conditional +-nx) is hoisted into three x-segments per tap.
void CpuRef::conv(const BakedKernel& k) {
  const int nx = nx_, ny = ny_, rb = k.rb, side = k.side;
  const size_t cells = static_cast<size_t>(nx) * ny;
  // Source channel as a contiguous plane (AoS stride-3 -> unit stride).
  double* P = P_.data();
  for (size_t i = 0; i < cells; ++i) P[i] = A_[i * kNumChannels + k.src];
  const double* W = k.w.data();
  double* U = U_.data();
  for (int y = 0; y < ny; ++y) {
    double* Urow = U + static_cast<size_t>(y) * nx;
    for (int x = 0; x < nx; ++x) Urow[x] = 0.0;
    for (int dy = -rb; dy <= rb; ++dy) {
      const double* Prow = P + static_cast<size_t>(wrap_once(y + dy, ny)) * nx;
      const double* Wrow = W + static_cast<size_t>(dy + rb) * side + rb;
      for (int dx = -rb; dx <= rb; ++dx) {
        const double w = Wrow[dx];  // zero taps are NOT skipped
        const int lo = dx < 0 ? -dx : 0;       // x <  lo : x+dx <  0  -> +nx
        const int hi = dx > 0 ? nx - dx : nx;  // x >= hi : x+dx >= nx -> -nx
        const double* Pl = Prow + dx + nx;
        const double* Pm = Prow + dx;
        const double* Ph = Prow + dx - nx;
        for (int x = 0; x < lo; ++x) Urow[x] += w * Pl[x];
        for (int x = lo; x < hi; ++x) Urow[x] += w * Pm[x];
        for (int x = hi; x < nx; ++x) Urow[x] += w * Ph[x];
      }
    }
  }
}

void CpuRef::growth_accumulate(const BakedKernel& k) {
  const double coef = baked_.dt * k.h;  // same operation order as LeniaNDKC.py: dt*h*G
  const size_t cells = U_.size();
  for (size_t i = 0; i < cells; ++i) acc_[i * kNumChannels + k.dst] += coef * growth_quad4(U_[i], k.m, k.s);
}

void CpuRef::update() {
  const size_t cells = U_.size();
  for (size_t i = 0; i < cells; ++i) {
    for (int c = 0; c < kNumChannels; ++c) {
      const size_t j = i * kNumChannels + c;
      // LeniaNDKC.py: A_new = A + D/Dn if Dn > 0 else A; then clip to [0,1].
      A_[j] = clip01(baked_.h_sum[c] > 0 ? A_[j] + acc_[j] / baked_.h_sum[c] : A_[j]);
      acc_[j] = 0.0;
    }
  }
}

void CpuRef::step(int n) {
  for (int s = 0; s < n; ++s) {
    LENIA_NVTX("cpu_step");
    for (const BakedKernel& k : baked_.kernels) {
      {
        LENIA_NVTX("cpu_conv");
        ScopedWallAccum t(times_.conv_ms);
        conv(k);
      }
      {
        LENIA_NVTX("cpu_growth");
        ScopedWallAccum t(times_.growth_ms);
        growth_accumulate(k);
      }
    }
    LENIA_NVTX("cpu_update");
    ScopedWallAccum t(times_.growth_ms);
    update();
  }
}

}  // namespace lenia
