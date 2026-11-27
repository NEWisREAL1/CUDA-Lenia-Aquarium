// gpu_fft: every valid knob combination vs gpu_naive (test_conformance only runs defaults).
//   1. U planes (the conv stage alone) vs gpu_naive on random soup states, square / non-square /
//      odd-width grids (catches nx/ny transposition, R2C half-spectrum and stride mistakes)
//   2. delta function: a single 1.0 cell gives U_k = the baked kernel around it (correlation sign)
//   3. one full step vs gpu_naive on the conformance scenario
//   4. knob validation (fp64+strided -> UnsupportedConfig, malformed values -> error) and
//      knob_string() reporting the resolved values
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "check.h"
#include "core/preset.h"
#include "core/scenario.h"
#include "impls/gpu_fft/gpu_fft.cuh"
#include "impls/gpu_naive/gpu_naive.cuh"
#include "util/compare.h"
#include "util/cuda_check.h"

using namespace lenia;

namespace {

// Runs exactly one upload + conv stage and returns all U planes (k-major, [k][y][x]).
template <typename Base>
struct ConvProbe : Base {
  std::vector<float> conv(const HostState& s) {
    this->set_state(s);
    this->upload_state();
    this->conv_stage();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> U(this->baked_.kernels.size() * this->cells());
    CUDA_CHECK(cudaMemcpy(U.data(), this->d_U_, U.size() * sizeof(float), cudaMemcpyDeviceToHost));
    return U;
  }
};

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  double m = 0;
  for (size_t i = 0; i < a.size(); ++i) m = std::fmax(m, std::fabs(static_cast<double>(a[i]) - b[i]));
  return m;
}

struct Config {
  const char* knobs;
  bool fp64;
};

const Config kConfigs[] = {
    {"", false},  // defaults
    {"input=strided;inv_batch=15", false},
    {"input=strided;inv_batch=4", false},
    {"input=strided;inv_batch=1", false},
    {"input=planar;inv_batch=15", false},
    {"input=planar;inv_batch=4", false},
    {"fft_prec=fp64", true},
    {"fft_prec=fp64;input=planar;inv_batch=15", true},
    {"fft_prec=fp64;input=planar;inv_batch=4", true},
    {"fft_prec=fp64;input=planar;inv_batch=1", true},
};

}  // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    cudaGetLastError();
    std::printf("no CUDA device: skipping test_gpu_fft\n");
    return 0;
  }
  const LeniaModel m = load_preset("presets/aquarium.json");

  // ---- 1. U planes vs gpu_naive ------------------------------------------------------------
  const int sizes[][2] = {{128, 128}, {192, 128}, {129, 100}};
  for (const auto& sz : sizes) {
    const int nx = sz[0], ny = sz[1];
    const HostState soup = make_initial_state(parse_scenario_string("soup:3,density=0.5,region=1"), m, nx, ny);
    ConvProbe<GpuNaive> naive;
    naive.init(m, nx, ny, Knobs());
    const std::vector<float> ref = naive.conv(soup);
    for (const Config& c : kConfigs) {
      ConvProbe<GpuFft> fft;
      fft.init(m, nx, ny, Knobs::parse(c.knobs));
      const double d = max_abs_diff(fft.conv(soup), ref);
      const double tol = 1e-5;
      std::printf("U  %3dx%-3d %-42s %-48s max_abs=%.3e %s\n", nx, ny, c.knobs[0] ? c.knobs : "(defaults)",
                  fft.knob_string().c_str(), d, d <= tol ? "PASS" : "FAIL");
      CHECK(d <= tol);
    }
  }

  // ---- 2. delta function -------------------------------------------------------------------
  {
    const int nx = 192, ny = 128;
    const int px[kNumChannels] = {5, 100, 191}, py[kNumChannels] = {7, 64, 127};  // near edges -> wrap
    HostState delta(nx, ny);
    for (int c = 0; c < kNumChannels; ++c) delta.at(px[c], py[c], c) = 1.0f;
    const BakedModel bm = bake_kernels(m);
    // Expected U_k[y][x] = w_k[dy][dx] with (dy,dx) = signed (p - (y,x)) mod (ny,nx), else 0.
    std::vector<float> expect(bm.kernels.size() * static_cast<size_t>(nx) * ny, 0.0f);
    for (size_t k = 0; k < bm.kernels.size(); ++k) {
      const BakedKernel& bk = bm.kernels[k];
      for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx; ++x) {
          int dy = HostState::wrap(py[bk.src] - y, ny), dx = HostState::wrap(px[bk.src] - x, nx);
          if (dy > ny / 2) dy -= ny;
          if (dx > nx / 2) dx -= nx;
          if (std::abs(dy) <= bk.rb && std::abs(dx) <= bk.rb)
            expect[(k * ny + y) * nx + x] = static_cast<float>(bk.at(dx, dy));
        }
    }
    for (const Config& c : kConfigs) {
      ConvProbe<GpuFft> fft;
      fft.init(m, nx, ny, Knobs::parse(c.knobs));
      const double d = max_abs_diff(fft.conv(delta), expect);
      const double tol = c.fp64 ? 1e-8 : 1e-6;
      std::printf("dl %3dx%-3d %-42s max_abs=%.3e %s\n", nx, ny, c.knobs[0] ? c.knobs : "(defaults)", d,
                  d <= tol ? "PASS" : "FAIL");
      CHECK(d <= tol);
    }
  }

  // ---- 3. one full step vs gpu_naive ---------------------------------------------------------
  {
    const int n = 128;
    const HostState init = make_initial_state(parse_scenario_string("tiled:mix,spacing=128"), m, n, n);
    GpuNaive naive;
    naive.init(m, n, n, Knobs());
    naive.set_state(init);
    naive.step(1);
    HostState ref;
    naive.get_state(ref);
    for (const Config& c : kConfigs) {
      GpuFft fft;
      fft.init(m, n, n, Knobs::parse(c.knobs));
      fft.set_state(init);
      fft.step(1);
      HostState got;
      fft.get_state(got);
      const CompareResult r = compare_states(got, ref);
      std::printf("st %3dx%-3d %-42s %s %s\n", n, n, c.knobs[0] ? c.knobs : "(defaults)", r.summary().c_str(),
                  r.passes(1e-5) ? "PASS" : "FAIL");
      CHECK(r.passes(1e-5));
    }
  }

  // ---- 4. knobs ----------------------------------------------------------------------------
  {
    bool unsupported = false;
    try {
      GpuFft fft;
      fft.init(m, 128, 128, Knobs::parse("fft_prec=fp64;input=strided"));
    } catch (const UnsupportedConfig&) {
      unsupported = true;
    }
    CHECK(unsupported);
    for (const char* bad : {"inv_batch=0", "inv_batch=16", "inv_batch=abc", "inv_batch=4x", "fft_prec=fp16",
                            "input=soa"}) {
      GpuFft fft;
      CHECK_THROWS(fft.init(m, 128, 128, Knobs::parse(bad)));
    }
    GpuFft a;
    a.init(m, 128, 128, Knobs());
    std::printf("default knob_string: %s\n", a.knob_string().c_str());
    CHECK(a.knob_string() == "block=16x16;fft_prec=fp32;input=strided;inv_batch=15");  // 128^2 fits anywhere
    GpuFft b;
    b.init(m, 128, 128, Knobs::parse("fft_prec=fp64"));
    CHECK(b.knob_string() == "block=16x16;fft_prec=fp64;input=planar;inv_batch=15");
    GpuFft c;
    c.init(m, 128, 128, Knobs::parse("inv_batch=4;input=planar"));
    CHECK(c.knob_string() == "block=16x16;fft_prec=fp32;input=planar;inv_batch=4");
  }

  return TEST_RESULT();
}
