#include "impls/gpu_fft/gpu_fft.cuh"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "core/preset.h"
#include "util/cuda_check.h"
#include "util/nvtx.h"

namespace lenia {

namespace {

const char* cufft_error_name(cufftResult r) {
  switch (r) {
    case CUFFT_SUCCESS: return "CUFFT_SUCCESS";
    case CUFFT_INVALID_PLAN: return "CUFFT_INVALID_PLAN";
    case CUFFT_ALLOC_FAILED: return "CUFFT_ALLOC_FAILED";
    case CUFFT_INVALID_TYPE: return "CUFFT_INVALID_TYPE";
    case CUFFT_INVALID_VALUE: return "CUFFT_INVALID_VALUE";
    case CUFFT_INTERNAL_ERROR: return "CUFFT_INTERNAL_ERROR";
    case CUFFT_EXEC_FAILED: return "CUFFT_EXEC_FAILED";
    case CUFFT_SETUP_FAILED: return "CUFFT_SETUP_FAILED";
    case CUFFT_INVALID_SIZE: return "CUFFT_INVALID_SIZE";
    case CUFFT_INVALID_DEVICE: return "CUFFT_INVALID_DEVICE";
    case CUFFT_NO_WORKSPACE: return "CUFFT_NO_WORKSPACE";
    case CUFFT_NOT_IMPLEMENTED: return "CUFFT_NOT_IMPLEMENTED";
    case CUFFT_NOT_SUPPORTED: return "CUFFT_NOT_SUPPORTED";
    default: return "CUFFT_UNKNOWN_ERROR";
  }
}

// Plan creation (init): allocation failures become OutOfDeviceMemory (-> status=OOM_SKIPPED).
void plan_check(cufftResult r, const char* what) {
  if (r == CUFFT_SUCCESS) return;
  const std::string msg = std::string("gpu_fft: ") + what + " failed: " + cufft_error_name(r);
  if (r == CUFFT_ALLOC_FAILED) throw OutOfDeviceMemory(msg);
  throw std::runtime_error(msg);
}

}  // namespace

// Per-step execution: abort like CUDA_CHECK.
#define CUFFT_CHECK(expr)                                                                           \
  do {                                                                                              \
    cufftResult _r = (expr);                                                                        \
    if (_r != CUFFT_SUCCESS) {                                                                      \
      std::fprintf(stderr, "cuFFT error %s (%d) at %s:%d\n  in: %s\n", cufft_error_name(_r),        \
                   static_cast<int>(_r), __FILE__, __LINE__, #expr);                                \
      std::abort();                                                                                 \
    }                                                                                               \
  } while (0)

// ---- device helpers -----------------------------------------------------------------------

struct FftSrcTable {
  int src[kMaxKernels];
};

__device__ __forceinline__ float2 cmul(float2 a, float b) { return make_float2(a.x * b, a.y * b); }
__device__ __forceinline__ double2 cmul(double2 a, double b) { return make_double2(a.x * b, a.y * b); }
__device__ __forceinline__ float2 cmul(float2 a, float2 b) {
  return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
__device__ __forceinline__ double2 cmul(double2 a, double2 b) {
  return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__device__ __forceinline__ void store_spec(float* o, size_t i, double re, double) { o[i] = static_cast<float>(re); }
__device__ __forceinline__ void store_spec(double* o, size_t i, double re, double) { o[i] = re; }
__device__ __forceinline__ void store_spec(float2* o, size_t i, double re, double im) {
  o[i] = make_float2(static_cast<float>(re), static_cast<float>(im));
}
__device__ __forceinline__ void store_spec(double2* o, size_t i, double re, double im) { o[i] = make_double2(re, im); }

__device__ __forceinline__ size_t global_index() {
  return static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

// ---- per-step kernels ---------------------------------------------------------------------

// AoS [cell][3] float -> 3 planes of T (planar input path; T = double widens for fp64).
template <typename T>
__global__ void fft_deinterleave(const float* __restrict__ state, size_t cells, T* __restrict__ planar) {
  const size_t i = global_index();
  if (i >= cells) return;
  planar[i] = static_cast<T>(state[i * kNumChannels + 0]);
  planar[cells + i] = static_cast<T>(state[i * kNumChannels + 1]);
  planar[2 * cells + i] = static_cast<T>(state[i * kNumChannels + 2]);
}

// P[j][i] = S[src(k0+j)][i] * K[k0+j][i] for j < nb. One thread per half-spectrum bin: the three
// source bins are loaded once and reused for every kernel of the chunk.
template <typename C, typename KT>
__global__ void spectral_mul(const C* __restrict__ S, const KT* __restrict__ K, FftSrcTable st, int k0, int nb,
                             size_t nh, C* __restrict__ P) {
  const size_t i = global_index();
  if (i >= nh) return;
  const C s0 = S[i], s1 = S[nh + i], s2 = S[2 * nh + i];
  for (int j = 0; j < nb; ++j) {
    const int k = k0 + j;
    const int src = st.src[k];
    const C s = src == 0 ? s0 : (src == 1 ? s1 : s2);
    P[static_cast<size_t>(j) * nh + i] = cmul(s, K[static_cast<size_t>(k) * nh + i]);
  }
}

// fp64 path: double U scratch -> float d_U_ planes.
__global__ void fft_narrow(const double* __restrict__ in, size_t n, float* __restrict__ out) {
  const size_t i = global_index();
  if (i < n) out[i] = static_cast<float>(in[i]);
}

// ---- init-only kernels --------------------------------------------------------------------

// Embed box weights w[(dy+rb)*side + (dx+rb)] at ((-dy) mod ny, (-dx) mod nx) of a zeroed grid,
// so that a circular CONVOLUTION with the grid equals naive's cross-correlation with w.
__global__ void fft_embed_kernel(const double* __restrict__ w, int rb, int nx, int ny, double* __restrict__ grid) {
  const int side = 2 * rb + 1;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= side * side) return;
  const int dy = t / side - rb, dx = t % side - rb;
  const int y = ((-dy) % ny + ny) % ny;
  const int x = ((-dx) % nx + nx) % nx;
  grid[static_cast<size_t>(y) * nx + x] = w[t];
}

// Scale the double spectrum by 1/(nx*ny), store as KT, and track max |Im| (per-block reduction,
// one atomic per block; positive floats order like their bit patterns).
template <typename KT>
__global__ void fft_store_spectrum(const double2* __restrict__ spec, size_t nh, double scale, KT* __restrict__ out,
                                   unsigned* max_im_bits) {
  extern __shared__ float s_max[];
  const size_t i = global_index();
  float a = 0.0f;
  if (i < nh) {
    const double2 v = spec[i];
    const double re = v.x * scale, im = v.y * scale;
    store_spec(out, i, re, im);
    a = static_cast<float>(fabs(im));
  }
  s_max[threadIdx.x] = a;
  __syncthreads();
  for (unsigned s = 1; s < blockDim.x; s <<= 1) {
    if ((threadIdx.x % (2 * s)) == 0 && threadIdx.x + s < blockDim.x)
      s_max[threadIdx.x] = fmaxf(s_max[threadIdx.x], s_max[threadIdx.x + s]);
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicMax(max_im_bits, __float_as_uint(s_max[0]));
}

// ---- host side ----------------------------------------------------------------------------

namespace {

unsigned blocks_for(size_t n, int threads) {
  const size_t b = (n + static_cast<size_t>(threads) - 1) / static_cast<size_t>(threads);
  if (b > static_cast<size_t>(INT_MAX)) throw std::runtime_error("gpu_fft: launch grid too large");
  return static_cast<unsigned>(b);
}

bool point_symmetric(const BakedKernel& bk) {
  for (int dy = -bk.rb; dy <= bk.rb; ++dy)
    for (int dx = -bk.rb; dx <= bk.rb; ++dx)
      if (bk.at(dx, dy) != bk.at(-dx, -dy)) return false;
  return true;
}

}  // namespace

GpuFft::~GpuFft() { release_extra(); }

void GpuFft::destroy_inv_plans() {
  if (have_inv_) cufftDestroy(plan_inv_);
  if (have_rem_) cufftDestroy(plan_inv_rem_);
  have_inv_ = have_rem_ = false;
  ws_inv_ = 0;
}

void GpuFft::destroy_plans() {
  destroy_inv_plans();
  if (have_fwd_) cufftDestroy(plan_fwd_);
  have_fwd_ = false;
  ws_fwd_ = 0;
  ws_bake_ = 0;
}

size_t GpuFft::bake_plan_workspace() {
  cufftHandle p = 0;
  plan_check(cufftCreate(&p), "cufftCreate(bake size)");
  size_t ws = 0;
  cufftResult r = cufftSetAutoAllocation(p, 0);
  if (r == CUFFT_SUCCESS) r = cufftMakePlan2d(p, ny_, nx_, CUFFT_D2Z, &ws);
  cufftDestroy(p);
  plan_check(r, "cufftMakePlan2d(bake size)");
  return ws;
}

void GpuFft::release_extra() {
  // Destructors must not abort: ignore errors.
  destroy_plans();
  cudaFree(d_work_);
  cudaFree(d_planar_);
  cudaFree(d_S_);
  cudaFree(d_K_);
  cudaFree(d_P_);
  cudaFree(d_Ud_);
  d_work_ = d_planar_ = d_S_ = d_K_ = d_P_ = nullptr;
  d_Ud_ = nullptr;
}

size_t GpuFft::make_fwd_plan() {
  int n[2] = {ny_, nx_};  // cuFFT: slowest dimension first
  int inembed[2] = {ny_, nx_};
  int onembed[2] = {ny_, nx_ / 2 + 1};
  const bool strided = input_ == Input::Strided;
  const int istride = strided ? kNumChannels : 1;
  const int idist = strided ? 1 : static_cast<int>(cells());
  plan_check(cufftCreate(&plan_fwd_), "cufftCreate(forward)");
  have_fwd_ = true;
  plan_check(cufftSetAutoAllocation(plan_fwd_, 0), "cufftSetAutoAllocation(forward)");
  size_t ws = 0;
  plan_check(cufftMakePlanMany(plan_fwd_, 2, n, inembed, istride, idist, onembed, 1, static_cast<int>(nh_),
                               fp64_ ? CUFFT_D2Z : CUFFT_R2C, kNumChannels, &ws),
             "cufftMakePlanMany(forward)");
  plan_check(cufftSetStream(plan_fwd_, 0), "cufftSetStream(forward)");
  ws_fwd_ = ws;
  return ws;
}

size_t GpuFft::make_inv_plans(int b) {
  destroy_inv_plans();
  auto make = [&](cufftHandle& p, bool& have, int batch) -> size_t {
    int n[2] = {ny_, nx_};
    int inembed[2] = {ny_, nx_ / 2 + 1};
    int onembed[2] = {ny_, nx_};
    plan_check(cufftCreate(&p), "cufftCreate(inverse)");
    have = true;
    plan_check(cufftSetAutoAllocation(p, 0), "cufftSetAutoAllocation(inverse)");
    size_t ws = 0;
    plan_check(cufftMakePlanMany(p, 2, n, inembed, 1, static_cast<int>(nh_), onembed, 1, static_cast<int>(cells()),
                                 fp64_ ? CUFFT_Z2D : CUFFT_C2R, batch, &ws),
               "cufftMakePlanMany(inverse)");
    plan_check(cufftSetStream(p, 0), "cufftSetStream(inverse)");
    return ws;
  };
  size_t ws = make(plan_inv_, have_inv_, b);
  const int rem = nk_ % b;
  if (rem != 0) ws = std::max(ws, make(plan_inv_rem_, have_rem_, rem));
  ws_inv_ = ws;
  return ws;
}

size_t GpuFft::buffer_bytes(int b) const {
  const size_t es = fp64_ ? sizeof(double) : sizeof(float);  // real element
  const size_t ce = 2 * es;                                    // complex element
  const size_t nk = static_cast<size_t>(nk_), bb = static_cast<size_t>(b);
  size_t bytes = kNumChannels * nh_ * ce;            // S
  bytes += nk * nh_ * (real_spectra_ ? es : ce);     // kernel spectra
  bytes += bb * nh_ * ce;                            // P
  if (input_ == Input::Planar) bytes += kNumChannels * cells() * es;
  if (fp64_) bytes += bb * cells() * sizeof(double);  // Z2D scratch
  return bytes;
}

size_t GpuFft::extra_device_bytes() const { return buffer_bytes(inv_batch_) + ws_total(); }

void GpuFft::init(const LeniaModel& model, int nx, int ny, const Knobs& knobs) {
  release_extra();
  // cuFFT plans are created (to learn their workspace size) before GpuNaive::init runs its
  // memory check, so do the device / grid checks here first.
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    cudaGetLastError();
    throw UnsupportedConfig("no CUDA device");
  }
  validate_model_for_grid(model, nx, ny);
  nk_ = model.num_kernels();
  if (nk_ < 1) throw std::runtime_error("gpu_fft: model has no kernels");
  if (nk_ > kMaxKernels) throw std::runtime_error("gpu_fft: more than kMaxKernels kernels");

  // ---- knobs ----
  const std::string prec = knobs.get_str("fft_prec", "fp32");
  if (prec == "fp32") fp64_ = false;
  else if (prec == "fp64") fp64_ = true;
  else throw std::runtime_error("gpu_fft: knob fft_prec must be fp32 or fp64, got '" + prec + "'");

  const std::string in = knobs.get_str("input", "auto");
  if (in == "auto") input_ = fp64_ ? Input::Planar : Input::Strided;
  else if (in == "strided") input_ = Input::Strided;
  else if (in == "planar") input_ = Input::Planar;
  else throw std::runtime_error("gpu_fft: knob input must be auto, strided or planar, got '" + in + "'");
  if (fp64_ && input_ == Input::Strided)
    throw UnsupportedConfig("gpu_fft: fft_prec=fp64 requires input=planar (cuFFT D2Z needs double input)");

  const std::string ib = knobs.get_str("inv_batch", "auto");
  if (ib == "auto") {
    batch_auto_ = true;
  } else {
    batch_auto_ = false;
    size_t pos = 0;
    int v = 0;
    try {
      v = std::stoi(ib, &pos);
    } catch (const std::exception&) {
      pos = 0;
    }
    if (pos == 0 || pos != ib.size() || v < 1 || v > nk_)
      throw std::runtime_error("gpu_fft: knob inv_batch must be auto or 1.." + std::to_string(nk_) + ", got '" + ib +
                               "'");
    inv_batch_ = v;
  }

  // ---- geometry, symmetry ----
  nx_ = nx;
  ny_ = ny;
  if (static_cast<size_t>(nx) * ny > static_cast<size_t>(INT_MAX / kNumChannels))
    throw UnsupportedConfig("gpu_fft: grid too large for 32-bit cuFFT plan strides");
  nh_ = static_cast<size_t>(ny) * (nx / 2 + 1);
  const BakedModel bm = bake_kernels(model);  // GpuNaive::init bakes again; this copy only sizes things
  real_spectra_ = true;
  for (int k = 0; k < nk_; ++k) {
    src_[k] = bm.kernels[k].src;
    if (!point_symmetric(bm.kernels[k])) real_spectra_ = false;
  }

  // ---- plans + inverse batch ----
  make_fwd_plan();
  ws_bake_ = bake_plan_workspace();
  const size_t ws_fixed = std::max(ws_fwd_, ws_bake_);
  const size_t base_bytes = 2 * state_bytes() + static_cast<size_t>(nk_) * cells() * sizeof(float) +
                            bm.flat_f.size() * sizeof(float);  // same formula as GpuNaive::init
  if (batch_auto_) {
    int chosen = 1, built = 0;
    for (int b = nk_; b >= 1; --b) {
      if (!fits_on_device(base_bytes + buffer_bytes(b) + ws_fixed)) continue;  // cheap check, no plans
      const size_t ws = make_inv_plans(b);
      built = b;
      if (fits_on_device(base_bytes + buffer_bytes(b) + std::max(ws_fixed, ws))) {
        chosen = b;
        break;
      }
    }
    inv_batch_ = chosen;
    if (built != chosen) make_inv_plans(chosen);  // nothing fits: b=1, GpuNaive::init reports OOM
  } else {
    make_inv_plans(inv_batch_);
  }

  // Base buffers + memory check (now knob-aware through extra_device_bytes()) + init_extra().
  GpuNaive::init(model, nx, ny, knobs);
}

void GpuFft::init_extra(const Knobs& knobs) {
  (void)knobs;  // parsed in init()
  const size_t es = fp64_ ? sizeof(double) : sizeof(float);
  const size_t ce = 2 * es;
  if (input_ == Input::Planar) CUDA_CHECK(cudaMalloc(&d_planar_, kNumChannels * cells() * es));
  CUDA_CHECK(cudaMalloc(&d_S_, kNumChannels * nh_ * ce));
  CUDA_CHECK(cudaMalloc(&d_K_, static_cast<size_t>(nk_) * nh_ * (real_spectra_ ? es : ce)));
  CUDA_CHECK(cudaMalloc(&d_P_, static_cast<size_t>(inv_batch_) * nh_ * ce));
  if (fp64_) CUDA_CHECK(cudaMalloc(&d_Ud_, static_cast<size_t>(inv_batch_) * cells() * sizeof(double)));
  const size_t ws = ws_total();
  if (ws > 0) {
    CUDA_CHECK(cudaMalloc(&d_work_, ws));
    plan_check(cufftSetWorkArea(plan_fwd_, d_work_), "cufftSetWorkArea(forward)");
    plan_check(cufftSetWorkArea(plan_inv_, d_work_), "cufftSetWorkArea(inverse)");
    if (have_rem_) plan_check(cufftSetWorkArea(plan_inv_rem_, d_work_), "cufftSetWorkArea(inverse rem)");
  }
  bake_spectra();
}

// Kernel spectra, once per init (not timed): embed each double kernel in an nx x ny grid, D2Z in
// double, scale by 1/(nx*ny), store as float/double, real or complex.
void GpuFft::bake_spectra() {
  LENIA_NVTX("fft_bake_spectra");
  const int threads = static_cast<int>(block_.x * block_.y);
  const size_t grid_bytes = cells() * sizeof(double);
  const size_t spec_off = (grid_bytes + 255) / 256 * 256;
  const size_t need = spec_off + nh_ * sizeof(cufftDoubleComplex);
  const size_t u_bytes = static_cast<size_t>(nk_) * cells() * sizeof(float);

  // Scratch: d_U_ is overwritten every step, so it can host the bake when big enough.
  void* own_scratch = nullptr;
  void* scratch = d_U_;
  if (need > u_bytes) {
    require_device_memory(need, "gpu_fft (spectra bake)");
    CUDA_CHECK(cudaMalloc(&own_scratch, need));
    scratch = own_scratch;
  }
  double* d_grid = static_cast<double*>(scratch);
  cufftDoubleComplex* d_spec = reinterpret_cast<cufftDoubleComplex*>(static_cast<char*>(scratch) + spec_off);

  cufftHandle plan = 0;
  plan_check(cufftCreate(&plan), "cufftCreate(bake)");
  void* own_ws = nullptr;
  double* d_w = nullptr;
  unsigned* d_im = nullptr;
  try {
    plan_check(cufftSetAutoAllocation(plan, 0), "cufftSetAutoAllocation(bake)");
    size_t ws = 0;
    plan_check(cufftMakePlan2d(plan, ny_, nx_, CUFFT_D2Z, &ws), "cufftMakePlan2d(bake)");
    plan_check(cufftSetStream(plan, 0), "cufftSetStream(bake)");
    if (ws > 0) {
      void* area = d_work_;
      if (ws > ws_total()) {  // not expected: ws_bake_ was sized in init()
        require_device_memory(ws, "gpu_fft (spectra bake workspace)");
        CUDA_CHECK(cudaMalloc(&own_ws, ws));
        area = own_ws;
      }
      plan_check(cufftSetWorkArea(plan, area), "cufftSetWorkArea(bake)");
    }

    int max_taps = 0;
    for (const auto& bk : baked_.kernels) max_taps = std::max(max_taps, bk.taps());
    CUDA_CHECK(cudaMalloc(&d_w, static_cast<size_t>(max_taps) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_im, sizeof(unsigned)));
    CUDA_CHECK(cudaMemset(d_im, 0, sizeof(unsigned)));

    const double scale = 1.0 / (static_cast<double>(nx_) * ny_);
    const size_t shmem = static_cast<size_t>(threads) * sizeof(float);
    const unsigned spec_blocks = blocks_for(nh_, threads);
    for (int k = 0; k < nk_; ++k) {
      const BakedKernel& bk = baked_.kernels[k];
      CUDA_CHECK(cudaMemcpy(d_w, bk.w.data(), bk.w.size() * sizeof(double), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemset(d_grid, 0, grid_bytes));
      fft_embed_kernel<<<blocks_for(static_cast<size_t>(bk.taps()), threads), threads>>>(d_w, bk.rb, nx_, ny_, d_grid);
      CUDA_CHECK_LAST();
      plan_check(cufftExecD2Z(plan, d_grid, d_spec), "cufftExecD2Z(bake)");
      const size_t off = static_cast<size_t>(k) * nh_;
      if (real_spectra_ && !fp64_)
        fft_store_spectrum<float><<<spec_blocks, threads, shmem>>>(d_spec, nh_, scale, static_cast<float*>(d_K_) + off, d_im);
      else if (real_spectra_ && fp64_)
        fft_store_spectrum<double><<<spec_blocks, threads, shmem>>>(d_spec, nh_, scale, static_cast<double*>(d_K_) + off, d_im);
      else if (!fp64_)
        fft_store_spectrum<float2><<<spec_blocks, threads, shmem>>>(d_spec, nh_, scale, static_cast<float2*>(d_K_) + off, d_im);
      else
        fft_store_spectrum<double2><<<spec_blocks, threads, shmem>>>(d_spec, nh_, scale, static_cast<double2*>(d_K_) + off, d_im);
      CUDA_CHECK_LAST();
    }
    unsigned im_bits = 0;
    CUDA_CHECK(cudaMemcpy(&im_bits, d_im, sizeof(unsigned), cudaMemcpyDeviceToHost));  // synchronizes
    float max_im = 0.0f;
    static_assert(sizeof(float) == sizeof(unsigned), "float/unsigned size");
    std::memcpy(&max_im, &im_bits, sizeof(float));
    if (real_spectra_ && !(max_im < 1e-12f))
      throw std::runtime_error("gpu_fft: symmetric kernel has non-real spectrum (max |Im| = " + std::to_string(max_im) +
                               ")");
  } catch (...) {
    cufftDestroy(plan);
    cudaFree(own_ws);
    cudaFree(own_scratch);
    cudaFree(d_w);
    cudaFree(d_im);
    throw;
  }
  cufftDestroy(plan);
  cudaFree(own_ws);
  cudaFree(own_scratch);
  cudaFree(d_w);
  cudaFree(d_im);
}

std::string GpuFft::knob_string() const {
  return GpuNaive::knob_string() + ";fft_prec=" + (fp64_ ? "fp64" : "fp32") +
         ";input=" + (input_ == Input::Strided ? "strided" : "planar") + ";inv_batch=" + std::to_string(inv_batch_);
}

void GpuFft::conv_stage() {
  if (fp64_) conv_fp64();
  else conv_fp32();
}

void GpuFft::conv_fp32() {
  const int threads = static_cast<int>(block_.x * block_.y);
  FftSrcTable st{};
  for (int k = 0; k < nk_; ++k) st.src[k] = src_[k];

  cufftReal* in = d_cur_;
  if (input_ == Input::Planar) {
    LENIA_NVTX("fft_pack");
    fft_deinterleave<float><<<blocks_for(cells(), threads), threads>>>(d_cur_, cells(), static_cast<float*>(d_planar_));
    CUDA_CHECK_LAST();
    in = static_cast<cufftReal*>(d_planar_);
  }
  {
    LENIA_NVTX("fft_fwd");
    CUFFT_CHECK(cufftExecR2C(plan_fwd_, in, static_cast<cufftComplex*>(d_S_)));
  }
  const unsigned mul_blocks = blocks_for(nh_, threads);
  for (int k0 = 0; k0 < nk_; k0 += inv_batch_) {
    const int nb = std::min(inv_batch_, nk_ - k0);
    {
      LENIA_NVTX("spectral_mul");
      if (real_spectra_)
        spectral_mul<float2, float><<<mul_blocks, threads>>>(static_cast<const float2*>(d_S_),
                                                             static_cast<const float*>(d_K_), st, k0, nb, nh_,
                                                             static_cast<float2*>(d_P_));
      else
        spectral_mul<float2, float2><<<mul_blocks, threads>>>(static_cast<const float2*>(d_S_),
                                                              static_cast<const float2*>(d_K_), st, k0, nb, nh_,
                                                              static_cast<float2*>(d_P_));
      CUDA_CHECK_LAST();
    }
    {
      LENIA_NVTX("fft_inv");
      CUFFT_CHECK(cufftExecC2R(nb == inv_batch_ ? plan_inv_ : plan_inv_rem_, static_cast<cufftComplex*>(d_P_),
                               d_U_ + static_cast<size_t>(k0) * cells()));
    }
  }
}

void GpuFft::conv_fp64() {
  const int threads = static_cast<int>(block_.x * block_.y);
  FftSrcTable st{};
  for (int k = 0; k < nk_; ++k) st.src[k] = src_[k];

  {
    LENIA_NVTX("fft_pack");
    fft_deinterleave<double><<<blocks_for(cells(), threads), threads>>>(d_cur_, cells(), static_cast<double*>(d_planar_));
    CUDA_CHECK_LAST();
  }
  {
    LENIA_NVTX("fft_fwd");
    CUFFT_CHECK(cufftExecD2Z(plan_fwd_, static_cast<cufftDoubleReal*>(d_planar_), static_cast<cufftDoubleComplex*>(d_S_)));
  }
  const unsigned mul_blocks = blocks_for(nh_, threads);
  for (int k0 = 0; k0 < nk_; k0 += inv_batch_) {
    const int nb = std::min(inv_batch_, nk_ - k0);
    {
      LENIA_NVTX("spectral_mul");
      if (real_spectra_)
        spectral_mul<double2, double><<<mul_blocks, threads>>>(static_cast<const double2*>(d_S_),
                                                               static_cast<const double*>(d_K_), st, k0, nb, nh_,
                                                               static_cast<double2*>(d_P_));
      else
        spectral_mul<double2, double2><<<mul_blocks, threads>>>(static_cast<const double2*>(d_S_),
                                                                static_cast<const double2*>(d_K_), st, k0, nb, nh_,
                                                                static_cast<double2*>(d_P_));
      CUDA_CHECK_LAST();
    }
    {
      LENIA_NVTX("fft_inv");
      CUFFT_CHECK(cufftExecZ2D(nb == inv_batch_ ? plan_inv_ : plan_inv_rem_, static_cast<cufftDoubleComplex*>(d_P_),
                               d_Ud_));
    }
    {
      LENIA_NVTX("fft_narrow");
      const size_t n = static_cast<size_t>(nb) * cells();
      fft_narrow<<<blocks_for(n, threads), threads>>>(d_Ud_, n, d_U_ + static_cast<size_t>(k0) * cells());
      CUDA_CHECK_LAST();
    }
  }
}

}  // namespace lenia
