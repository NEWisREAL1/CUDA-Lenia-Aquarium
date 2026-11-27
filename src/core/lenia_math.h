// The single source of Lenia point-wise math, shared by CPU and GPU implementations.
// Every implementation must use these templates so the formulas cannot drift apart.
#pragma once

#if defined(__CUDACC__)
#define LENIA_HD __host__ __device__ __forceinline__
#else
#define LENIA_HD inline
#endif

namespace lenia {

// Kernel core, kn=1 (polynomial / quad4): (4x(1-x))^4, x in [0,1].
template <typename T>
LENIA_HD T kernel_core_quad4(T x) {
  T y = T(4) * x * (T(1) - x);
  T y2 = y * y;
  return y2 * y2;
}

// Growth, gn=1 (polynomial / quad4): 2*max(0, 1-(u-m)^2/(9 s^2))^4 - 1.
template <typename T>
LENIA_HD T growth_quad4(T u, T m, T s) {
  T d = u - m;
  T q = T(1) - (d * d) / (T(9) * s * s);
  if (q < T(0)) q = T(0);
  T q2 = q * q;
  return T(2) * q2 * q2 - T(1);
}

template <typename T>
LENIA_HD T clip01(T v) {
  return v < T(0) ? T(0) : (v > T(1) ? T(1) : v);
}

// Periodic wrap for an offset that is at most one period outside [0, n).
LENIA_HD int wrap_once(int i, int n) {
  return i < 0 ? i + n : (i >= n ? i - n : i);
}

}  // namespace lenia
