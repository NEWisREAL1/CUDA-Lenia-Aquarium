// Numeric precision of an implementation, default verify tolerances, and device support.
// FP32 tolerance is calibrated by the tolerance-calibration experiment (see README);
// reduced-precision tolerances are owned/calibrated by the precision owner.
#pragma once
#include <string>

namespace lenia {

enum class Precision { FP64, FP32, FP16, BF16, FP8_E4M3, FP8_E5M2, FP4_E2M1 };

inline const char* precision_name(Precision p) {
  switch (p) {
    case Precision::FP64: return "fp64";
    case Precision::FP32: return "fp32";
    case Precision::FP16: return "fp16";
    case Precision::BF16: return "bf16";
    case Precision::FP8_E4M3: return "fp8_e4m3";
    case Precision::FP8_E5M2: return "fp8_e5m2";
    case Precision::FP4_E2M1: return "fp4_e2m1";
  }
  return "unknown";
}

// Default max-abs tolerance vs cpu_ref (double) at the official checkpoints (steps 1 and 10).
// A negative value means "report only" (never fails).
inline double default_tolerance(Precision p) {
  switch (p) {
    case Precision::FP64: return 1e-9;
    case Precision::FP32: return 1e-4;  // start value; see tolerance calibration in README
    case Precision::FP16: return 1e-2;
    case Precision::BF16: return 5e-2;
    case Precision::FP8_E4M3:
    case Precision::FP8_E5M2:
    case Precision::FP4_E2M1: return -1.0;  // report-only until calibrated
  }
  return -1.0;
}

// Native arithmetic support by compute capability (cc = major*10 + minor) and toolkit.
// Implementations that cannot run report status=UNSUPPORTED instead of failing.
inline bool device_supports(Precision p, int cc) {
  switch (p) {
    case Precision::FP64:
    case Precision::FP32: return true;
    case Precision::FP16: return cc >= 53;
    case Precision::BF16: return cc >= 80;
    case Precision::FP8_E4M3:
    case Precision::FP8_E5M2: return cc >= 89;
    case Precision::FP4_E2M1:
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
      return cc >= 100;
#else
      return false;
#endif
  }
  return false;
}

}  // namespace lenia
