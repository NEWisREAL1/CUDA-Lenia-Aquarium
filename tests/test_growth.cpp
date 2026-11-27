// Point-wise math: growth, kernel core, clip, wrap (double and float instantiations).
#include "check.h"
#include "core/lenia_math.h"

using namespace lenia;

int main() {
  // growth_quad4: +1 at u = m, -1 for |u-m| >= 3s, 2*(1-1/9)^4-1 at u = m+s.
  CHECK_NEAR(growth_quad4(0.22, 0.22, 0.0628), 1.0, 0);
  CHECK_NEAR(growth_quad4(0.22 + 3 * 0.0628, 0.22, 0.0628), -1.0, 1e-12);
  CHECK_NEAR(growth_quad4(0.9, 0.22, 0.0628), -1.0, 0);
  CHECK_NEAR(growth_quad4(0.0, 0.22, 0.0628), -1.0, 0);
  const double q = 1.0 - 1.0 / 9.0;
  CHECK_NEAR(growth_quad4(0.3, 0.2, 0.1), 2 * q * q * q * q - 1, 1e-12);
  CHECK_NEAR(growth_quad4(0.1, 0.2, 0.1), growth_quad4(0.3, 0.2, 0.1), 1e-12);  // symmetric
  CHECK_NEAR(growth_quad4(0.3f, 0.2f, 0.1f), 2 * q * q * q * q - 1, 1e-6);

  // kernel_core_quad4: 0 at ends, 1 at 0.5.
  CHECK(kernel_core_quad4(0.0) == 0.0);
  CHECK(kernel_core_quad4(1.0) == 0.0);
  CHECK_NEAR(kernel_core_quad4(0.5), 1.0, 0);
  CHECK_NEAR(kernel_core_quad4(0.25), 0.31640625, 1e-15);  // (4*.25*.75)^4 = .75^4

  CHECK(clip01(-0.5) == 0.0 && clip01(1.5) == 1.0 && clip01(0.25) == 0.25);
  CHECK(wrap_once(-1, 10) == 9 && wrap_once(10, 10) == 0 && wrap_once(3, 10) == 3);
  return TEST_RESULT();
}
