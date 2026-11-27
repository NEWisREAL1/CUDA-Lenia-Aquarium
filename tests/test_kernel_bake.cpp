// Kernel bake: preset parsing, box radii, normalization, support, symmetry, tap counts.
#include <cmath>

#include "check.h"
#include "core/kernel_bake.h"
#include "core/preset.h"

using namespace lenia;

int main() {
  LeniaModel m = load_preset("presets/aquarium.json");
  CHECK(m.R == 24);
  CHECK(m.T == 1.0);
  CHECK(m.dt() == 1.0);
  CHECK(m.num_kernels() == 15);
  CHECK(m.kernels[2].b.size() == 2);
  CHECK_NEAR(m.kernels[2].b[1], 0.25, 0);
  CHECK_NEAR(m.kernels[9].b[0], 11.0 / 12.0, 1e-15);
  CHECK(m.kernels[9].src == 0 && m.kernels[9].dst == 1);

  CHECK(parse_fraction_list("1,1/4").size() == 2);
  CHECK_THROWS(parse_fraction_list("1,/4"));
  CHECK_THROWS(parse_fraction_list("1/0"));

  BakedModel b = bake_kernels(m);
  CHECK(b.kernels.size() == 15);
  const int expected_rb[15] = {21, 13, 14, 22, 19, 19, 24, 16, 24, 16, 17, 15, 20, 20, 18};
  const int expected_nonzero[15] = {1360, 488, 600, 1076, 1100, 1116, 1788, 748, 1668, 792, 868, 672, 1200, 1200, 916};
  for (int k = 0; k < 15; ++k) {
    const BakedKernel& bk = b.kernels[k];
    CHECK(bk.rb == expected_rb[k]);
    CHECK(bk.side == 2 * bk.rb + 1);
    CHECK(bk.nonzero == expected_nonzero[k]);
    double sum = 0;
    float sumf = 0;
    for (size_t i = 0; i < bk.w.size(); ++i) {
      sum += bk.w[i];
      sumf += bk.wf[i];
      CHECK(bk.w[i] >= 0);
    }
    CHECK_NEAR(sum, 1.0, 1e-12);
    CHECK_NEAR(sumf, 1.0, 1e-5);
    CHECK(bk.at(0, 0) == 0.0);  // core(0) = 0
    const double rR = m.kernels[k].r * m.R;
    for (int dy = -bk.rb; dy <= bk.rb; ++dy) {
      for (int dx = -bk.rb; dx <= bk.rb; ++dx) {
        double w = bk.at(dx, dy);
        if (std::sqrt(double(dx * dx + dy * dy)) >= rR) CHECK(w == 0.0);  // zero outside r*R
        CHECK(w == bk.at(-dx, dy));  // mirror symmetric
        CHECK(w == bk.at(dx, -dy));
        CHECK(w == bk.at(dy, dx));  // transpose symmetric
      }
    }
    // Offsets into the flat GPU buffer.
    CHECK(b.flat_f[b.offsets[k]] == bk.wf[0]);
  }
  CHECK(b.taps_per_cell() == 22383);
  CHECK(b.nonzero_per_cell() == 15592);
  CHECK(b.max_rb() == 24);
  CHECK_NEAR(b.h_sum[0], 0.22 + 0.58 + 0.39 + 0.78 + 0.55, 1e-12);

  // Grid must fit the largest kernel box (49).
  CHECK_THROWS(validate_model_for_grid(m, 48, 48));
  validate_model_for_grid(m, 49, 49);
  return TEST_RESULT();
}
