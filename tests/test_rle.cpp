// RLE decoder: token values, counts, row ends, padding, and the aquarium creatures against
// dimensions/byte sums computed with Chakazul's own rle2cells (LeniaNDKC.py).
#include <cmath>
#include <string>

#include "check.h"
#include "core/preset.h"
#include "core/rle.h"

using namespace lenia;

static long long byte_sum(const CellPattern& p, int* nonzero) {
  long long s = 0;
  *nonzero = 0;
  for (float v : p.data) {
    long long b = std::llround(v * 255.0);
    s += b;
    if (b) ++*nonzero;
  }
  return s;
}

int main() {
  // Token values.
  CHECK(rle_token_value(".") == 0);
  CHECK(rle_token_value("b") == 0);
  CHECK(rle_token_value("o") == 255);
  CHECK(rle_token_value("A") == 1);
  CHECK(rle_token_value("X") == 24);
  CHECK(rle_token_value("pA") == 25);
  CHECK(rle_token_value("pX") == 48);
  CHECK(rle_token_value("qA") == 49);
  CHECK(rle_token_value("yO") == 255);
  CHECK(rle_token_value("yP") == -1);  // 256: out of range
  CHECK(rle_token_value("Z") == -1);

  // Counts, multi-row, ragged padding, trailing row without '$'.
  {
    CellPattern p = decode_rle("2A.$3yO$B!");
    CHECK(p.w == 3 && p.h == 3);
    CHECK_NEAR(p.at(0, 0), 1 / 255.0, 1e-7);
    CHECK_NEAR(p.at(1, 0), 1 / 255.0, 1e-7);
    CHECK(p.at(2, 0) == 0.0f);
    CHECK(p.at(0, 1) == 1.0f && p.at(2, 1) == 1.0f);
    CHECK_NEAR(p.at(0, 2), 2 / 255.0, 1e-7);
    CHECK(p.at(1, 2) == 0.0f && p.at(2, 2) == 0.0f);  // padded
  }
  // "n$" ends the row and adds n-1 empty rows.
  {
    CellPattern p = decode_rle("o3$o!");
    CHECK(p.w == 1 && p.h == 4);
    CHECK(p.at(0, 0) == 1.0f && p.at(0, 1) == 0.0f && p.at(0, 2) == 0.0f && p.at(0, 3) == 1.0f);
  }
  // Two-digit counts and prefixed tokens with counts.
  {
    CellPattern p = decode_rle("12.2pB!");
    CHECK(p.w == 14 && p.h == 1);
    CHECK_NEAR(p.at(12, 0), 26 / 255.0, 1e-7);
  }
  CHECK_THROWS(decode_rle("A?B!"));
  CHECK_THROWS(decode_rle("Ap!"));
  CHECK_THROWS(decode_rle("!"));

  // Aquarium creatures: (h, w, byte sum, nonzero) per channel, from Chakazul's decoder.
  struct Exp { const char* name; int h, w; long long sum[3]; int nz[3]; };
  const Exp exp[] = {
      {"limus", 38, 42, {120714, 89235, 146201}, {720, 492, 825}},
      {"gyrans", 44, 34, {122510, 94408, 138041}, {748, 511, 802}},
      {"lithos", 37, 36, {122176, 80240, 208980}, {497, 318, 831}},
  };
  LeniaModel m = load_preset("presets/aquarium.json");
  CHECK(m.creatures.size() == 3);
  for (const auto& e : exp) {
    CHECK(m.creatures.count(e.name) == 1);
    if (!m.creatures.count(e.name)) continue;
    for (int c = 0; c < 3; ++c) {
      CellPattern p = decode_rle(m.creatures[e.name].cells[c]);
      int nz = 0;
      long long s = byte_sum(p, &nz);
      CHECK(p.h == e.h);
      CHECK(p.w == e.w);
      CHECK(s == e.sum[c]);
      CHECK(nz == e.nz[c]);
    }
  }
  return TEST_RESULT();
}
