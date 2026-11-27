// Decoder for Chakazul's multi-character Lenia RLE (2D only).
//   '.' or 'b' = 0, 'o' = 255, 'A'..'X' = 1..24, 'pA'..'yO' = 25..255 (prefix p..y),
//   leading digits = repeat count, '$' = end of row (count = extra empty rows), '!' = end.
// Values are byte/255. Ragged rows are right-padded with 0 (as LeniaNDKC.py does).
#pragma once
#include <string>
#include <vector>

namespace lenia {

struct CellPattern {
  int w = 0, h = 0;
  std::vector<float> data;  // row-major [y][x], values in [0,1]
  float at(int x, int y) const { return data[static_cast<size_t>(y) * w + x]; }
};

// Throws std::runtime_error on malformed input.
CellPattern decode_rle(const std::string& rle);

// Value of one RLE token ("." "o" "A" "pA" ...) as an integer 0..255; -1 if invalid.
int rle_token_value(const std::string& token);

}  // namespace lenia
