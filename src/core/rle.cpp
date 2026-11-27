#include "core/rle.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace lenia {

int rle_token_value(const std::string& t) {
  if (t.size() == 1) {
    char c = t[0];
    if (c == '.' || c == 'b') return 0;
    if (c == 'o') return 255;
    if (c >= 'A' && c <= 'X') return c - 'A' + 1;
    return -1;
  }
  if (t.size() == 2) {
    char p = t[0], c = t[1];
    if (p < 'p' || p > 'y' || c < 'A' || c > 'X') return -1;
    int v = (p - 'p') * 24 + (c - 'A' + 25);
    return v <= 255 ? v : -1;
  }
  return -1;
}

CellPattern decode_rle(const std::string& rle) {
  std::vector<std::vector<float>> rows;
  std::vector<float> row;
  std::string count;
  char prefix = 0;
  bool ended = false;

  auto take_count = [&count]() -> int {
    int n = count.empty() ? 1 : std::stoi(count);
    count.clear();
    return n;
  };
  auto end_row = [&](int n) {
    rows.push_back(row);
    row.clear();
    for (int i = 1; i < n; ++i) rows.emplace_back();  // count-1 empty rows
  };

  for (size_t i = 0; i < rle.size() && !ended; ++i) {
    char ch = rle[i];
    if (std::isspace(static_cast<unsigned char>(ch))) continue;
    if (std::isdigit(static_cast<unsigned char>(ch))) {
      if (prefix) throw std::runtime_error("RLE: digit after prefix at offset " + std::to_string(i));
      count += ch;
      continue;
    }
    if (ch >= 'p' && ch <= 'y') {
      if (prefix) throw std::runtime_error("RLE: double prefix at offset " + std::to_string(i));
      prefix = ch;
      continue;
    }
    if (ch == '$' && !prefix) {
      end_row(take_count());
      continue;
    }
    if (ch == '!' && !prefix) {
      ended = true;
      break;
    }
    std::string tok = prefix ? std::string{prefix, ch} : std::string{ch};
    prefix = 0;
    int v = rle_token_value(tok);
    if (v < 0) throw std::runtime_error("RLE: invalid token '" + tok + "' at offset " + std::to_string(i));
    int n = take_count();
    row.insert(row.end(), static_cast<size_t>(n), static_cast<float>(v / 255.0));
  }
  if (prefix) throw std::runtime_error("RLE: dangling prefix at end");
  // LeniaNDKC.py appends a final row delimiter: the trailing row is always pushed.
  end_row(1);

  CellPattern p;
  p.h = static_cast<int>(rows.size());
  for (const auto& r : rows) p.w = std::max(p.w, static_cast<int>(r.size()));
  if (p.w == 0 || p.h == 0) throw std::runtime_error("RLE: empty pattern");
  p.data.assign(static_cast<size_t>(p.w) * p.h, 0.0f);
  for (int y = 0; y < p.h; ++y)
    std::copy(rows[y].begin(), rows[y].end(), p.data.begin() + static_cast<size_t>(y) * p.w);
  return p;
}

}  // namespace lenia
