#include "util/csv.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace lenia {

void CsvWriter::open(const std::string& path, const std::vector<std::string>& header) {
  f_.open(path, std::ios::out | std::ios::trunc);
  if (!f_) throw std::runtime_error("cannot write CSV '" + path + "'");
  header_ = header;
  write_row(header);
}

std::string CsvWriter::escape(const std::string& v) {
  if (v.find_first_of(",\"\n\r") == std::string::npos) return v;
  std::string out = "\"";
  for (char c : v) {
    if (c == '"') out += '"';
    out += c;
  }
  return out + "\"";
}

void CsvWriter::write_row(const std::vector<std::string>& values) {
  if (values.size() != header_.size()) throw std::runtime_error("CSV row has wrong number of columns");
  for (size_t i = 0; i < values.size(); ++i) {
    if (i) f_ << ',';
    f_ << escape(values[i]);
  }
  f_ << '\n';
  f_.flush();
}

void CsvWriter::write_row(const std::map<std::string, std::string>& row) {
  std::vector<std::string> v(header_.size());
  size_t found = 0;
  for (size_t i = 0; i < header_.size(); ++i) {
    auto it = row.find(header_[i]);
    if (it != row.end()) {
      v[i] = it->second;
      ++found;
    }
  }
  if (found != row.size()) {
    for (const auto& kv : row) {
      bool known = false;
      for (const auto& h : header_) known |= (h == kv.first);
      if (!known) throw std::runtime_error("CSV: unknown column '" + kv.first + "'");
    }
  }
  write_row(v);
}

std::string csv_num(double v, int precision) {
  if (!std::isfinite(v)) return "";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.*g", precision, v);
  return buf;
}

std::string csv_int(long long v) { return std::to_string(v); }

}  // namespace lenia
