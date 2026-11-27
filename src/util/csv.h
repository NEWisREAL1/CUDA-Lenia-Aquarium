// Minimal CSV writer: fixed header written once, rows appended and flushed immediately
// (a crashed/aborted sweep still leaves every completed row on disk).
#pragma once
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace lenia {

class CsvWriter {
 public:
  CsvWriter() = default;
  CsvWriter(const std::string& path, const std::vector<std::string>& header) { open(path, header); }
  void open(const std::string& path, const std::vector<std::string>& header);
  bool is_open() const { return f_.is_open(); }
  const std::vector<std::string>& header() const { return header_; }

  // Row as values in header order.
  void write_row(const std::vector<std::string>& values);
  // Row as column -> value; missing columns are left empty; unknown columns throw.
  void write_row(const std::map<std::string, std::string>& row);

  static std::string escape(const std::string& v);

 private:
  std::ofstream f_;
  std::vector<std::string> header_;
};

// Number formatting helpers for CSV cells ("" for NaN).
std::string csv_num(double v, int precision = 6);
std::string csv_int(long long v);

}  // namespace lenia
