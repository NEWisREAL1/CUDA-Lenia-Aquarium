// Task runners for `lenia run <experiment.json>`.
#pragma once
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/model.h"
#include "core/state.h"
#include "sim/registry.h"
#include "util/csv.h"
#include "util/device_info.h"
#include "util/experiment.h"

namespace lenia {

struct RunContext {
  const Experiment* exp = nullptr;
  std::string out_dir;
  DeviceInfo dev;
  HostInfo host;
  std::vector<std::string> knob_cols;  // all knob names across tasks (CSV columns knob_<name>)
  CsvWriter bench_csv, verify_csv, render_csv;
  std::map<std::string, LeniaModel> presets;
  int failures = 0;  // verify failures + run errors -> non-zero exit code

  const LeniaModel& model(const std::string& preset_path);
  std::string path(const std::string& file) const;  // out_dir/file
};

// Creates + inits an implementation; warns about knobs it did not read.
// Exceptions (OutOfDeviceMemory, UnsupportedConfig, std::bad_alloc, ...) propagate.
std::unique_ptr<Simulator> make_simulator(const std::string& impl, const LeniaModel& m, int nx, int ny,
                                          const Knobs& knobs);

// Maps an exception from init/run to a CSV status string.
std::string status_from_exception(const std::exception& e);

void run_verify_task(RunContext& ctx, const Task& t);
void run_bench_task(RunContext& ctx, const Task& t);
void run_render_task(RunContext& ctx, const Task& t);

// Columns shared by all CSVs (identity of the run).
std::vector<std::string> identity_columns(const RunContext& ctx);
void fill_identity(const RunContext& ctx, const Task& t, std::map<std::string, std::string>& row);
void fill_knobs(const RunContext& ctx, const Knobs& k, const std::string& effective, std::map<std::string, std::string>& row);

}  // namespace lenia
