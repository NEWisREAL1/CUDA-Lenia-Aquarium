#include <filesystem>
#include <new>

#include "app/tasks.h"
#include "core/preset.h"
#include "util/csv.h"
#include "util/cuda_check.h"
#include "util/log.h"

namespace lenia {

const LeniaModel& RunContext::model(const std::string& preset_path) {
  auto it = presets.find(preset_path);
  if (it == presets.end()) it = presets.emplace(preset_path, load_preset(preset_path)).first;
  return it->second;
}

std::string RunContext::path(const std::string& file) const {
  return (std::filesystem::path(out_dir) / file).string();
}

std::unique_ptr<Simulator> make_simulator(const std::string& impl, const LeniaModel& m, int nx, int ny,
                                          const Knobs& knobs) {
  auto sim = create_impl(impl);
  sim->init(m, nx, ny, knobs);
  for (const auto& k : knobs.unused_keys())
    log_warn("impl '%s' did not read knob '%s' (typo or unsupported?)\n", impl.c_str(), k.c_str());
  return sim;
}

std::string status_from_exception(const std::exception& e) {
  if (dynamic_cast<const OutOfDeviceMemory*>(&e) || dynamic_cast<const std::bad_alloc*>(&e)) return "OOM_SKIPPED";
  if (dynamic_cast<const UnsupportedConfig*>(&e)) return "UNSUPPORTED";
  return "ERROR";
}

std::vector<std::string> identity_columns(const RunContext& ctx) {
  std::vector<std::string> cols = {"timestamp", "experiment", "task",   "git_hash",     "build_type",
                                   "device",    "cc",         "device_mem_gb", "impl"};
  for (const auto& k : ctx.knob_cols) cols.push_back("knob_" + k);
  cols.push_back("knobs");
  cols.push_back("precision");
  cols.push_back("scenario");
  return cols;
}

void fill_identity(const RunContext& ctx, const Task& t, std::map<std::string, std::string>& row) {
  row["timestamp"] = timestamp_iso();
  row["experiment"] = ctx.exp->name;
  row["task"] = t.label;
  row["git_hash"] = git_hash();
  row["build_type"] = build_type();
  row["device"] = device_label(ctx.dev);
  row["cc"] = ctx.dev.available ? std::to_string(ctx.dev.cc_major) + "." + std::to_string(ctx.dev.cc_minor) : "";
  row["device_mem_gb"] = ctx.dev.available ? csv_num(ctx.dev.total_mem_gb(), 4) : "";
  row["scenario"] = t.scenario.describe();
}

void fill_knobs(const RunContext& ctx, const Knobs& k, const std::string& effective,
                std::map<std::string, std::string>& row) {
  for (const auto& name : ctx.knob_cols) row["knob_" + name] = k.has(name) ? k.values().at(name) : "";
  row["knobs"] = effective.empty() ? k.to_string() : effective;
}

}  // namespace lenia
