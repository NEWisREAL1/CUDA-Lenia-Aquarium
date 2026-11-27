// Experiment files (experiments/<name>.json): shared defaults + a list of tasks
// (verify | bench | render). Strict: unknown keys/impls/knobs are errors, reported before
// anything runs. See README "Experiment files" for the schema.
#pragma once
#include <map>
#include <string>
#include <vector>

#include "core/scenario.h"
#include "nlohmann/json.hpp"
#include "util/knobs.h"

namespace lenia {

struct ToleranceSpec {
  enum Mode { Auto, Value, Report } mode = Auto;
  double value = 0;  // Mode::Value
  std::string describe() const;
};

// Per-size caps on steps/repeats, applied to one kind of implementation (bench "cpu_limits"
// for CPU impls, "gpu_limits" for GPU impls) so large sweeps finish in reasonable time.
struct StepLimits {
  bool enabled = false;
  std::map<int, int> steps_by_size;  // size -> max steps (largest key <= size applies)
  int max_repeats_large = 0;         // 0 = no cap
  int large_from = 1024;             // sizes >= this count as "large"
  int max_size = 0;                  // 0 = no limit; larger sizes -> status=SKIPPED_LIMIT
};

struct GifSpec {
  bool enabled = true;
  int every = 2;      // record a frame every N steps (frame 0 always included)
  int max_dim = 512;  // nearest-neighbour downscale limit
  int delay_cs = 4;   // frame delay, 1/100 s
};

// knobs grid per implementation: impl -> knob -> values
using KnobGrid = std::map<std::string, std::map<std::string, std::vector<std::string>>>;

struct Task {
  std::string type;   // verify | bench | render
  int index = 0;      // position in "tasks"
  std::string label;  // "task<i>_<type>"
  std::string preset = "presets/aquarium.json";
  ScenarioSpec scenario;
  std::vector<int> sizes;
  KnobGrid knobs;

  std::vector<std::string> impls;  // verify, bench ("all" expanded)
  std::string impl;                // render

  // verify
  std::string reference = "cpu_ref";
  std::vector<int> checkpoints{1, 10};
  ToleranceSpec tolerance;

  // bench / render
  int steps = 100;
  int warmup_runs = 1;
  int warmup_steps = 10;  // warm-up runs use min(steps, warmup_steps)
  int repeats = 5;
  StepLimits cpu_limits;  // applied to ImplKind::CPU
  StepLimits gpu_limits;  // applied to ImplKind::GPU
  std::string check_against;  // "" = no check

  // render
  GifSpec gif;
  std::vector<int> png_at;
  std::vector<int> dump_at;

  // Knob combinations for one implementation (one empty Knobs if none given).
  std::vector<Knobs> knob_combos(const std::string& impl_id) const;
};

struct Experiment {
  std::string name, description;
  std::string source_path;  // the JSON file as given on the command line
  nlohmann::json raw;       // parsed file (copied into the result dir)
  std::vector<Task> tasks;

  // All knob names used by any task (for fixed CSV columns), sorted.
  std::vector<std::string> all_knob_names() const;
};

// Parse + validate (impl ids, knob names, preset loadable, creature exists, sizes fit kernels).
// Throws std::runtime_error with a "file: tasks[i].key: problem" style message.
Experiment load_experiment(const std::string& path);
Experiment parse_experiment(const nlohmann::json& j, const std::string& path_for_messages);

// Creates <out_override> or results/scratch/<name>_<YYYYmmdd-HHMMSS>/, writes experiment.json
// (verbatim copy) and env.json. Returns the directory path.
std::string prepare_result_dir(const Experiment& e, const std::string& out_override, const nlohmann::json& env);

std::string timestamp_compact();  // YYYYmmdd-HHMMSS (local time)
std::string timestamp_iso();      // YYYY-mm-ddTHH:MM:SS (local time)

}  // namespace lenia
