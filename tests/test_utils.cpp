// Utilities: knobs + cartesian expansion, experiment schema validation, CSV escaping,
// stats, state I/O round trip, compare.
#include <cstdio>
#include <filesystem>

#include "check.h"
#include "core/state.h"
#include "nlohmann/json.hpp"
#include "util/compare.h"
#include "util/csv.h"
#include "util/experiment.h"
#include "util/knobs.h"
#include "util/state_io.h"
#include "util/stats.h"

using namespace lenia;
using nlohmann::json;

static json base_experiment() {
  return json::parse(R"({
    "name": "t",
    "defaults": { "preset": "presets/aquarium.json", "scenario": {"type": "tiled", "creature": "mix"},
                  "sizes": [128, 256], "steps": 7 },
    "tasks": [
      { "type": "verify", "impls": ["cpu_ref"], "checkpoints": [10, 1, 1] },
      { "type": "bench", "impls": ["all"], "repeats": 2,
        "cpu_limits": { "steps_by_size": {"256": 3}, "max_repeats_large": 1, "large_from": 256 },
        "gpu_limits": { "steps_by_size": {"128": 6, "256": 5} },
        "knobs": { "gpu_naive": { "block": ["16x16", "32x8"] } } },
      { "type": "render", "impl": "cpu_ref", "sizes": [128], "png_at": [0, 7], "gif": {"every": 1} }
    ]})");
}

int main() {
  // Knobs.
  {
    Knobs k = Knobs::parse("block=16x16;tile=32,fast=on");
    CHECK(k.get_str("block", "") == "16x16");
    CHECK(k.get_int("tile", 0) == 32);
    CHECK(k.get_bool("fast", false));
    CHECK(k.get_int("missing", 5) == 5);
    CHECK(k.unused_keys().empty());
    Knobs u = Knobs::parse("a=1;b=2");
    (void)u.get_int("a", 0);
    CHECK(u.unused_keys().size() == 1 && u.unused_keys()[0] == "b");
    CHECK(u.to_string() == "a=1;b=2");
    CHECK_THROWS(Knobs::parse("x=1;y").get_int("x", 0));
    CHECK_THROWS(Knobs::parse("n=abc").get_int("n", 0));
    auto grid = expand_knob_grid({{"block", {"16x16", "32x8"}}, {"tile", {"16", "32", "64"}}});
    CHECK(grid.size() == 6);
    CHECK(grid[0].to_string() == "block=16x16;tile=16");
    CHECK(grid[5].to_string() == "block=32x8;tile=64");
    CHECK(expand_knob_grid({}).size() == 1);
  }

  // Experiment parsing: defaults merge, normalization, cpu limits.
  {
    Experiment e = parse_experiment(base_experiment(), "test");
    CHECK(e.tasks.size() == 3);
    CHECK(e.tasks[0].checkpoints.size() == 2 && e.tasks[0].checkpoints[0] == 1 && e.tasks[0].checkpoints[1] == 10);
    CHECK(e.tasks[1].steps == 7);  // inherited from defaults
    CHECK(e.tasks[1].impls.size() >= 1);
    CHECK(e.tasks[1].cpu_limits.enabled && e.tasks[1].cpu_limits.steps_by_size.at(256) == 3);
    CHECK(e.tasks[2].sizes.size() == 1 && e.tasks[2].gif.every == 1);
    CHECK(e.tasks[1].label == "task1_bench");
    CHECK(e.tasks[1].gpu_limits.enabled && e.tasks[1].gpu_limits.steps_by_size.at(128) == 6);
    CHECK(e.tasks[1].knob_combos("gpu_naive").size() == 2);
    CHECK(e.tasks[1].knob_combos("cpu_ref").size() == 1);
    CHECK(e.all_knob_names() == std::vector<std::string>{"block"});
  }
  // Schema errors are reported before running.
  {
    json j = base_experiment();
    j["tasks"][0]["checkpionts"] = json::array({1});  // typo
    CHECK_THROWS(parse_experiment(j, "test"));
    j = base_experiment();
    j["tasks"][1]["impls"] = json::array({"gpu_warp9"});
    CHECK_THROWS(parse_experiment(j, "test"));
    j = base_experiment();
    j["tasks"][1]["knobs"] = {{"cpu_ref", {{"block", json::array({"16x16"})}}}};  // cpu_ref has no knobs
    CHECK_THROWS(parse_experiment(j, "test"));
    j = base_experiment();
    j["tasks"][1]["knobs"] = {{"gpu_naive", {{"blok", json::array({"16x16"})}}}};  // typo'd knob
    CHECK_THROWS(parse_experiment(j, "test"));
    j = base_experiment();
    j["tasks"][1]["gpu_limits"] = {{"max_steps", 3}};
    CHECK_THROWS(parse_experiment(j, "test"));
    j = base_experiment();
    j["tasks"][2]["png_at"] = json::array({8});  // > steps
    CHECK_THROWS(parse_experiment(j, "test"));
    j = base_experiment();
    j["defaults"]["sizes"] = json::array({32});  // smaller than the 49x49 kernel box
    CHECK_THROWS(parse_experiment(j, "test"));
    j = base_experiment();
    j["tasks"][0]["type"] = "benchmark";
    CHECK_THROWS(parse_experiment(j, "test"));
    j = base_experiment();
    j["extra"] = 1;
    CHECK_THROWS(parse_experiment(j, "test"));
    j = base_experiment();
    j["tasks"][0]["tolerance"] = "loose";
    CHECK_THROWS(parse_experiment(j, "test"));
  }
  // The shipped experiment files must all validate.
  for (const auto& p : std::filesystem::directory_iterator("experiments")) {
    if (p.path().extension() != ".json") continue;
    bool ok = true;
    try {
      load_experiment(p.path().string());
    } catch (const std::exception& e) {
      ok = false;
      std::printf("%s\n", e.what());
    }
    CHECK(ok);
  }

  // CSV escaping and stats.
  CHECK(CsvWriter::escape("plain") == "plain");
  CHECK(CsvWriter::escape("a,b") == "\"a,b\"");
  CHECK(CsvWriter::escape("say \"hi\"") == "\"say \"\"hi\"\"\"");
  CHECK(csv_num(1.5) == "1.5");
  CHECK(csv_num(std::nan("")) == "");
  CHECK_NEAR(stat_median({3, 1, 2}), 2, 0);
  CHECK_NEAR(stat_median({4, 1, 2, 3}), 2.5, 0);
  CHECK_NEAR(stat_mean({1, 2, 3}), 2, 0);
  CHECK_NEAR(stat_stddev({2, 4, 4, 4, 5, 5, 7, 9}), 2.138089935, 1e-9);
  CHECK(stat_stddev({1}) == 0);

  // State I/O round trip and compare.
  {
    HostState s(70, 50);
    for (size_t i = 0; i < s.size(); ++i) s.data[i] = static_cast<float>((i * 37 % 101) / 100.0);
    std::string path = (std::filesystem::temp_directory_path() / "lenia_test_state.bin").string();
    save_state(path, s, 123);
    HostState r;
    CHECK(load_state(path, r) == 123);
    CHECK(r.nx == 70 && r.ny == 50 && r.data == s.data);
    std::filesystem::remove(path);

    CompareResult same = compare_states(r, s);
    CHECK(same.max_abs == 0 && same.passes(0));
    r.at(13, 7, 2) += 0.5f;
    CompareResult d = compare_states(r, s);
    CHECK_NEAR(d.max_abs, 0.5, 1e-6);
    CHECK(d.argmax_x == 13 && d.argmax_y == 7 && d.argmax_c == 2);
    CHECK(!d.passes(1e-4) && d.passes(-1));  // report-only never fails on value
    r.at(0, 0, 0) = std::nanf("");
    CHECK(compare_states(r, s).nan_inf == 1 && !compare_states(r, s).passes(-1));
  }
  return TEST_RESULT();
}
