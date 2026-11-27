#include "util/experiment.h"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

#include "core/preset.h"
#include "sim/registry.h"

namespace fs = std::filesystem;

namespace lenia {

using nlohmann::json;

namespace {

const std::set<std::string> kCommonKeys = {"type", "preset", "scenario", "sizes", "knobs", "description"};
const std::map<std::string, std::set<std::string>> kTypeKeys = {
    {"verify", {"impls", "reference", "checkpoints", "tolerance"}},
    {"bench",
     {"impls", "steps", "warmup_runs", "warmup_steps", "repeats", "cpu_limits", "gpu_limits", "check_against"}},
    {"render", {"impl", "steps", "gif", "png_at", "dump_at"}},
};

struct Ctx {
  std::string where;
  [[noreturn]] void fail(const std::string& msg) const { throw std::runtime_error(where + ": " + msg); }
  bool is_root = false;
  Ctx sub(const std::string& k) const { return Ctx{where + (is_root ? ": " : ".") + k, false}; }
};

int get_int(const Ctx& c, const json& v, int min_value) {
  if (!v.is_number_integer()) c.fail("expected an integer, got " + v.dump());
  long long x = v.get<long long>();
  if (x < min_value) c.fail("must be >= " + std::to_string(min_value));
  if (x > 1000000000LL) c.fail("value too large");
  return static_cast<int>(x);
}

std::vector<int> get_int_list(const Ctx& c, const json& v, int min_value) {
  if (v.is_number_integer()) return {get_int(c, v, min_value)};
  if (!v.is_array()) c.fail("expected a list of integers");
  std::vector<int> out;
  for (size_t i = 0; i < v.size(); ++i) out.push_back(get_int(c.sub(std::to_string(i)), v[i], min_value));
  return out;
}

std::string get_str(const Ctx& c, const json& v) {
  if (!v.is_string()) c.fail("expected a string, got " + v.dump());
  return v.get<std::string>();
}

std::string knob_value_string(const Ctx& c, const json& v) {
  if (v.is_string()) return v.get<std::string>();
  if (v.is_boolean()) return v.get<bool>() ? "true" : "false";
  if (v.is_number_integer()) return std::to_string(v.get<long long>());
  if (v.is_number_float()) {
    std::ostringstream os;
    os << v.get<double>();
    return os.str();
  }
  c.fail("knob values must be strings, numbers or booleans");
}

std::vector<std::string> resolve_impls(const Ctx& c, const json& v) {
  std::vector<std::string> ids;
  json arr = v.is_string() ? json::array({v}) : v;
  if (!arr.is_array() || arr.empty()) c.fail("expected a non-empty list of implementation ids");
  for (const auto& e : arr) {
    std::string id = get_str(c, e);
    if (id == "all") {
      for (const auto& i : list_impls()) ids.push_back(i.id);
    } else {
      if (!find_impl(id)) c.fail("unknown implementation '" + id + "' (see `lenia list`)");
      ids.push_back(id);
    }
  }
  std::vector<std::string> uniq;
  for (const auto& id : ids)
    if (std::find(uniq.begin(), uniq.end(), id) == uniq.end()) uniq.push_back(id);
  return uniq;
}

KnobGrid parse_knobs(const Ctx& c, const json& v) {
  if (!v.is_object()) c.fail("expected {\"<impl>\": {\"<knob>\": [values...]}}");
  KnobGrid g;
  for (auto it = v.begin(); it != v.end(); ++it) {
    Ctx ci = c.sub(it.key());
    const ImplInfo* info = find_impl(it.key());
    if (!info) ci.fail("unknown implementation '" + it.key() + "'");
    if (!it->is_object()) ci.fail("expected {\"<knob>\": [values...]}");
    for (auto kt = it->begin(); kt != it->end(); ++kt) {
      Ctx ck = ci.sub(kt.key());
      if (std::find(info->knob_names.begin(), info->knob_names.end(), kt.key()) == info->knob_names.end()) {
        std::string accepted;
        for (const auto& n : info->knob_names) accepted += (accepted.empty() ? "" : ", ") + n;
        ck.fail("unknown knob for '" + it.key() + "' (accepted: " + (accepted.empty() ? "none" : accepted) + ")");
      }
      std::vector<std::string> vals;
      if (kt->is_array()) {
        if (kt->empty()) ck.fail("empty value list");
        for (const auto& e : *kt) vals.push_back(knob_value_string(ck, e));
      } else {
        vals.push_back(knob_value_string(ck, *kt));
      }
      g[it.key()][kt.key()] = vals;
    }
  }
  return g;
}

ToleranceSpec parse_tolerance(const Ctx& c, const json& v) {
  ToleranceSpec t;
  if (v.is_string()) {
    std::string s = v.get<std::string>();
    if (s == "auto") t.mode = ToleranceSpec::Auto;
    else if (s == "report") t.mode = ToleranceSpec::Report;
    else c.fail("expected \"auto\", \"report\" or a number");
  } else if (v.is_number()) {
    t.mode = ToleranceSpec::Value;
    t.value = v.get<double>();
    if (t.value < 0) c.fail("must be >= 0");
  } else {
    c.fail("expected \"auto\", \"report\" or a number");
  }
  return t;
}

StepLimits parse_limits(const Ctx& c, const json& v) {
  if (!v.is_object()) c.fail("expected an object");
  StepLimits l;
  l.enabled = true;
  for (auto it = v.begin(); it != v.end(); ++it) {
    Ctx ck = c.sub(it.key());
    if (it.key() == "steps_by_size") {
      if (!it->is_object()) ck.fail("expected {\"<size>\": <steps>}");
      for (auto st = it->begin(); st != it->end(); ++st) {
        int size = 0;
        try {
          size = std::stoi(st.key());
        } catch (...) {
          ck.fail("size key '" + st.key() + "' is not an integer");
        }
        l.steps_by_size[size] = get_int(ck.sub(st.key()), *st, 1);
      }
    } else if (it.key() == "max_repeats_large") {
      l.max_repeats_large = get_int(ck, *it, 1);
    } else if (it.key() == "large_from") {
      l.large_from = get_int(ck, *it, 1);
    } else if (it.key() == "max_size") {
      l.max_size = get_int(ck, *it, 1);
    } else {
      ck.fail("unknown key (steps_by_size, max_repeats_large, large_from, max_size)");
    }
  }
  return l;
}

GifSpec parse_gif(const Ctx& c, const json& v) {
  GifSpec g;
  if (v.is_boolean()) {
    g.enabled = v.get<bool>();
    return g;
  }
  if (!v.is_object()) c.fail("expected an object or false");
  for (auto it = v.begin(); it != v.end(); ++it) {
    Ctx ck = c.sub(it.key());
    if (it.key() == "every") g.every = get_int(ck, *it, 1);
    else if (it.key() == "max_dim") g.max_dim = get_int(ck, *it, 0);
    else if (it.key() == "delay_cs") g.delay_cs = get_int(ck, *it, 1);
    else ck.fail("unknown key (every, max_dim, delay_cs)");
  }
  return g;
}

void check_known_keys(const Ctx& c, const json& obj, const std::set<std::string>& allowed) {
  for (auto it = obj.begin(); it != obj.end(); ++it) {
    if (!allowed.count(it.key())) {
      std::string list;
      for (const auto& k : allowed) list += (list.empty() ? "" : ", ") + k;
      c.sub(it.key()).fail("unknown key (allowed here: " + list + ")");
    }
  }
}

Task parse_task(const Ctx& c, const json& merged, int index) {
  Task t;
  t.index = index;
  t.type = get_str(c.sub("type"), merged.at("type"));
  t.label = "task" + std::to_string(index) + "_" + t.type;
  const auto& tk = kTypeKeys.at(t.type);
  auto has = [&](const char* k) { return merged.contains(k) && tk.count(k) + kCommonKeys.count(k) > 0; };

  if (has("preset")) t.preset = get_str(c.sub("preset"), merged["preset"]);
  if (has("scenario")) {
    try {
      t.scenario = parse_scenario_json(merged["scenario"]);
    } catch (const std::exception& e) {
      c.sub("scenario").fail(e.what());
    }
  }
  if (!has("sizes")) c.fail("missing 'sizes'");
  t.sizes = get_int_list(c.sub("sizes"), merged["sizes"], 1);
  if (t.sizes.empty()) c.sub("sizes").fail("empty");
  if (has("knobs")) t.knobs = parse_knobs(c.sub("knobs"), merged["knobs"]);

  if (t.type == "verify" || t.type == "bench") {
    if (!has("impls")) c.fail("missing 'impls'");
    t.impls = resolve_impls(c.sub("impls"), merged["impls"]);
  }
  if (t.type == "verify") {
    if (has("reference")) t.reference = get_str(c.sub("reference"), merged["reference"]);
    if (!find_impl(t.reference)) c.sub("reference").fail("unknown implementation '" + t.reference + "'");
    if (has("checkpoints")) t.checkpoints = get_int_list(c.sub("checkpoints"), merged["checkpoints"], 1);
    std::sort(t.checkpoints.begin(), t.checkpoints.end());
    t.checkpoints.erase(std::unique(t.checkpoints.begin(), t.checkpoints.end()), t.checkpoints.end());
    if (t.checkpoints.empty()) c.sub("checkpoints").fail("empty");
    if (has("tolerance")) t.tolerance = parse_tolerance(c.sub("tolerance"), merged["tolerance"]);
  }
  if (t.type == "bench") {
    if (has("steps")) t.steps = get_int(c.sub("steps"), merged["steps"], 1);
    if (has("warmup_runs")) t.warmup_runs = get_int(c.sub("warmup_runs"), merged["warmup_runs"], 0);
    if (has("warmup_steps")) t.warmup_steps = get_int(c.sub("warmup_steps"), merged["warmup_steps"], 1);
    if (has("repeats")) t.repeats = get_int(c.sub("repeats"), merged["repeats"], 1);
    if (has("cpu_limits")) t.cpu_limits = parse_limits(c.sub("cpu_limits"), merged["cpu_limits"]);
    if (has("gpu_limits")) t.gpu_limits = parse_limits(c.sub("gpu_limits"), merged["gpu_limits"]);
    if (has("check_against")) {
      t.check_against = get_str(c.sub("check_against"), merged["check_against"]);
      if (!find_impl(t.check_against)) c.sub("check_against").fail("unknown implementation '" + t.check_against + "'");
    }
  }
  if (t.type == "render") {
    if (!has("impl")) c.fail("missing 'impl'");
    t.impl = get_str(c.sub("impl"), merged["impl"]);
    if (!find_impl(t.impl)) c.sub("impl").fail("unknown implementation '" + t.impl + "'");
    if (has("steps")) t.steps = get_int(c.sub("steps"), merged["steps"], 0);
    if (has("gif")) t.gif = parse_gif(c.sub("gif"), merged["gif"]);
    if (has("png_at")) t.png_at = get_int_list(c.sub("png_at"), merged["png_at"], 0);
    if (has("dump_at")) t.dump_at = get_int_list(c.sub("dump_at"), merged["dump_at"], 0);
    for (int s : t.png_at)
      if (s > t.steps) c.sub("png_at").fail("step " + std::to_string(s) + " > steps");
    for (int s : t.dump_at)
      if (s > t.steps) c.sub("dump_at").fail("step " + std::to_string(s) + " > steps");
  }
  return t;
}

}  // namespace

std::string ToleranceSpec::describe() const {
  if (mode == Auto) return "auto";
  if (mode == Report) return "report";
  std::ostringstream os;
  os << value;
  return os.str();
}

std::vector<Knobs> Task::knob_combos(const std::string& impl_id) const {
  auto it = knobs.find(impl_id);
  if (it == knobs.end()) return {Knobs()};
  return expand_knob_grid(it->second);
}

std::vector<std::string> Experiment::all_knob_names() const {
  std::set<std::string> names;
  for (const auto& t : tasks)
    for (const auto& kv : t.knobs)
      for (const auto& k : kv.second) names.insert(k.first);
  return {names.begin(), names.end()};
}

Experiment parse_experiment(const json& j, const std::string& path) {
  Ctx root{path, true};
  if (!j.is_object()) root.fail("top level must be an object");
  check_known_keys(root, j, {"name", "description", "defaults", "tasks"});
  Experiment e;
  e.source_path = path;
  e.raw = j;
  if (!j.contains("name")) root.fail("missing 'name'");
  e.name = get_str(root.sub("name"), j["name"]);
  if (e.name.empty() || e.name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") !=
                            std::string::npos)
    root.sub("name").fail("use only letters, digits, '_' and '-'");
  if (j.contains("description")) e.description = get_str(root.sub("description"), j["description"]);

  json defaults = json::object();
  if (j.contains("defaults")) {
    defaults = j["defaults"];
    if (!defaults.is_object()) root.sub("defaults").fail("expected an object");
    std::set<std::string> any = kCommonKeys;
    any.erase("type");
    for (const auto& kv : kTypeKeys) any.insert(kv.second.begin(), kv.second.end());
    check_known_keys(root.sub("defaults"), defaults, any);
  }
  if (!j.contains("tasks") || !j["tasks"].is_array() || j["tasks"].empty()) root.fail("missing non-empty 'tasks' list");

  for (size_t i = 0; i < j["tasks"].size(); ++i) {
    Ctx c = root.sub("tasks[" + std::to_string(i) + "]");
    const json& tj = j["tasks"][i];
    if (!tj.is_object()) c.fail("expected an object");
    if (!tj.contains("type")) c.fail("missing 'type' (verify|bench|render)");
    std::string type = get_str(c.sub("type"), tj["type"]);
    if (!kTypeKeys.count(type)) c.sub("type").fail("unknown task type '" + type + "' (verify|bench|render)");
    std::set<std::string> allowed = kCommonKeys;
    allowed.insert(kTypeKeys.at(type).begin(), kTypeKeys.at(type).end());
    check_known_keys(c, tj, allowed);
    json merged = defaults;
    for (auto it = tj.begin(); it != tj.end(); ++it) merged[it.key()] = *it;
    e.tasks.push_back(parse_task(c, merged, static_cast<int>(i)));
  }

  // Semantic checks that need the preset: loadable, creature exists, kernels fit every size.
  std::map<std::string, LeniaModel> presets;
  for (const auto& t : e.tasks) {
    Ctx c = root.sub("tasks[" + std::to_string(t.index) + "]");
    if (!presets.count(t.preset)) {
      try {
        presets[t.preset] = load_preset(t.preset);
      } catch (const std::exception& ex) {
        c.sub("preset").fail(ex.what());
      }
    }
    const LeniaModel& m = presets[t.preset];
    for (int s : t.sizes) {
      try {
        validate_model_for_grid(m, s, s);
      } catch (const std::exception& ex) {
        c.sub("sizes").fail(ex.what());
      }
    }
    try {
      (void)make_initial_state(t.scenario, m, t.sizes.front() < 64 ? t.sizes.front() : 64,
                               t.sizes.front() < 64 ? t.sizes.front() : 64);
    } catch (const std::exception& ex) {
      c.sub("scenario").fail(ex.what());
    }
  }
  return e;
}

Experiment load_experiment(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open experiment file '" + path + "'");
  json j;
  try {
    j = json::parse(f, nullptr, true, /*ignore_comments=*/true);
  } catch (const std::exception& ex) {
    throw std::runtime_error(path + ": JSON parse error: " + ex.what());
  }
  return parse_experiment(j, path);
}

static std::string format_time(const char* fmt) {
  std::time_t t = std::time(nullptr);
  std::tm tm{};
#if defined(_WIN32)
  localtime_s(&tm, &t);
#else
  localtime_r(&t, &tm);
#endif
  char buf[64];
  std::strftime(buf, sizeof(buf), fmt, &tm);
  return buf;
}

std::string timestamp_compact() { return format_time("%Y%m%d-%H%M%S"); }
std::string timestamp_iso() { return format_time("%Y-%m-%dT%H:%M:%S"); }

std::string prepare_result_dir(const Experiment& e, const std::string& out_override, const json& env) {
  fs::path dir = out_override.empty() ? fs::path("results") / "scratch" / (e.name + "_" + timestamp_compact())
                                      : fs::path(out_override);
  std::error_code ec;
  fs::create_directories(dir, ec);
  if (ec) throw std::runtime_error("cannot create result dir '" + dir.string() + "': " + ec.message());
  // Verbatim copy of the experiment file (what was actually run).
  fs::copy_file(e.source_path, dir / "experiment.json", fs::copy_options::overwrite_existing, ec);
  if (ec) throw std::runtime_error("cannot copy experiment file: " + ec.message());
  std::ofstream f(dir / "env.json");
  if (!f) throw std::runtime_error("cannot write env.json");
  f << env.dump(2) << "\n";
  return dir.string();
}

}  // namespace lenia
