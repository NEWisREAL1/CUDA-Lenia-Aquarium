// lenia -- Lenia aquarium benchmark harness.
//   lenia list                               registered implementations
//   lenia info [--preset presets/x.json]     device, build, preset/kernel summary
//   lenia run <experiment.json> [--out dir]  the only way to verify / bench / render
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <string>

#include "app/tasks.h"
#include "build_info.h"
#include "core/kernel_bake.h"
#include "core/preset.h"
#include "nlohmann/json.hpp"
#include "util/device_info.h"
#include "util/experiment.h"
#include "util/log.h"

using namespace lenia;

static void usage() {
  std::printf(
      "usage:\n"
      "  lenia list                               list registered implementations\n"
      "  lenia info [--preset <preset.json>]      device / build / preset summary\n"
      "  lenia run <experiment.json> [--out <dir>] run an experiment (verify/bench/render tasks)\n"
      "\nResults go to results/scratch/<name>_<timestamp>/ unless --out is given.\n");
}

static int cmd_list() {
  std::printf("%-16s %-4s %-16s %s\n", "id", "kind", "knobs", "description");
  for (const auto& i : list_impls()) {
    std::string knobs;
    for (const auto& k : i.knob_names) knobs += (knobs.empty() ? "" : ",") + k;
    std::printf("%-16s %-4s %-16s %s\n", i.id.c_str(), i.kind == ImplKind::CPU ? "cpu" : "gpu",
                knobs.empty() ? "-" : knobs.c_str(), i.description.c_str());
  }
  return 0;
}

static int cmd_info(const std::string& preset_path) {
  DeviceInfo d = query_device_info();
  HostInfo h = query_host_info();
  std::printf("== build\n%s\n", build_info_json().dump(2).c_str());
  std::printf("== host\n%s\n", host_info_json(h).dump(2).c_str());
  std::printf("== device\n%s\n", device_info_json(d).dump(2).c_str());

  LeniaModel m = load_preset(preset_path);
  BakedModel b = bake_kernels(m);
  std::printf("== preset %s (%s)\n", m.name.c_str(), preset_path.c_str());
  std::printf("R=%d T=%g dt=%g kn=%d gn=%d kernels=%d creatures:", m.R, m.T, m.dt(), m.kn, m.gn, m.num_kernels());
  for (const auto& c : m.creature_order) std::printf(" %s", c.c_str());
  std::printf("\n%3s %5s %-9s %6s %6s %6s %3s %3s %5s %6s %8s %8s %10s %12s\n", "k", "r", "b", "m", "s", "h", "src",
              "dst", "rb", "side", "taps", "nonzero", "raw_sum", "sum(norm)");
  for (int k = 0; k < m.num_kernels(); ++k) {
    const auto& p = m.kernels[k];
    const auto& bk = b.kernels[k];
    double s = 0;
    for (double w : bk.w) s += w;
    std::printf("%3d %5.2f %-9s %6.3f %6.4f %6.2f %3d %3d %5d %6d %8d %8d %10.4f %12.9f\n", k, p.r, p.b_str.c_str(),
                p.m, p.s, p.h, p.src, p.dst, bk.rb, bk.side, bk.taps(), bk.nonzero, bk.raw_sum, s);
  }
  std::printf("taps/cell (full boxes) = %lld, nonzero taps/cell = %lld (%.1f%%), max rb = %d -> min grid %d\n",
              b.taps_per_cell(), b.nonzero_per_cell(), 100.0 * b.nonzero_per_cell() / b.taps_per_cell(), b.max_rb(),
              2 * b.max_rb() + 1);
  std::printf("sum of h per destination channel: c0=%.2f c1=%.2f c2=%.2f\n", b.h_sum[0], b.h_sum[1], b.h_sum[2]);
  return 0;
}

static int cmd_run(const std::string& exp_path, const std::string& out_dir, const std::string& cmdline) {
  Experiment exp;
  try {
    exp = load_experiment(exp_path);  // full validation before anything runs
  } catch (const std::exception& e) {
    std::fprintf(stderr, "experiment error: %s\n", e.what());
    return 2;
  }

  RunContext ctx;
  ctx.exp = &exp;
  ctx.dev = query_device_info();
  ctx.host = query_host_info();
  ctx.knob_cols = exp.all_knob_names();

  nlohmann::json env = {{"timestamp", timestamp_iso()},
                        {"command_line", cmdline},
                        {"working_dir", std::filesystem::current_path().string()},
                        {"experiment", exp.name},
                        {"build", build_info_json()},
                        {"host", host_info_json(ctx.host)},
                        {"device", device_info_json(ctx.dev)},
                        {"gpu_processes_at_start", gpu_processes_snapshot()},
                        {"timing_note",
                         "bench total_ms = wall clock of set_state + step(S) + get_state, i.e. INCLUDES host<->impl "
                         "transfers; compute_ms = conv_ms + growth_ms (cudaEvents on GPU, wall clock on CPU)"}};
  try {
    ctx.out_dir = prepare_result_dir(exp, out_dir, env);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
  log_open(ctx.path("log.txt"));
  log_printf("lenia run %s -> %s\n", exp_path.c_str(), ctx.out_dir.c_str());
  log_printf("build %s (%s), git %s | device: %s | cpu: %s\n", build_type(), LENIA_CXX_COMPILER, git_hash().c_str(),
             ctx.dev.available ? ctx.dev.name.c_str() : ("none (" + ctx.dev.error + ")").c_str(),
             ctx.host.cpu_brand.c_str());
  if (!is_release_build()) log_warn("this is NOT a Release build -- timings are not valid benchmark numbers\n");

  for (const Task& t : exp.tasks) {
    try {
      if (t.type == "verify") run_verify_task(ctx, t);
      else if (t.type == "bench") run_bench_task(ctx, t);
      else if (t.type == "render") run_render_task(ctx, t);
    } catch (const std::exception& e) {
      log_printf("%s aborted: %s\n", t.label.c_str(), e.what());
      ++ctx.failures;
    }
  }
  log_printf("\ndone: %s (%d failure(s))\n", ctx.out_dir.c_str(), ctx.failures);
  log_close();
  return ctx.failures == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    usage();
    return 2;
  }
  std::string cmd = argv[1];
  std::string cmdline;
  for (int i = 0; i < argc; ++i) cmdline += (i ? " " : "") + std::string(argv[i]);
  try {
    if (cmd == "list" && argc == 2) return cmd_list();
    if (cmd == "info") {
      std::string preset = "presets/aquarium.json";
      for (int i = 2; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--preset") && i + 1 < argc) preset = argv[++i];
        else {
          usage();
          return 2;
        }
      }
      return cmd_info(preset);
    }
    if (cmd == "run" && argc >= 3) {
      std::string out;
      for (int i = 3; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else {
          usage();
          return 2;
        }
      }
      return cmd_run(argv[2], out, cmdline);
    }
    if (cmd == "help" || cmd == "--help" || cmd == "-h") {
      usage();
      return 0;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
  usage();
  return 2;
}
