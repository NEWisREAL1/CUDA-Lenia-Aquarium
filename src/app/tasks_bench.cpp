// bench: for each (size, impl, knob combination): warm-up run(s), then R timed repeats.
// A timed run = wall clock over set_state -> step(S) -> get_state (synchronized), i.e. totals
// INCLUDE host<->implementation transfers; per-stage times (h2d/conv/growth/d2h) are reported
// separately so compute-only cost can be read from conv_ms + growth_ms.
#include <algorithm>
#include <cstdio>
#include <map>

#include "app/tasks.h"
#include "core/kernel_bake.h"
#include "core/scenario.h"
#include "util/compare.h"
#include "util/log.h"
#include "util/stats.h"
#include "util/timer.h"

namespace lenia {

namespace {

std::vector<std::string> bench_columns(const RunContext& ctx) {
  auto cols = identity_columns(ctx);
  for (const char* c : {"nx", "ny", "steps", "repeat", "status", "total_ms", "per_step_ms", "h2d_ms", "conv_ms",
                        "growth_ms", "d2h_ms", "other_ms", "compute_ms", "steps_per_s", "Mcells_per_s",
                        "Gtaps_per_s", "check_against", "check_max_abs", "note"})
    cols.push_back(c);
  return cols;
}

struct Plan {
  int steps = 0, repeats = 0;
  bool skip = false;
  std::string note;
};

Plan plan_for(const Task& t, const ImplInfo& info, int size) {
  Plan p{t.steps, t.repeats, false, ""};
  const bool cpu = info.kind == ImplKind::CPU;
  const StepLimits& l = cpu ? t.cpu_limits : t.gpu_limits;
  const std::string name = cpu ? "cpu_limits" : "gpu_limits";
  if (!l.enabled) return p;
  if (l.max_size > 0 && size > l.max_size) {
    p.skip = true;
    p.note = "size > " + name + ".max_size";
    return p;
  }
  // Largest configured size <= this size gives the step cap.
  for (const auto& kv : l.steps_by_size)
    if (kv.first <= size) p.steps = std::min(t.steps, kv.second);
  if (l.max_repeats_large > 0 && size >= l.large_from) p.repeats = std::min(p.repeats, l.max_repeats_large);
  if (p.steps != t.steps || p.repeats != t.repeats) p.note = name;
  return p;
}

struct Summary {
  std::string impl, knobs;
  int steps = 0;
  double median_ms = 0, std_ms = 0, median_compute_ms = 0;
};

}  // namespace

void run_bench_task(RunContext& ctx, const Task& t) {
  if (!ctx.bench_csv.is_open()) ctx.bench_csv.open(ctx.path("bench.csv"), bench_columns(ctx));
  const LeniaModel& m = ctx.model(t.preset);
  const long long taps_per_cell = bake_kernels(m).taps_per_cell();
  log_printf("\n== %s: bench %zu impl(s), scenario %s, %d steps x %d repeats (+%d warm-up)\n", t.label.c_str(),
             t.impls.size(), t.scenario.describe().c_str(), t.steps, t.repeats, t.warmup_runs);

  // check_against runs first so its final state is available for the others.
  std::vector<std::string> order = t.impls;
  if (!t.check_against.empty()) {
    auto it = std::find(order.begin(), order.end(), t.check_against);
    if (it != order.end()) std::rotate(order.begin(), it, it + 1);
  }

  for (int n : t.sizes) {
    HostState init = make_initial_state(t.scenario, m, n, n);
    std::map<int, HostState> ref_final;  // steps -> check_against final state
    std::vector<Summary> summaries;
    log_printf("-- %dx%d\n", n, n);

    for (const auto& impl : order) {
      const ImplInfo& info = *find_impl(impl);
      Plan plan = plan_for(t, info, n);
      for (const Knobs& kn : t.knob_combos(impl)) {
        std::map<std::string, std::string> base;
        fill_identity(ctx, t, base);
        base["impl"] = impl;
        base["nx"] = std::to_string(n);
        base["ny"] = std::to_string(n);
        base["steps"] = std::to_string(plan.steps);
        base["check_against"] = t.check_against;
        base["note"] = plan.note;

        auto write_status_row = [&](const std::string& status, const std::string& note) {
          auto row = base;
          if (!row.count("knobs")) fill_knobs(ctx, kn, "", row);
          row["status"] = status;
          row["note"] = note;
          ctx.bench_csv.write_row(row);
          log_printf("   %-14s %-20s %s (%s)\n", impl.c_str(), kn.to_string().c_str(), status.c_str(), note.c_str());
        };

        if (plan.skip) {
          write_status_row("SKIPPED_LIMIT", plan.note);
          continue;
        }

        std::unique_ptr<Simulator> sim;
        try {
          sim = make_simulator(impl, m, n, n, kn);
        } catch (const std::exception& e) {
          std::string st = status_from_exception(e);
          write_status_row(st, e.what());
          if (st == "ERROR") ++ctx.failures;
          continue;
        }
        fill_knobs(ctx, kn, sim->knob_string(), base);
        base["precision"] = precision_name(sim->precision());

        std::vector<double> per_step, compute_per_step;
        HostState out;
        try {
          for (int w = 0; w < t.warmup_runs; ++w) {
            sim->set_state(init);
            sim->step(std::min(plan.steps, t.warmup_steps));
            sim->get_state(out);
          }
          for (int r = 0; r < plan.repeats; ++r) {
            if (n >= 1024 || info.kind == ImplKind::CPU)  // progress for long runs
              log_printf("   %-14s %-20s repeat %d/%d (%d steps) ...\n", impl.c_str(), base["knobs"].c_str(), r + 1,
                         plan.repeats, plan.steps);
            sim->reset_stage_times();
            WallTimer timer;
            sim->set_state(init);
            sim->step(plan.steps);
            sim->get_state(out);
            const double total = timer.elapsed_ms();
            const StageTimes st = sim->stage_times();
            const double secs = total / 1000.0;
            const double cell_steps = static_cast<double>(n) * n * plan.steps;

            auto row = base;
            row["repeat"] = std::to_string(r);
            row["status"] = "OK";
            row["total_ms"] = csv_num(total, 8);
            row["per_step_ms"] = csv_num(total / plan.steps, 8);
            row["h2d_ms"] = csv_num(st.h2d_ms, 8);
            row["conv_ms"] = csv_num(st.conv_ms, 8);
            row["growth_ms"] = csv_num(st.growth_ms, 8);
            row["d2h_ms"] = csv_num(st.d2h_ms, 8);
            row["other_ms"] = csv_num(st.other_ms, 8);
            row["compute_ms"] = csv_num(st.compute_ms(), 8);
            row["steps_per_s"] = csv_num(plan.steps / secs, 8);
            row["Mcells_per_s"] = csv_num(cell_steps / secs / 1e6, 8);
            row["Gtaps_per_s"] = csv_num(cell_steps * taps_per_cell / secs / 1e9, 8);

            // Correctness of the final state vs check_against (same step count only).
            if (!t.check_against.empty() && r == plan.repeats - 1) {
              if (impl == t.check_against) {
                ref_final[plan.steps] = out;
              } else if (!ref_final.count(plan.steps) && find_impl(t.check_against)->kind != ImplKind::CPU) {
                auto ref = make_simulator(t.check_against, m, n, n, Knobs());
                ref->set_state(init);
                ref->step(plan.steps);
                ref->get_state(ref_final[plan.steps]);
              }
              if (ref_final.count(plan.steps))
                row["check_max_abs"] = csv_num(compare_states(out, ref_final[plan.steps]).max_abs, 6);
            }
            ctx.bench_csv.write_row(row);
            per_step.push_back(total / plan.steps);
            compute_per_step.push_back(st.compute_ms() / plan.steps);
          }
        } catch (const std::exception& e) {
          std::string stname = status_from_exception(e);
          write_status_row(stname, e.what());
          if (stname == "ERROR") ++ctx.failures;
          continue;
        }
        Summary s{impl, base["knobs"], plan.steps, stat_median(per_step), stat_stddev(per_step),
                  stat_median(compute_per_step)};
        summaries.push_back(s);
      }
    }

    // Console summary for this size: median +- std per step and speedups.
    auto median_of = [&](const std::string& id) -> double {
      for (const auto& s : summaries)
        if (s.impl == id) return s.median_ms;
      return 0;
    };
    double cpu = median_of("cpu_ref"), naive = median_of("gpu_naive");
    log_printf("   %-14s %-20s %6s %14s %14s %12s %12s\n", "impl", "knobs", "steps", "ms/step(med)", "+-std",
               "vs cpu_ref", "vs gpu_naive");
    for (const auto& s : summaries) {
      char a[32] = "-", b[32] = "-";
      if (cpu > 0) std::snprintf(a, sizeof(a), "%.2fx", cpu / s.median_ms);
      if (naive > 0) std::snprintf(b, sizeof(b), "%.2fx", naive / s.median_ms);
      log_printf("   %-14s %-20s %6d %14.4f %14.4f %12s %12s\n", s.impl.c_str(), s.knobs.empty() ? "-" : s.knobs.c_str(),
                 s.steps, s.median_ms, s.std_ms, a, b);
    }
  }
}

}  // namespace lenia
