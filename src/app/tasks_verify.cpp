// verify: run each implementation and the reference from the same initial state and compare
// the full state at each checkpoint step. Fails (non-zero exit) when max_abs > tolerance.
#include <map>

#include "app/tasks.h"
#include "core/scenario.h"
#include "util/compare.h"
#include "util/log.h"
#include "util/precision.h"

namespace lenia {

namespace {

std::vector<std::string> verify_columns(const RunContext& ctx) {
  auto cols = identity_columns(ctx);
  for (const char* c : {"reference", "nx", "ny", "step", "status", "max_abs", "mean_abs", "rmse",
                        "max_rel_mass_diff", "nan_inf", "argmax_x", "argmax_y", "argmax_c", "tolerance", "pass",
                        "note"})
    cols.push_back(c);
  return cols;
}

// Reference states at every checkpoint (same initial state).
std::map<int, HostState> run_reference(const Task& t, const LeniaModel& m, const HostState& init) {
  std::map<int, HostState> out;
  auto ref = make_simulator(t.reference, m, init.nx, init.ny, Knobs());
  ref->set_state(init);
  int cur = 0;
  for (int cp : t.checkpoints) {
    ref->step(cp - cur);
    cur = cp;
    ref->get_state(out[cp]);
  }
  return out;
}

}  // namespace

void run_verify_task(RunContext& ctx, const Task& t) {
  if (!ctx.verify_csv.is_open()) ctx.verify_csv.open(ctx.path("verify.csv"), verify_columns(ctx));
  const LeniaModel& m = ctx.model(t.preset);
  log_printf("\n== %s: verify %zu impl(s) vs %s, scenario %s, checkpoints", t.label.c_str(), t.impls.size(),
             t.reference.c_str(), t.scenario.describe().c_str());
  for (int cp : t.checkpoints) log_printf(" %d", cp);
  log_printf(", tolerance %s\n", t.tolerance.describe().c_str());

  for (int n : t.sizes) {
    HostState init = make_initial_state(t.scenario, m, n, n);
    log_printf("-- %dx%d: running reference %s ...\n", n, n, t.reference.c_str());
    std::map<int, HostState> ref;
    try {
      ref = run_reference(t, m, init);
    } catch (const std::exception& e) {
      log_printf("   reference failed (%s): %s\n", status_from_exception(e).c_str(), e.what());
      ++ctx.failures;
      continue;
    }

    for (const auto& impl : t.impls) {
      for (const Knobs& kn : t.knob_combos(impl)) {
        std::map<std::string, std::string> base;
        fill_identity(ctx, t, base);
        base["impl"] = impl;
        base["reference"] = t.reference;
        base["nx"] = std::to_string(n);
        base["ny"] = std::to_string(n);

        std::unique_ptr<Simulator> sim;
        try {
          sim = make_simulator(impl, m, n, n, kn);
        } catch (const std::exception& e) {
          std::string st = status_from_exception(e);
          auto row = base;
          fill_knobs(ctx, kn, "", row);
          row["status"] = st;
          row["note"] = e.what();
          ctx.verify_csv.write_row(row);
          log_printf("   %-14s %-20s %s: %s\n", impl.c_str(), kn.to_string().c_str(), st.c_str(), e.what());
          if (st == "ERROR") ++ctx.failures;
          continue;
        }
        fill_knobs(ctx, kn, sim->knob_string(), base);
        base["precision"] = precision_name(sim->precision());
        double tol = t.tolerance.mode == ToleranceSpec::Value  ? t.tolerance.value
                     : t.tolerance.mode == ToleranceSpec::Auto ? default_tolerance(sim->precision())
                                                               : -1.0;
        try {
          sim->set_state(init);
          int cur = 0;
          HostState got;
          for (int cp : t.checkpoints) {
            sim->step(cp - cur);
            cur = cp;
            sim->get_state(got);
            CompareResult r = compare_states(got, ref.at(cp));
            bool pass = r.passes(tol);
            auto row = base;
            row["step"] = std::to_string(cp);
            row["status"] = "OK";
            row["max_abs"] = csv_num(r.max_abs, 6);
            row["mean_abs"] = csv_num(r.mean_abs, 6);
            row["rmse"] = csv_num(r.rmse, 6);
            row["max_rel_mass_diff"] = csv_num(r.max_rel_mass_diff, 6);
            row["nan_inf"] = csv_int(r.nan_inf);
            row["argmax_x"] = csv_int(r.argmax_x);
            row["argmax_y"] = csv_int(r.argmax_y);
            row["argmax_c"] = csv_int(r.argmax_c);
            row["tolerance"] = tol < 0 ? "report" : csv_num(tol, 6);
            row["pass"] = pass ? "true" : "false";
            ctx.verify_csv.write_row(row);
            log_printf("   %-14s %-20s step %5d  %s  tol=%s  %s\n", impl.c_str(), base["knobs"].c_str(), cp,
                       r.summary().c_str(), row["tolerance"].c_str(), pass ? "PASS" : "FAIL");
            if (!pass) ++ctx.failures;
          }
        } catch (const std::exception& e) {
          auto row = base;
          row["status"] = "ERROR";
          row["note"] = e.what();
          ctx.verify_csv.write_row(row);
          log_printf("   %-14s ERROR: %s\n", impl.c_str(), e.what());
          ++ctx.failures;
        }
      }
    }
  }
}

}  // namespace lenia
