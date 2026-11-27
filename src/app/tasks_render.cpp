// render: run one implementation and write an animated GIF, PNG snapshots, raw .bin dumps,
// and render.csv (per recorded step: mass and max per channel, to check the creatures
// neither die out nor explode).
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <map>
#include <set>

#include "app/tasks.h"
#include "core/scenario.h"
#include "util/image_io.h"
#include "util/log.h"
#include "util/state_io.h"
#include "util/timer.h"

namespace lenia {

namespace {

std::vector<std::string> render_columns(const RunContext& ctx) {
  auto cols = identity_columns(ctx);
  for (const char* c : {"nx", "ny", "step", "mass_c0", "mass_c1", "mass_c2", "max_c0", "max_c1", "max_c2",
                        "elapsed_ms"})
    cols.push_back(c);
  return cols;
}

std::string sanitize(const std::string& s) {
  std::string o;
  for (char c : s) o += (std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_') ? c : '_';
  return o;
}

}  // namespace

void run_render_task(RunContext& ctx, const Task& t) {
  if (!ctx.render_csv.is_open()) ctx.render_csv.open(ctx.path("render.csv"), render_columns(ctx));
  const LeniaModel& m = ctx.model(t.preset);
  log_printf("\n== %s: render %s, scenario %s, %d steps\n", t.label.c_str(), t.impl.c_str(),
             t.scenario.describe().c_str(), t.steps);

  for (int n : t.sizes) {
    for (const Knobs& kn : t.knob_combos(t.impl)) {
      // e.g. task2_render_cpu_ref_512 (task label keeps files of different tasks apart)
      std::string prefix = t.label + "_" + t.impl + "_" + std::to_string(n);
      if (!kn.empty()) prefix += "_" + sanitize(kn.to_string());

      std::unique_ptr<Simulator> sim;
      try {
        sim = make_simulator(t.impl, m, n, n, kn);
      } catch (const std::exception& e) {
        std::string st = status_from_exception(e);
        log_printf("   %dx%d %s: %s\n", n, n, st.c_str(), e.what());
        if (st == "ERROR") ++ctx.failures;
        continue;
      }

      // Steps at which something is recorded.
      std::set<int> events(t.png_at.begin(), t.png_at.end());
      events.insert(t.dump_at.begin(), t.dump_at.end());
      events.insert(0);
      events.insert(t.steps);
      if (t.gif.enabled)
        for (int s = 0; s <= t.steps; s += t.gif.every) events.insert(s);

      HostState st = make_initial_state(t.scenario, m, n, n);
      GifRecorder gif;
      const std::string gif_path = ctx.path(prefix + ".gif");
      std::map<std::string, std::string> base;
      fill_identity(ctx, t, base);
      base["impl"] = t.impl;
      fill_knobs(ctx, kn, sim->knob_string(), base);
      base["precision"] = precision_name(sim->precision());
      base["nx"] = std::to_string(n);
      base["ny"] = std::to_string(n);

      try {
        sim->set_state(st);
        WallTimer timer;
        int cur = 0;
        for (int e : events) {
          if (e > cur) sim->step(e - cur);
          cur = e;
          sim->get_state(st);
          const double elapsed = timer.elapsed_ms();

          auto mass = st.mass();
          float mx[3] = {0, 0, 0};
          for (size_t i = 0; i < st.cells(); ++i)
            for (int c = 0; c < 3; ++c) mx[c] = std::max(mx[c], st.data[i * 3 + c]);
          auto row = base;
          row["step"] = std::to_string(e);
          for (int c = 0; c < 3; ++c) {
            row["mass_c" + std::to_string(c)] = csv_num(mass[c], 8);
            row["max_c" + std::to_string(c)] = csv_num(mx[c], 6);
          }
          row["elapsed_ms"] = csv_num(elapsed, 8);
          ctx.render_csv.write_row(row);

          char step_tag[32];
          std::snprintf(step_tag, sizeof(step_tag), "_step%05d", e);
          if (t.gif.enabled && e % t.gif.every == 0) {
            Image img = state_to_image(st, t.gif.max_dim);
            if (!gif.is_open()) gif.open(gif_path, img.w, img.h, t.gif.delay_cs);
            gif.add_frame(img);
          }
          if (std::find(t.png_at.begin(), t.png_at.end(), e) != t.png_at.end())
            write_png(ctx.path(prefix + step_tag + ".png"), state_to_image(st, 0));
          if (std::find(t.dump_at.begin(), t.dump_at.end(), e) != t.dump_at.end())
            save_state(ctx.path(prefix + step_tag + ".bin"), st, e);
          if (e == t.steps || e % std::max(1, t.steps / 10) == 0)
            log_printf("   %dx%d step %5d  mass=(%.1f, %.1f, %.1f)  max=(%.3f, %.3f, %.3f)  %.1f s\n", n, n, e,
                       mass[0], mass[1], mass[2], mx[0], mx[1], mx[2], elapsed / 1000.0);
        }
        gif.close();
        if (t.gif.enabled) log_printf("   wrote %s (%d frames)\n", gif_path.c_str(), gif.frames());
      } catch (const std::exception& e) {
        log_printf("   %dx%d ERROR: %s\n", n, n, e.what());
        ++ctx.failures;
      }
    }
  }
}

}  // namespace lenia
