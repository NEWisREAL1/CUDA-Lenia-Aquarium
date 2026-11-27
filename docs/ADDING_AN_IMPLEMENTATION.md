# Adding an implementation

Every optimization is its **own implementation** of the `Simulator` interface, verified against
`cpu_ref` and benchmarked against `gpu_naive` (independent comparisons, not a cumulative ladder).

## 1. Copy the skeleton

```
src/impls/_template/  ->  src/impls/gpu_<opt>/gpu_<opt>.cuh, gpu_<opt>.cu
```

`GpuTemplate` subclasses `GpuNaive` and overrides only `conv_stage()`. Everything else is inherited:
the host-owned state, H2D/D2H every step, growth/update, cudaEvent stage timing, NVTX and the memory
guard. Your comparison against `gpu_naive` therefore isolates your change. The protected hooks are:

| Hook | Naive behaviour | Typical override |
|---|---|---|
| `upload_state()` | `cudaMemcpy` H2D `h_state_ → d_cur_` | residency: no-op (upload in `set_state`) |
| `conv_stage()` | 15 × `conv_naive`: `d_cur_` (AoS) → `d_U_` planes | tiling, zero-skip, cuFFT |
| `growth_update_stage()` | `growth_update`: `d_cur_`, `d_U_` → `d_next_` | fused/coalesced variants |
| `download_state()` | `cudaMemcpy` D2H `d_next_ → h_state_` | residency: no-op (download in `get_state`) |
| `init_extra()` / `extra_device_bytes()` | none | read your knobs, allocate (and declare) your buffers |

After each step `d_cur_` and `d_next_` are swapped, so `d_cur_` always holds the newest device state.
For a different layout or precision end to end (SoA, FP16, ...), implement `Simulator` directly instead.

CMake globs `src/impls/*/*.{cpp,cu}` automatically. Folders starting with `_` are not linked, and
`_template` is only compile-checked. Re-run the CMake configure step after adding files.

## 2. Or implement `Simulator` directly (`src/sim/simulator.h`)

```cpp
class GpuMyOpt : public lenia::Simulator {
 public:
  void init(const LeniaModel& m, int nx, int ny, const Knobs& k) override;
  void set_state(const HostState& s) override;   // host -> impl (start of a run)
  void step(int n) override;                     // n steps, synchronized on return
  void get_state(HostState& s) override;         // impl -> host
  StageTimes stage_times() const override;       // summed h2d/conv/growth/d2h/other (ms)
  void reset_stage_times() override;
  Precision precision() const override;          // FP32, FP16, ... (selects verify tolerance)
  std::string knob_string() const override;      // effective knobs incl. defaults, "k=v;k=v"
};
```

Rules:

- Weights: always from `bake_kernels(model)` (`BakedModel::flat_f` + `offsets`, or `w` for double).
  Point-wise math: always from `core/lenia_math.h` (`growth_quad4`, `clip01`, ...).
- `HostState` is float32 AoS `[y][x][c]`, c = 3. Convert internally to whatever layout/precision you use.
- In `init`: call `validate_model_for_grid`, then `require_device_memory(bytes, "gpu_<opt>")`
  before allocating (throws `OutOfDeviceMemory` -> the harness writes `status=OOM_SKIPPED`).
  Throw `UnsupportedConfig` when the device cannot run the configuration (e.g. FP8 on sm_86;
  use `device_supports(Precision, cc)`).
- Wrap CUDA calls in `CUDA_CHECK`, follow launches with `CUDA_CHECK_LAST()`.
- Time stages with `GpuTimer` (`util/gpu_timer.cuh`) and mark them with `LENIA_NVTX("conv")`.
- Read knobs with `k.get_int/get_float/get_str/get_bool(key, default)`; never hard-code a GPU
  specific constant (block size, tile size) -- make it a knob.

## 3. Register it (one line in `src/sim/registry.cpp`)

```cpp
{"gpu_<opt>", "one-line description", ImplKind::GPU, {"block", "tile"},  // accepted knobs
 [] { return std::unique_ptr<Simulator>(new GpuMyOpt()); }},
```

Unknown knob names in an experiment file are rejected before anything runs, so list every knob.

## 4. Verify

`ctest --preset <os>-release` -- `test_conformance` automatically runs **every registered
implementation** at 128^2 against `cpu_ref` at steps 1 and 10 within the tolerance of its
`precision()`. Then:

```
lenia run experiments/baseline_verify.json      # 128^2 and 256^2, all impls, exit code 0 = pass
```

## 5. Benchmark with your own experiment file

`experiments/<opt>.json`, e.g. a knob sweep against the naive baseline:

```json
{
  "name": "tiling",
  "defaults": { "preset": "presets/aquarium.json",
                "scenario": { "type": "tiled", "creature": "mix", "spacing": 128 },
                "sizes": [128, 256, 512, 1024, 2048, 4096] },
  "tasks": [
    { "type": "verify", "impls": ["gpu_tiled"], "sizes": [128, 256], "checkpoints": [1, 10],
      "knobs": { "gpu_tiled": { "tile": [16, 32] } } },
    { "type": "bench", "impls": ["gpu_naive", "gpu_tiled"], "steps": 100, "repeats": 5,
      "knobs": { "gpu_tiled": { "tile": [16, 32], "block": ["16x16", "32x8"] } },
      "check_against": "gpu_naive" }
  ]
}
```

Knob lists expand to the cartesian product (here 4 combinations) x sizes; each knob gets its own
`knob_<name>` CSV column. Plot with `python scripts/plot_bench.py results/scratch/<run dir>`.

Report compute-only gains from `compute_ms` (= `conv_ms + growth_ms`) when your implementation
inherits the naive per-step H2D/D2H; `total_ms` shows the transfer-bound share.
