# Official run summary

- machine label: `zz-buildtest`
- GPU: NVIDIA GeForce RTX 3050 Ti Laptop GPU
- started: 2026-12-01 15:12:54, elapsed: 11.8 min
- git: 40d3b18 
- lenia: `build\win-release\lenia.exe`
- phases: profile

| Phase | Step | Status | Exit | Minutes | Output | Note |
|---|---|---|---|---|---|---|
| profile | nsys profile_naive | OK | 0 | 0.2 | `results\official\zz-buildtest\20261201-150102\profile\nsys_profile_naive` |  |
| profile | nsys profile_resident | OK | 0 | 0.1 | `results\official\zz-buildtest\20261201-150102\profile\nsys_profile_resident` |  |
| profile | nsys profile_coalesced | OK | 0 | 0.1 | `results\official\zz-buildtest\20261201-150102\profile\nsys_profile_coalesced` |  |
| profile | nsys profile_tiled | OK | 0 | 0.1 | `results\official\zz-buildtest\20261201-150102\profile\nsys_profile_tiled` |  |
| profile | nsys profile_zeroskip | OK | 0 | 0.2 | `results\official\zz-buildtest\20261201-150102\profile\nsys_profile_zeroskip` |  |
| profile | nsys profile_fft | OK | 0 | 0.1 | `results\official\zz-buildtest\20261201-150102\profile\nsys_profile_fft` |  |
| profile | nsys profile_precision | OK | 0 | 0.2 | `results\official\zz-buildtest\20261201-150102\profile\nsys_profile_precision` |  |
| profile | ncu naive | OK | 0 | 1.3 | `results\official\zz-buildtest\20261201-150102\profile\ncu_naive` |  |
| profile | ncu resident | OK | 0 | 1.3 | `results\official\zz-buildtest\20261201-150102\profile\ncu_resident` |  |
| profile | ncu coalesced | OK | 0 | 4.2 | `results\official\zz-buildtest\20261201-150102\profile\ncu_coalesced` |  |
| profile | ncu tiled | OK | 0 | 0.4 | `results\official\zz-buildtest\20261201-150102\profile\ncu_tiled` |  |
| profile | ncu zeroskip | OK | 0 | 1 | `results\official\zz-buildtest\20261201-150102\profile\ncu_zeroskip` |  |
| profile | ncu fft | OK | 0 | 0.6 | `results\official\zz-buildtest\20261201-150102\profile\ncu_fft` |  |
| profile | ncu fp32 | OK | 0 | 0.8 | `results\official\zz-buildtest\20261201-150102\profile\ncu_fp32` |  |
| profile | ncu fp16 | OK | 0 | 0.9 | `results\official\zz-buildtest\20261201-150102\profile\ncu_fp16` |  |
| profile | ncu fp8 | NO_KERNELS | 0 | 0.1 | `results\official\zz-buildtest\20261201-150102\profile\ncu_fp8` | no report (no matching kernels? UNSUPPORTED precision?) |
| profile | ncu fp4 | NO_KERNELS | 0 | 0.1 | `results\official\zz-buildtest\20261201-150102\profile\ncu_fp4` | no report (no matching kernels? UNSUPPORTED precision?) |

Status: OK = exit 0. FAILURES = the run finished but a verify check failed or a task aborted (see its log.txt).
UNSUPPORTED/OOM_SKIPPED rows inside bench.csv are expected on GPUs without FP8/FP4 or with little memory.

Send back: `results\scratch\official_zz-buildtest_20261201-150102.zip` (or this whole folder).
