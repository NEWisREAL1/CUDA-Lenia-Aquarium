# Official run summary

- machine label: `lab-rtx-5080`
- GPU: NVIDIA GeForce RTX 5080
- started: 2026-12-01 21:25:31, elapsed: 39 min
- git: dc4ea33 
- lenia: `build/linux-release/lenia`
- phases: build verify headline render profile ablation

| Phase | Step | Status | Exit | Minutes | Output | Note |
|---|---|---|---|---|---|---|
| build | cmake | OK | 0 | 0.1 | `results/official/lab-rtx-5080/20261201-212531/env` | - |
| build | ctest | OK | 0 | 0.1 | `results/official/lab-rtx-5080/20261201-212531/env/ctest.txt` | - |
| verify | baseline_verify | OK | 0 | 0.2 | `results/official/lab-rtx-5080/20261201-212531/runs/baseline_verify` | - |
| verify | tolerance_calibration | OK | 0 | 1.6 | `results/official/lab-rtx-5080/20261201-212531/runs/tolerance_calibration` | - |
| verify | fft_accuracy | OK | 0 | 0.8 | `results/official/lab-rtx-5080/20261201-212531/runs/fft_accuracy` | - |
| verify | precision_accuracy | OK | 0 | 0.7 | `results/official/lab-rtx-5080/20261201-212531/runs/precision_accuracy` | - |
| headline | all_defaults | OK | 0 | 12.6 | `results/official/lab-rtx-5080/20261201-212531/runs/all_defaults` | - |
| render | demo_render | OK | 0 | 0.1 | `results/official/lab-rtx-5080/20261201-212531/runs/demo_render` | - |
| render | render_gallery | OK | 0 | 2.1 | `results/official/lab-rtx-5080/20261201-212531/runs/render_gallery` | - |
| profile | nsys profile_naive | OK | 0 | 0.0 | `results/official/lab-rtx-5080/20261201-212531/profile/nsys_profile_naive` | - |
| profile | nsys profile_resident | OK | 0 | 0.0 | `results/official/lab-rtx-5080/20261201-212531/profile/nsys_profile_resident` | - |
| profile | nsys profile_coalesced | OK | 0 | 0.0 | `results/official/lab-rtx-5080/20261201-212531/profile/nsys_profile_coalesced` | - |
| profile | nsys profile_tiled | OK | 0 | 0.0 | `results/official/lab-rtx-5080/20261201-212531/profile/nsys_profile_tiled` | - |
| profile | nsys profile_zeroskip | OK | 0 | 0.1 | `results/official/lab-rtx-5080/20261201-212531/profile/nsys_profile_zeroskip` | - |
| profile | nsys profile_fft | OK | 0 | 0.0 | `results/official/lab-rtx-5080/20261201-212531/profile/nsys_profile_fft` | - |
| profile | nsys profile_precision | OK | 0 | 0.0 | `results/official/lab-rtx-5080/20261201-212531/profile/nsys_profile_precision` | - |
| profile | nsys profile_all | OK | 0 | 0.0 | `results/official/lab-rtx-5080/20261201-212531/profile/nsys_profile_all` | - |
| profile | ncu naive | OK | 0 | 0.3 | `results/official/lab-rtx-5080/20261201-212531/profile/ncu_naive` | - |
| profile | ncu resident | OK | 0 | 0.3 | `results/official/lab-rtx-5080/20261201-212531/profile/ncu_resident` | - |
| profile | ncu coalesced | OK | 0 | 0.3 | `results/official/lab-rtx-5080/20261201-212531/profile/ncu_coalesced` | - |
| profile | ncu tiled | OK | 0 | 0.1 | `results/official/lab-rtx-5080/20261201-212531/profile/ncu_tiled` | - |
| profile | ncu zeroskip | OK | 0 | 0.3 | `results/official/lab-rtx-5080/20261201-212531/profile/ncu_zeroskip` | - |
| profile | ncu fft | OK | 0 | 0.2 | `results/official/lab-rtx-5080/20261201-212531/profile/ncu_fft` | - |
| profile | ncu fp32 | OK | 0 | 0.3 | `results/official/lab-rtx-5080/20261201-212531/profile/ncu_fp32` | - |
| profile | ncu fp16 | OK | 0 | 0.3 | `results/official/lab-rtx-5080/20261201-212531/profile/ncu_fp16` | - |
| profile | ncu fp8 | OK | 0 | 0.3 | `results/official/lab-rtx-5080/20261201-212531/profile/ncu_fp8` | - |
| profile | ncu fp4 | OK | 0 | 0.3 | `results/official/lab-rtx-5080/20261201-212531/profile/ncu_fp4` | - |
| profile | ncu all_fft32 | OK | 0 | 0.1 | `results/official/lab-rtx-5080/20261201-212531/profile/ncu_all_fft32` | - |
| profile | ncu all_fft16 | OK | 0 | 0.1 | `results/official/lab-rtx-5080/20261201-212531/profile/ncu_all_fft16` | - |
| profile | ncu all_spatial32 | OK | 0 | 0.1 | `results/official/lab-rtx-5080/20261201-212531/profile/ncu_all_spatial32` | - |
| profile | ncu all_spatial16 | OK | 0 | 0.1 | `results/official/lab-rtx-5080/20261201-212531/profile/ncu_all_spatial16` | - |
| ablation | all_combined | OK | 0 | 1.4 | `results/official/lab-rtx-5080/20261201-212531/runs/all_combined` | - |
| ablation | resident | OK | 0 | 2.7 | `results/official/lab-rtx-5080/20261201-212531/runs/resident` | - |
| ablation | coalesced | OK | 0 | 2.6 | `results/official/lab-rtx-5080/20261201-212531/runs/coalesced` | - |
| ablation | tiled | OK | 0 | 1.8 | `results/official/lab-rtx-5080/20261201-212531/runs/tiled` | - |
| ablation | zeroskip | OK | 0 | 3.0 | `results/official/lab-rtx-5080/20261201-212531/runs/zeroskip` | - |
| ablation | fft | OK | 0 | 1.1 | `results/official/lab-rtx-5080/20261201-212531/runs/fft` | - |
| ablation | precision | OK | 0 | 2.1 | `results/official/lab-rtx-5080/20261201-212531/runs/precision` | - |
| ablation | block_sweep | OK | 0 | 3.1 | `results/official/lab-rtx-5080/20261201-212531/runs/block_sweep` | - |

Status: OK = exit 0. FAILURES = finished but a verify check failed or a task aborted (see its log.txt).
UNSUPPORTED/OOM_SKIPPED rows inside bench.csv are expected on GPUs without FP8/FP4 or with little memory.

Send back: `results/scratch/official_lab-rtx-5080_20261201-212531.tar.gz` (or this whole folder).
