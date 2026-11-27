# Overview of Work Plan

**Life simulation**: Lenia aquarium: 2D grid, continuous grid values, discrete time step, complex multiple rings kernel, three value channels. 

**Code**: C/C++ CUDA only. If Python is to be use, it should be use for analysis only. All outputs/results/measurements should be produce from C/C++ CUDA program only.

**Simplicity**: Keep the project simple, use native C/C++ and CUDA, keep dependencies minimal, single-header libraries can be use as needed for utilities.

## GPU Optimizations

- CPU (1st baseline)
- Naive GPU kernel (2nd baseline)
- [New] Convolution optimization using cuFFT (cuBLAS) (replaces spatial convolution with circular convolution)
- [Poysian] Shared-memory tiled 2D convolution
- [Hikaru] Warp-coherent zero-weight skipping
- [Wan] Persistent VRAM residency (Remove redundant Host <-> Device transfers)
- [Wan] Coalesced Memory Access
- [Hikaru] FP32/FP16/FP8/FP4 precision compilation

## Benchmarking Methodologies

- Variable: GPU optimization knob (on/off, 0 -> 100, etc.)
- Control: Scenario (use the same preset on all simulations)
- Output: Simulation time / FPS (omit for prerender) / etc.

## Others

- Benchmark utilities (GIF rendering, scene selection, csv output)
- Profiling (NVTX, ncu/nsys)
