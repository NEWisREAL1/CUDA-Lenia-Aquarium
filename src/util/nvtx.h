// NVTX ranges for nsys/ncu timelines. No-op unless built with CMake option LENIA_NVTX=ON
// (default), which defines LENIA_USE_NVTX.
//   { LENIA_NVTX("conv"); ... }   // range covers the enclosing scope
#pragma once

#if defined(LENIA_USE_NVTX) && LENIA_USE_NVTX
#include <nvtx3/nvToolsExt.h>
namespace lenia {
class NvtxRange {
 public:
  explicit NvtxRange(const char* name) { nvtxRangePushA(name); }
  ~NvtxRange() { nvtxRangePop(); }
  NvtxRange(const NvtxRange&) = delete;
  NvtxRange& operator=(const NvtxRange&) = delete;
};
}  // namespace lenia
#define LENIA_NVTX_CAT2(a, b) a##b
#define LENIA_NVTX_CAT(a, b) LENIA_NVTX_CAT2(a, b)
#define LENIA_NVTX(name) ::lenia::NvtxRange LENIA_NVTX_CAT(_nvtx_range_, __LINE__)(name)
#else
#define LENIA_NVTX(name) ((void)0)
#endif
