// Raw state dumps (.bin), little-endian:
//   char magic[8] = "LENIA01\0"; int32 nx, ny, nc; int32 dtype (0 = float32); int64 step;
//   then nx*ny*nc float32 values, AoS [y][x][c].
// numpy: np.fromfile(p, dtype=np.float32, offset=32).reshape(ny, nx, nc)
#pragma once
#include <cstdint>
#include <string>

#include "core/state.h"

namespace lenia {

constexpr int kStateHeaderBytes = 32;

void save_state(const std::string& path, const HostState& st, int64_t step);
// Returns the step stored in the file. Throws std::runtime_error.
int64_t load_state(const std::string& path, HostState& st);

}  // namespace lenia
