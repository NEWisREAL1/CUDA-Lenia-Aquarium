#include "util/state_io.h"

#include <cstring>
#include <fstream>
#include <stdexcept>

namespace lenia {

namespace {
struct Header {
  char magic[8];
  int32_t nx, ny, nc, dtype;
  int64_t step;
};
static_assert(sizeof(Header) == kStateHeaderBytes, "state header must be 32 bytes");
const char kMagic[8] = {'L', 'E', 'N', 'I', 'A', '0', '1', '\0'};
}  // namespace

void save_state(const std::string& path, const HostState& st, int64_t step) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write '" + path + "'");
  Header h{};
  std::memcpy(h.magic, kMagic, 8);
  h.nx = st.nx;
  h.ny = st.ny;
  h.nc = st.nc;
  h.dtype = 0;
  h.step = step;
  f.write(reinterpret_cast<const char*>(&h), sizeof(h));
  f.write(reinterpret_cast<const char*>(st.data.data()), static_cast<std::streamsize>(st.data.size() * sizeof(float)));
  if (!f) throw std::runtime_error("write failed for '" + path + "'");
}

int64_t load_state(const std::string& path, HostState& st) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open '" + path + "'");
  Header h{};
  f.read(reinterpret_cast<char*>(&h), sizeof(h));
  if (!f || std::memcmp(h.magic, kMagic, 8) != 0) throw std::runtime_error("'" + path + "' is not a LENIA01 state file");
  if (h.dtype != 0 || h.nc != kNumChannels || h.nx <= 0 || h.ny <= 0)
    throw std::runtime_error("'" + path + "': unsupported header");
  st.resize(h.nx, h.ny);
  f.read(reinterpret_cast<char*>(st.data.data()), static_cast<std::streamsize>(st.data.size() * sizeof(float)));
  if (!f) throw std::runtime_error("'" + path + "': truncated data");
  return h.step;
}

}  // namespace lenia
