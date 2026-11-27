// Device / host / build information for env.json, CSV identity columns and `lenia info`.
// Hardware-agnostic: everything is queried at runtime, nothing is hard-coded per GPU.
#pragma once
#include <cstddef>
#include <string>

#include "nlohmann/json_fwd.hpp"

namespace lenia {

struct DeviceInfo {
  bool available = false;  // a CUDA device could be queried
  std::string error;       // why not, if !available
  int device_count = 0;
  int device = 0;
  std::string name;
  int cc_major = 0, cc_minor = 0;
  int sm_count = 0;
  size_t total_mem = 0, free_mem = 0;
  int clock_khz = 0, mem_clock_khz = 0, bus_width_bits = 0, l2_bytes = 0;
  int driver_version = 0, runtime_version = 0;  // e.g. 13030
  int cc() const { return cc_major * 10 + cc_minor; }
  double total_mem_gb() const { return static_cast<double>(total_mem) / (1024.0 * 1024.0 * 1024.0); }
};

struct HostInfo {
  std::string cpu_brand;
  int logical_cores = 0;
  std::string os;
};

DeviceInfo query_device_info();  // never throws; check .available
HostInfo query_host_info();

// "Release" etc.; true if the binary is a Release build (warn otherwise).
const char* build_type();
bool is_release_build();
std::string git_hash();  // short hash + "-dirty" when the tree was dirty at configure time

// Output of `nvidia-smi --query-compute-apps=...` (empty if unavailable).
std::string gpu_processes_snapshot();

nlohmann::json build_info_json();
nlohmann::json device_info_json(const DeviceInfo& d);
nlohmann::json host_info_json(const HostInfo& h);

// Short device label for CSV rows, e.g. "NVIDIA GeForce RTX 3050 Laptop GPU" or "none".
std::string device_label(const DeviceInfo& d);

}  // namespace lenia
