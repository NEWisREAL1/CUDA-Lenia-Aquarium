#include "util/device_info.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>

#include "build_info.h"
#include "nlohmann/json.hpp"

#if defined(_WIN32)
#include <intrin.h>
#include <windows.h>
#define LENIA_POPEN _popen
#define LENIA_PCLOSE _pclose
#else
#include <sys/utsname.h>
#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif
#define LENIA_POPEN popen
#define LENIA_PCLOSE pclose
#endif

namespace lenia {

DeviceInfo query_device_info() {
  DeviceInfo d;
  cudaError_t e = cudaGetDeviceCount(&d.device_count);
  if (e != cudaSuccess || d.device_count == 0) {
    d.error = e != cudaSuccess ? cudaGetErrorString(e) : "no CUDA device";
    cudaGetLastError();
    return d;
  }
  cudaGetDevice(&d.device);
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, d.device) != cudaSuccess) {
    d.error = "cudaGetDeviceProperties failed";
    cudaGetLastError();
    return d;
  }
  d.available = true;
  d.name = p.name;
  d.cc_major = p.major;
  d.cc_minor = p.minor;
  d.sm_count = p.multiProcessorCount;
  d.bus_width_bits = p.memoryBusWidth;
  d.l2_bytes = p.l2CacheSize;
  // CUDA 13 removed clockRate/memoryClockRate from cudaDeviceProp; use attributes.
  cudaDeviceGetAttribute(&d.clock_khz, cudaDevAttrClockRate, d.device);
  cudaDeviceGetAttribute(&d.mem_clock_khz, cudaDevAttrMemoryClockRate, d.device);
  cudaMemGetInfo(&d.free_mem, &d.total_mem);
  cudaDriverGetVersion(&d.driver_version);
  cudaRuntimeGetVersion(&d.runtime_version);
  cudaGetLastError();
  return d;
}

static std::string trim(std::string s) {
  size_t a = s.find_first_not_of(" \t\r\n");
  size_t b = s.find_last_not_of(" \t\r\n");
  return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

static std::string cpu_brand_string() {
#if defined(_WIN32) || defined(__x86_64__) || defined(__i386__)
  unsigned int regs[12] = {0};
#if defined(_WIN32)
  int r[4];
  __cpuid(r, 0x80000000);
  if (static_cast<unsigned>(r[0]) < 0x80000004u) return "unknown";
  for (int i = 0; i < 3; ++i) {
    __cpuid(r, 0x80000002 + i);
    std::memcpy(regs + 4 * i, r, sizeof(r));
  }
#else
  unsigned int a, b, c, d;
  if (!__get_cpuid(0x80000000, &a, &b, &c, &d) || a < 0x80000004u) return "unknown";
  for (unsigned i = 0; i < 3; ++i) {
    __get_cpuid(0x80000002 + i, &a, &b, &c, &d);
    regs[4 * i + 0] = a;
    regs[4 * i + 1] = b;
    regs[4 * i + 2] = c;
    regs[4 * i + 3] = d;
  }
#endif
  char brand[49] = {0};
  std::memcpy(brand, regs, 48);
  return trim(brand);
#else
  std::ifstream f("/proc/cpuinfo");
  std::string line;
  while (std::getline(f, line))
    if (line.rfind("model name", 0) == 0 || line.rfind("Model", 0) == 0) return trim(line.substr(line.find(':') + 1));
  return "unknown";
#endif
}

static std::string os_string() {
#if defined(_WIN32)
  using RtlGetVersionFn = LONG(WINAPI*)(PRTL_OSVERSIONINFOW);
  HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
  if (ntdll) {
    auto fn = reinterpret_cast<RtlGetVersionFn>(reinterpret_cast<void*>(GetProcAddress(ntdll, "RtlGetVersion")));
    RTL_OSVERSIONINFOW v{};
    v.dwOSVersionInfoSize = sizeof(v);
    if (fn && fn(&v) == 0)
      return "Windows " + std::to_string(v.dwMajorVersion) + "." + std::to_string(v.dwMinorVersion) + " build " +
             std::to_string(v.dwBuildNumber);
  }
  return "Windows";
#else
  struct utsname u;
  if (uname(&u) == 0) return std::string(u.sysname) + " " + u.release + " " + u.machine;
  return "Unix";
#endif
}

HostInfo query_host_info() {
  HostInfo h;
  h.cpu_brand = cpu_brand_string();
  h.logical_cores = static_cast<int>(std::thread::hardware_concurrency());
  h.os = os_string();
  return h;
}

const char* build_type() { return LENIA_BUILD_TYPE; }

bool is_release_build() {
#if defined(NDEBUG)
  return true;
#else
  return false;
#endif
}

std::string git_hash() {
  std::string h = LENIA_GIT_HASH;
  if (std::string(LENIA_GIT_STATE) == "dirty") h += "-dirty";
  return h;
}

std::string gpu_processes_snapshot() {
  const char* cmd =
      "nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1";
  FILE* p = LENIA_POPEN(cmd, "r");
  if (!p) return "";
  std::string out;
  char buf[512];
  while (std::fgets(buf, sizeof(buf), p)) out += buf;
  LENIA_PCLOSE(p);
  return trim(out);
}

nlohmann::json build_info_json() {
  return {{"git_hash", LENIA_GIT_HASH},
          {"git_state", LENIA_GIT_STATE},
          {"build_type", LENIA_BUILD_TYPE},
          {"ndebug", is_release_build()},
          {"cxx_compiler", LENIA_CXX_COMPILER},
          {"cxx_flags", LENIA_CXX_FLAGS},
          {"cuda_compiler", LENIA_CUDA_COMPILER},
          {"cuda_flags", LENIA_CUDA_FLAGS},
          {"cuda_archs", LENIA_CUDA_ARCHS},
          {"cuda_toolkit", LENIA_CUDA_TOOLKIT},
          {"system", LENIA_SYSTEM},
          {"generator", LENIA_GENERATOR}};
}

nlohmann::json device_info_json(const DeviceInfo& d) {
  if (!d.available) return {{"available", false}, {"error", d.error}};
  return {{"available", true},
          {"device_count", d.device_count},
          {"device", d.device},
          {"name", d.name},
          {"compute_capability", std::to_string(d.cc_major) + "." + std::to_string(d.cc_minor)},
          {"sm_count", d.sm_count},
          {"total_mem_mib", d.total_mem >> 20},
          {"free_mem_mib_at_start", d.free_mem >> 20},
          {"clock_mhz", d.clock_khz / 1000},
          {"mem_clock_mhz", d.mem_clock_khz / 1000},
          {"bus_width_bits", d.bus_width_bits},
          {"l2_kib", d.l2_bytes >> 10},
          {"driver_version", d.driver_version},
          {"runtime_version", d.runtime_version}};
}

nlohmann::json host_info_json(const HostInfo& h) {
  return {{"cpu", h.cpu_brand}, {"logical_cores", h.logical_cores}, {"os", h.os}};
}

std::string device_label(const DeviceInfo& d) { return d.available ? d.name : "none"; }

}  // namespace lenia
