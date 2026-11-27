#include "util/log.h"

#include <cstdarg>
#include <cstdio>
#include <string>

namespace lenia {

namespace {
FILE* g_log = nullptr;

void vemit(FILE* console, const char* prefix, const char* fmt, va_list ap) {
  char stack_buf[2048];
  va_list ap2;
  va_copy(ap2, ap);
  int n = std::vsnprintf(stack_buf, sizeof(stack_buf), fmt, ap2);
  va_end(ap2);
  std::string msg;
  if (n >= static_cast<int>(sizeof(stack_buf))) {
    msg.resize(static_cast<size_t>(n) + 1);
    std::vsnprintf(&msg[0], msg.size(), fmt, ap);
    msg.resize(static_cast<size_t>(n));
  } else {
    msg = stack_buf;
  }
  std::fprintf(console, "%s%s", prefix, msg.c_str());
  std::fflush(console);
  if (g_log) {
    std::fprintf(g_log, "%s%s", prefix, msg.c_str());
    std::fflush(g_log);
  }
}
}  // namespace

void log_open(const std::string& path) {
  log_close();
  g_log = std::fopen(path.c_str(), "w");
}

void log_close() {
  if (g_log) std::fclose(g_log);
  g_log = nullptr;
}

void log_printf(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  vemit(stdout, "", fmt, ap);
  va_end(ap);
}

void log_warn(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  vemit(stdout, "WARNING: ", fmt, ap);
  va_end(ap);
}

}  // namespace lenia
