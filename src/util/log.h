// Console + log.txt tee. log_printf(...) prints to stdout and, once opened, to the log file.
#pragma once
#include <string>

namespace lenia {

void log_open(const std::string& path);
void log_close();
#if defined(__GNUC__)
__attribute__((format(printf, 1, 2)))
#endif
void log_printf(const char* fmt, ...);
#if defined(__GNUC__)
__attribute__((format(printf, 1, 2)))
#endif
void log_warn(const char* fmt, ...);  // same as log_printf, prefixed with "WARNING: "

}  // namespace lenia
