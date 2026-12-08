// Minimal thread-safe logger: stderr, or a file rotated at a size limit
// (path -> path.1).  The phone has no log daemon we can rely on.
#pragma once

#include <cstdarg>
#include <string>

namespace catnpu {

enum class LogLevel { Error = 1, Warn = 2, Info = 3, Debug = 4 };

void LogInit(const std::string& path, size_t max_bytes, LogLevel level);
void LogV(LogLevel level, const char* fmt, va_list args);
void Log(LogLevel level, const char* fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;

}  // namespace catnpu

#define LOGE(...) ::catnpu::Log(::catnpu::LogLevel::Error, __VA_ARGS__)
#define LOGW(...) ::catnpu::Log(::catnpu::LogLevel::Warn, __VA_ARGS__)
#define LOGI(...) ::catnpu::Log(::catnpu::LogLevel::Info, __VA_ARGS__)
#define LOGD(...) ::catnpu::Log(::catnpu::LogLevel::Debug, __VA_ARGS__)
