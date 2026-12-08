#include "log.h"

#include <sys/stat.h>

#include <cstdio>
#include <ctime>
#include <mutex>
#include <sys/time.h>

namespace catnpu {
namespace {

std::mutex g_mu;
FILE* g_file = nullptr;
std::string g_path;
size_t g_max_bytes = 0;
LogLevel g_level = LogLevel::Info;

const char* Tag(LogLevel l) {
  switch (l) {
    case LogLevel::Error:
      return "E";
    case LogLevel::Warn:
      return "W";
    case LogLevel::Info:
      return "I";
    case LogLevel::Debug:
      return "D";
  }
  return "?";
}

void RotateLocked() {
  if (g_path.empty() || g_max_bytes == 0 || g_file == nullptr) return;
  long pos = ftell(g_file);
  if (pos < 0 || static_cast<size_t>(pos) < g_max_bytes) return;
  fclose(g_file);
  std::string old = g_path + ".1";
  rename(g_path.c_str(), old.c_str());
  g_file = fopen(g_path.c_str(), "a");
}

}  // namespace

void LogInit(const std::string& path, size_t max_bytes, LogLevel level) {
  std::lock_guard<std::mutex> lk(g_mu);
  g_level = level;
  g_max_bytes = max_bytes;
  g_path = path;
  if (g_file && g_file != stderr) fclose(g_file);
  g_file = nullptr;
  if (!path.empty()) g_file = fopen(path.c_str(), "a");
}

void LogV(LogLevel level, const char* fmt, va_list args) {
  if (static_cast<int>(level) > static_cast<int>(g_level)) return;
  char msg[2048];
  vsnprintf(msg, sizeof(msg), fmt, args);
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  struct tm tm;
  localtime_r(&tv.tv_sec, &tm);
  char ts[32];
  strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M:%S", &tm);

  std::lock_guard<std::mutex> lk(g_mu);
  FILE* f = g_file ? g_file : stderr;
  fprintf(f, "%s.%03ld %s %s\n", ts, static_cast<long>(tv.tv_usec / 1000), Tag(level), msg);
  fflush(f);
  RotateLocked();
}

void Log(LogLevel level, const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  LogV(level, fmt, ap);
  va_end(ap);
}

}  // namespace catnpu
