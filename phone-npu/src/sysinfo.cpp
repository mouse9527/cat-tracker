#include "sysinfo.h"

#include <dirent.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>

namespace catnpu {
namespace {

std::string RunCmd(const char* cmd) {
  std::string out;
  FILE* p = popen(cmd, "r");
  if (!p) return out;
  char buf[4096];
  size_t n;
  while ((n = fread(buf, 1, sizeof(buf), p)) > 0) out.append(buf, n);
  pclose(p);
  return out;
}

// Value after "key" on the same line, trimmed.
std::string Field(const std::string& text, const std::string& key) {
  size_t pos = text.find(key);
  if (pos == std::string::npos) return "";
  pos += key.size();
  size_t end = text.find('\n', pos);
  std::string v = text.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
  size_t a = v.find_first_not_of(" \t:=");
  size_t b = v.find_last_not_of(" \t\r");
  if (a == std::string::npos) return "";
  return v.substr(a, b - a + 1);
}

std::string ReadLine(const std::string& path) {
  std::ifstream f(path);
  std::string s;
  if (f) std::getline(f, s);
  return s;
}

float MaxCpuTemp() {
  float best = NAN;
  DIR* d = opendir("/sys/class/thermal");
  if (!d) return best;
  while (dirent* e = readdir(d)) {
    if (strncmp(e->d_name, "thermal_zone", 12) != 0) continue;
    std::string base = std::string("/sys/class/thermal/") + e->d_name;
    std::string type = ReadLine(base + "/type");
    std::transform(type.begin(), type.end(), type.begin(), ::tolower);
    if (type.find("cpu") == std::string::npos) continue;
    std::string t = ReadLine(base + "/temp");
    if (t.empty()) continue;
    float c = static_cast<float>(atof(t.c_str())) / 1000.0f;
    if (c <= 0 || c > 150) continue;
    if (std::isnan(best) || c > best) best = c;
  }
  closedir(d);
  return best;
}

}  // namespace

void SysInfo::Start() {
  Refresh();
  th_ = std::thread([this] { Loop(); });
}

void SysInfo::Stop() {
  stop_ = true;
  if (th_.joinable()) th_.join();
}

SysSnapshot SysInfo::Get() {
  std::lock_guard<std::mutex> lk(mu_);
  return snap_;
}

void SysInfo::Loop() {
  while (!stop_) {
    for (int i = 0; i < interval_s_ * 10 && !stop_; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    if (!stop_) Refresh();
  }
}

void SysInfo::Refresh() {
  SysSnapshot s;
  std::string bat = RunCmd("dumpsys battery 2>/dev/null");
  if (!bat.empty()) {
    std::string lv = Field(bat, "level:");
    if (!lv.empty()) s.battery_level = atoi(lv.c_str());
    std::string tp = Field(bat, "temperature:");
    if (!tp.empty()) s.battery_temp_c = static_cast<float>(atof(tp.c_str())) / 10.0f;
    s.plugged = Field(bat, "AC powered:") == "true" || Field(bat, "USB powered:") == "true" ||
                Field(bat, "Wireless powered:") == "true";
  }
  std::string pw = RunCmd("dumpsys power 2>/dev/null | grep -m1 mWakefulness=");
  s.wakefulness = Field(pw, "mWakefulness=");
  std::string idle = RunCmd("dumpsys deviceidle get deep 2>/dev/null");
  idle.erase(std::remove(idle.begin(), idle.end(), '\n'), idle.end());
  s.deep_idle = idle;
  s.cpu_temp_max_c = MaxCpuTemp();
  s.updated_unix = static_cast<long>(time(nullptr));
  std::lock_guard<std::mutex> lk(mu_);
  snap_ = s;
}

}  // namespace catnpu
