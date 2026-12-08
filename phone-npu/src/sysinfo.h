// Device telemetry for /healthz: battery, temperatures, screen / doze state.
// Refreshed by a background thread (dumpsys is too slow to call per request).
#pragma once

#include <atomic>
#include <cmath>
#include <mutex>
#include <string>
#include <thread>

namespace catnpu {

struct SysSnapshot {
  int battery_level = -1;
  float battery_temp_c = NAN;
  bool plugged = false;
  float cpu_temp_max_c = NAN;
  std::string wakefulness;  // Awake / Asleep / Dozing (dumpsys power)
  std::string deep_idle;    // ACTIVE / IDLE / ... (dumpsys deviceidle get deep)
  long updated_unix = 0;
};

class SysInfo {
 public:
  explicit SysInfo(int interval_s) : interval_s_(interval_s) {}
  ~SysInfo() { Stop(); }
  void Start();
  void Stop();
  SysSnapshot Get();

 private:
  void Loop();
  void Refresh();

  int interval_s_;
  std::atomic<bool> stop_{false};
  std::thread th_;
  std::mutex mu_;
  SysSnapshot snap_;
};

}  // namespace catnpu
