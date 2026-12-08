// cat-npu-server: resident YOLOv8 inference service for the phone NPU.
//
//   POST /infer    body = H*W*3 uint8 NHWC (RGB) -> 480 bytes float32 [20,6]
//                  (Frigate detection rows; ?format=json for humans)
//   GET  /healthz  runs one real inference on a blank frame; JSON with
//                  latency, temperatures, battery, screen/doze state, version
//   GET  /version
//
// Runs as the adb shell user.  Started detached from the adb session
// (setsid nohup, or --daemon) so adb disconnects do not kill it.
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "engine.h"
#include "httplib.h"
#include "log.h"
#include "postprocess.h"
#include "sysinfo.h"

#ifndef CAT_NPU_VERSION
#define CAT_NPU_VERSION "dev"
#endif

using namespace catnpu;

namespace {

struct Args {
  std::string model;
  bool fake = false;
  int fake_latency_ms = 0;
  QnnOptions qnn;
  std::string host = "0.0.0.0";
  int port = 18080;
  int threads = 4;
  float score_threshold = 0.4f;
  float iou_threshold = 0.4f;
  std::vector<int> classes;
  std::string log_path;
  int log_max_mb = 5;
  std::string log_level = "info";
  std::string pidfile;
  bool daemon = false;
  std::string token;
  std::vector<int> cpus;
  int sysinfo_interval_s = 30;
};

void Usage() {
  fprintf(stderr,
          "cat-npu-server %s\n"
          "  --model PATH            HTP context binary (required unless --fake)\n"
          "  --fake                  synthetic engine (CI / tests)\n"
          "  --fake-latency-ms N\n"
          "  --backend-lib PATH      default libQnnHtp.so\n"
          "  --system-lib PATH       default libQnnSystem.so\n"
          "  --graph NAME            default: first graph\n"
          "  --perf off|balanced|high|burst   default high\n"
          "  --host ADDR --port N    default 0.0.0.0:18080\n"
          "  --threads N             HTTP worker threads (default 4)\n"
          "  --score-threshold F --iou F      default 0.4 / 0.4\n"
          "  --classes 0,15,...      keep only these COCO-80 class ids\n"
          "  --log PATH --log-max-mb N --log-level error|warn|info|debug\n"
          "  --pidfile PATH --daemon\n"
          "  --token T               require header X-Cat-Npu-Token: T\n"
          "                          (default: $CAT_NPU_TOKEN, keeps it out of ps)\n"
          "  --cpus 0,1,2,3          pin the process to these CPUs\n",
          CAT_NPU_VERSION);
}

std::vector<int> ParseInts(const std::string& s) {
  std::vector<int> v;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) v.push_back(atoi(item.c_str()));
  }
  return v;
}

bool ParseArgs(int argc, char** argv, Args* a) {
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    auto next = [&](std::string* out) {
      if (i + 1 >= argc) return false;
      *out = argv[++i];
      return true;
    };
    std::string v;
    if (k == "--fake") a->fake = true;
    else if (k == "--daemon") a->daemon = true;
    else if (k == "--version") {
      printf("%s\n", CAT_NPU_VERSION);
      exit(0);
    } else if (k == "-h" || k == "--help") {
      Usage();
      exit(0);
    } else if (!next(&v)) {
      fprintf(stderr, "missing value for %s\n", k.c_str());
      return false;
    } else if (k == "--model") a->model = v;
    else if (k == "--fake-latency-ms") a->fake_latency_ms = atoi(v.c_str());
    else if (k == "--backend-lib") a->qnn.backend_lib = v;
    else if (k == "--system-lib") a->qnn.system_lib = v;
    else if (k == "--graph") a->qnn.graph_name = v;
    else if (k == "--perf") a->qnn.perf_mode = v;
    else if (k == "--host") a->host = v;
    else if (k == "--port") a->port = atoi(v.c_str());
    else if (k == "--threads") a->threads = std::max(1, atoi(v.c_str()));
    else if (k == "--score-threshold") a->score_threshold = static_cast<float>(atof(v.c_str()));
    else if (k == "--iou") a->iou_threshold = static_cast<float>(atof(v.c_str()));
    else if (k == "--classes") a->classes = ParseInts(v);
    else if (k == "--log") a->log_path = v;
    else if (k == "--log-max-mb") a->log_max_mb = atoi(v.c_str());
    else if (k == "--log-level") a->log_level = v;
    else if (k == "--pidfile") a->pidfile = v;
    else if (k == "--token") a->token = v;
    else if (k == "--cpus") a->cpus = ParseInts(v);
    else if (k == "--sysinfo-interval") a->sysinfo_interval_s = std::max(5, atoi(v.c_str()));
    else {
      fprintf(stderr, "unknown option %s\n", k.c_str());
      return false;
    }
  }
  if (a->token.empty()) {
    const char* t = getenv("CAT_NPU_TOKEN");
    if (t) a->token = t;
  }
  if (!a->fake && a->model.empty()) {
    fprintf(stderr, "--model is required (or --fake)\n");
    return false;
  }
  return true;
}

LogLevel ParseLevel(const std::string& s) {
  if (s == "error") return LogLevel::Error;
  if (s == "warn") return LogLevel::Warn;
  if (s == "debug") return LogLevel::Debug;
  return LogLevel::Info;
}

void Daemonize() {
  pid_t p = fork();
  if (p < 0) exit(1);
  if (p > 0) _exit(0);
  setsid();
  p = fork();
  if (p < 0) exit(1);
  if (p > 0) _exit(0);
  int fd = open("/dev/null", O_RDWR);
  if (fd >= 0) {
    dup2(fd, 0);
    dup2(fd, 1);
    dup2(fd, 2);
    if (fd > 2) close(fd);
  }
}

// The pidfile is written only once this instance owns the port and the
// engine works, and removed only if it still holds our pid: a second instance
// that fails to start must never clobber or delete the running one's pidfile.
void WritePidfile(const std::string& path) {
  if (path.empty()) return;
  std::string tmp = path + ".tmp";
  FILE* f = fopen(tmp.c_str(), "w");
  if (!f || fprintf(f, "%d\n", (int)getpid()) < 0 || fclose(f) != 0 ||
      rename(tmp.c_str(), path.c_str()) != 0) {
    LOGW("cannot write pidfile %s", path.c_str());
  }
}

void RemoveOwnPidfile(const std::string& path) {
  if (path.empty()) return;
  FILE* f = fopen(path.c_str(), "r");
  if (!f) return;
  int pid = 0;
  int n = fscanf(f, "%d", &pid);
  fclose(f);
  if (n == 1 && pid == (int)getpid()) unlink(path.c_str());
}

double NowMs() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

std::string Fmt(double v, int prec = 2) {
  if (std::isnan(v)) return "null";
  char b[64];
  snprintf(b, sizeof(b), "%.*f", prec, v);
  return b;
}

std::string JsonEscape(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') {
      o += '\\';
      o += c;
    } else if (static_cast<unsigned char>(c) < 0x20) {
      o += ' ';
    } else {
      o += c;
    }
  }
  return o;
}

// Serialises engine access and keeps simple latency statistics.
class Service {
 public:
  Service(std::unique_ptr<Engine> e, PostprocessConfig pp)
      : engine_(std::move(e)), pp_(std::move(pp)) {
    pp_.input_width = engine_->input_width();
    pp_.input_height = engine_->input_height();
    blank_.assign(static_cast<size_t>(pp_.input_width) * pp_.input_height * 3, 114);
    start_ms_ = NowMs();
  }

  size_t input_bytes() const { return blank_.size(); }
  const PostprocessConfig& pp() const { return pp_; }
  Engine& engine() { return *engine_; }

  // Returns false on engine error.
  bool Infer(const uint8_t* nhwc, float thr, float* out, double* npu_ms, int* kept,
             std::string* err) {
    PostprocessConfig cfg = pp_;
    if (thr >= 0) cfg.score_threshold = thr;
    std::vector<TensorView> outs;
    PostprocessStats st;
    std::lock_guard<std::mutex> lk(mu_);
    double t0 = NowMs();
    bool ok = engine_->Run(nhwc, &outs, err);
    double t1 = NowMs();
    if (ok) ok = Postprocess(outs, cfg, out, &st, err);
    *npu_ms = t1 - t0;
    *kept = st.kept;
    if (ok) {
      lat_.push_back(t1 - t0);
      if (lat_.size() > 1000) lat_.pop_front();
    }
    return ok;
  }

  bool InferBlank(double* ms, std::string* err) {
    float out[kMaxDetections * kDetectionCols];
    int kept = 0;
    return Infer(blank_.data(), -1, out, ms, &kept, err);
  }

  void Percentiles(double* p50, double* p95) {
    std::lock_guard<std::mutex> lk(mu_);
    if (lat_.empty()) {
      *p50 = *p95 = NAN;
      return;
    }
    std::vector<double> v(lat_.begin(), lat_.end());
    std::sort(v.begin(), v.end());
    *p50 = v[v.size() / 2];
    *p95 = v[std::min(v.size() - 1, static_cast<size_t>(v.size() * 0.95))];
  }

  double uptime_s() const { return (NowMs() - start_ms_) / 1000.0; }

  std::atomic<uint64_t> requests{0};
  std::atomic<uint64_t> errors{0};
  std::mutex err_mu;
  std::string last_error;

 private:
  std::unique_ptr<Engine> engine_;
  PostprocessConfig pp_;
  std::vector<uint8_t> blank_;
  std::mutex mu_;
  std::deque<double> lat_;
  double start_ms_ = 0;
};

}  // namespace

int main(int argc, char** argv) {
  Args args;
  if (!ParseArgs(argc, argv, &args)) {
    Usage();
    return 64;
  }
  if (args.daemon) Daemonize();

  signal(SIGPIPE, SIG_IGN);
  signal(SIGHUP, SIG_IGN);  // belt and braces next to setsid: adb hang-ups must not kill us

  LogInit(args.log_path, static_cast<size_t>(args.log_max_mb) * 1024 * 1024,
          ParseLevel(args.log_level));
  LOGI("cat-npu-server %s starting, pid %d", CAT_NPU_VERSION, (int)getpid());

  if (!args.cpus.empty()) {
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c : args.cpus) CPU_SET(c, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0)
      LOGW("sched_setaffinity failed: %s", strerror(errno));
  }

  // Block termination signals in every thread; a dedicated thread waits for
  // them and stops the server cleanly.
  sigset_t sigs;
  sigemptyset(&sigs);
  sigaddset(&sigs, SIGTERM);
  sigaddset(&sigs, SIGINT);
  pthread_sigmask(SIG_BLOCK, &sigs, nullptr);

  // Claim the port before touching the NPU: if another instance is still
  // running (e.g. an old binary after an upgrade) we exit here without
  // loading a second context or touching its pidfile.
  httplib::Server server;
  const int nthreads = args.threads;
  server.new_task_queue = [nthreads] { return new httplib::ThreadPool(nthreads); };
  server.set_payload_max_length(32u << 20);
  server.set_keep_alive_max_count(1000000);
  server.set_keep_alive_timeout(60);
  server.set_read_timeout(5, 0);
  server.set_write_timeout(5, 0);
  server.set_tcp_nodelay(true);
  // httplib's default sets SO_REUSEPORT on Linux/Android, which would let a
  // second instance bind the same port and silently share traffic with the
  // old one.  SO_REUSEADDR only: restart after exit works, double start fails.
  server.set_socket_options([](socket_t sock) {
    int opt = 1;
    setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const void*>(&opt), sizeof(opt));
  });
  if (!server.bind_to_port(args.host, args.port)) {
    LOGE("cannot bind %s:%d (%s) - another instance running?", args.host.c_str(), args.port,
         strerror(errno));
    return 4;
  }

  std::unique_ptr<Engine> engine;
  std::string err;
  double t0 = NowMs();
  if (args.fake) {
    FakeOptions fo;
    fo.latency_ms = args.fake_latency_ms;
    engine = CreateFakeEngine(fo);
  } else {
#ifdef CAT_NPU_WITH_QNN
    args.qnn.model_path = args.model;
    args.qnn.log_level = args.log_level == "debug" ? 3 : 2;
    engine = CreateQnnEngine(args.qnn, &err);
#else
    err = "built without QNN support (use --fake)";
#endif
  }
  if (!engine) {
    LOGE("engine init failed: %s", err.c_str());
    return 2;
  }
  LOGI("engine ready in %.1f ms: %s", NowMs() - t0, engine->description().c_str());

  PostprocessConfig pp;
  pp.score_threshold = args.score_threshold;
  pp.iou_threshold = args.iou_threshold;
  pp.allowed_classes = args.classes;
  Service svc(std::move(engine), pp);

  // Warm-up so the first real request does not pay one-off costs.
  for (int i = 0; i < 3; ++i) {
    double ms;
    if (!svc.InferBlank(&ms, &err)) {
      LOGE("warm-up inference failed: %s", err.c_str());
      return 3;
    }
    LOGI("warm-up %d: %.2f ms", i, ms);
  }

  SysInfo sysinfo(args.sysinfo_interval_s);
  sysinfo.Start();

  auto authorized = [&](const httplib::Request& req, httplib::Response& res) {
    if (args.token.empty() || req.get_header_value("X-Cat-Npu-Token") == args.token) return true;
    res.status = 401;
    res.set_content("unauthorized\n", "text/plain");
    return false;
  };

  server.Post("/infer", [&](const httplib::Request& req, httplib::Response& res) {
    if (!authorized(req, res)) return;
    svc.requests++;
    double t_start = NowMs();
    if (req.body.size() != svc.input_bytes()) {
      svc.errors++;
      res.status = 400;
      res.set_content("body must be " + std::to_string(svc.input_bytes()) + " bytes (" +
                          std::to_string(svc.pp().input_height) + "x" +
                          std::to_string(svc.pp().input_width) + "x3 uint8 NHWC), got " +
                          std::to_string(req.body.size()) + "\n",
                      "text/plain");
      return;
    }
    float thr = -1;
    if (req.has_param("thr")) thr = static_cast<float>(atof(req.get_param_value("thr").c_str()));
    float out[kMaxDetections * kDetectionCols];
    double npu_ms = 0;
    int kept = 0;
    std::string e;
    if (!svc.Infer(reinterpret_cast<const uint8_t*>(req.body.data()), thr, out, &npu_ms, &kept,
                   &e)) {
      svc.errors++;
      {
        std::lock_guard<std::mutex> lk(svc.err_mu);
        svc.last_error = e;
      }
      LOGE("inference failed: %s", e.c_str());
      res.status = 500;
      res.set_content(e + "\n", "text/plain");
      return;
    }
    res.set_header("X-Npu-Ms", Fmt(npu_ms, 3));
    res.set_header("X-Infer-Ms", Fmt(NowMs() - t_start, 3));
    res.set_header("X-Detections", std::to_string(kept));
    if (req.get_param_value("format") == "json") {
      std::string j = "{\"npu_ms\":" + Fmt(npu_ms, 3) + ",\"detections\":[";
      for (int i = 0; i < kept; ++i) {
        const float* r = out + i * kDetectionCols;
        if (i) j += ",";
        j += "{\"class\":" + std::to_string(static_cast<int>(r[0])) + ",\"score\":" +
             Fmt(r[1], 4) + ",\"box_yxyx\":[" + Fmt(r[2], 4) + "," + Fmt(r[3], 4) + "," +
             Fmt(r[4], 4) + "," + Fmt(r[5], 4) + "]}";
      }
      j += "]}\n";
      res.set_content(j, "application/json");
      return;
    }
    res.set_content(reinterpret_cast<const char*>(out), sizeof(out), "application/octet-stream");
  });

  server.Get("/healthz", [&](const httplib::Request& req, httplib::Response& res) {
    if (!authorized(req, res)) return;
    double ms = NAN;
    std::string e;
    bool ok = svc.InferBlank(&ms, &e);
    if (!ok) {
      svc.errors++;
      std::lock_guard<std::mutex> lk(svc.err_mu);
      svc.last_error = e;
    }
    double p50, p95;
    svc.Percentiles(&p50, &p95);
    SysSnapshot s = sysinfo.Get();
    std::string last;
    {
      std::lock_guard<std::mutex> lk(svc.err_mu);
      last = svc.last_error;
    }
    std::string j = "{";
    j += "\"ok\":" + std::string(ok ? "true" : "false");
    j += ",\"version\":\"" + std::string(CAT_NPU_VERSION) + "\"";
    j += ",\"engine\":\"" + JsonEscape(svc.engine().description()) + "\"";
    j += ",\"pid\":" + std::to_string(static_cast<int>(getpid()));
    j += ",\"uptime_s\":" + Fmt(svc.uptime_s(), 1);
    j += ",\"infer_ms\":" + Fmt(ms, 3);
    j += ",\"npu_p50_ms\":" + Fmt(p50, 3);
    j += ",\"npu_p95_ms\":" + Fmt(p95, 3);
    j += ",\"requests\":" + std::to_string(svc.requests.load());
    j += ",\"errors\":" + std::to_string(svc.errors.load());
    j += ",\"last_error\":\"" + JsonEscape(last) + "\"";
    j += ",\"battery_level\":" + std::to_string(s.battery_level);
    j += ",\"battery_temp_c\":" + Fmt(s.battery_temp_c, 1);
    j += ",\"plugged\":" + std::string(s.plugged ? "true" : "false");
    j += ",\"cpu_temp_max_c\":" + Fmt(s.cpu_temp_max_c, 1);
    j += ",\"wakefulness\":\"" + JsonEscape(s.wakefulness) + "\"";
    j += ",\"deep_idle\":\"" + JsonEscape(s.deep_idle) + "\"";
    j += ",\"input\":[" + std::to_string(svc.pp().input_height) + "," +
         std::to_string(svc.pp().input_width) + ",3]";
    j += "}\n";
    res.status = ok ? 200 : 503;
    res.set_content(j, "application/json");
  });

  server.Get("/version", [](const httplib::Request&, httplib::Response& res) {
    res.set_content(std::string(CAT_NPU_VERSION) + "\n", "text/plain");
  });

  std::thread sig_thread([&] {
    int sig = 0;
    sigwait(&sigs, &sig);
    LOGI("signal %d, shutting down", sig);
    server.stop();
  });
  sig_thread.detach();

  WritePidfile(args.pidfile);
  LOGI("listening on %s:%d", args.host.c_str(), args.port);
  bool ok = server.listen_after_bind();
  if (!ok) LOGE("listen on %s:%d failed: %s", args.host.c_str(), args.port, strerror(errno));
  sysinfo.Stop();
  RemoveOwnPidfile(args.pidfile);
  LOGI("exited");
  return ok ? 0 : 4;
}
