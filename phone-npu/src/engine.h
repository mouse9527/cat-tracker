// Inference engine interface.  QnnEngine runs the HTP context binary on the
// phone; FakeEngine produces deterministic synthetic outputs so the HTTP
// server and the gateway can be tested in CI without a phone.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "postprocess.h"

namespace catnpu {

class Engine {
 public:
  virtual ~Engine() = default;

  // Model input size (pixels).  The request body is height*width*3 uint8 NHWC.
  virtual int input_width() const = 0;
  virtual int input_height() const = 0;
  virtual std::string description() const = 0;

  // Runs one inference.  `nhwc` holds input_height*input_width*3 bytes.  On
  // success `outputs` views engine-owned buffers that stay valid until the next
  // call (callers serialise calls).
  virtual bool Run(const uint8_t* nhwc, std::vector<TensorView>* outputs, std::string* err) = 0;
};

struct QnnOptions {
  std::string backend_lib = "libQnnHtp.so";
  std::string system_lib = "libQnnSystem.so";
  std::string model_path;
  std::string graph_name;        // empty = first graph in the binary
  std::string perf_mode = "high";  // off | balanced | high | burst
  int log_level = 2;               // 1 error, 2 warn, 3 info, 4 verbose
};

// Defined in qnn_engine.cpp (only when built with CAT_NPU_WITH_QNN).
std::unique_ptr<Engine> CreateQnnEngine(const QnnOptions& opts, std::string* err);

struct FakeOptions {
  int width = 640;
  int height = 640;
  int latency_ms = 0;
};
std::unique_ptr<Engine> CreateFakeEngine(const FakeOptions& opts);

}  // namespace catnpu
