// Deterministic stand-in for the NPU, used by CI.  It mimics the split-export model's
// quantized two-output layout (boxes [1,4,8400] u8, scores [1,80,8400] u8) and
// always "sees" one cat (class 15, 0.9) and one person (class 0, 0.6), plus a
// 0.2 dog that must be dropped by the score threshold.
#include <chrono>
#include <thread>

#include "engine.h"

namespace catnpu {
namespace {

constexpr uint32_t kAnchors = 8400;
constexpr uint32_t kClasses = 80;

class FakeEngine : public Engine {
 public:
  explicit FakeEngine(const FakeOptions& o) : opts_(o) {
    boxes_.assign(4 * kAnchors, 0);
    scores_.assign(kClasses * kAnchors, 0);
    // boxes scale 2.5 px, scores scale 1/255 (offset 0), like the PoC export.
    Put(100, 15, 320, 320, 200, 160, 0.9f);  // cat
    Put(200, 0, 100, 100, 50, 100, 0.6f);    // person
    Put(300, 16, 500, 500, 40, 40, 0.2f);    // dog, below threshold
    Put(101, 15, 322, 320, 200, 160, 0.8f);  // duplicate cat, removed by NMS
  }

  int input_width() const override { return opts_.width; }
  int input_height() const override { return opts_.height; }
  std::string description() const override { return "fake"; }

  bool Run(const uint8_t*, std::vector<TensorView>* outputs, std::string*) override {
    if (opts_.latency_ms > 0)
      std::this_thread::sleep_for(std::chrono::milliseconds(opts_.latency_ms));
    outputs->clear();
    TensorView b;
    b.data = boxes_.data();
    b.dtype = DType::U8;
    b.scale = 2.5f;
    b.offset = 0;
    b.dims = {1, 4, kAnchors};
    b.name = "boxes";
    TensorView s;
    s.data = scores_.data();
    s.dtype = DType::U8;
    s.scale = 1.0f / 255.0f;
    s.offset = 0;
    s.dims = {1, kClasses, kAnchors};
    s.name = "scores";
    // Deliberately scores first: the engine must not rely on output order.
    outputs->push_back(s);
    outputs->push_back(b);
    return true;
  }

 private:
  void Put(uint32_t a, uint32_t cls, float x, float y, float w, float h, float score) {
    float v[4] = {x, y, w, h};
    for (uint32_t c = 0; c < 4; ++c) boxes_[c * kAnchors + a] = static_cast<uint8_t>(v[c] / 2.5f + 0.5f);
    scores_[cls * kAnchors + a] = static_cast<uint8_t>(score * 255.0f + 0.5f);
  }

  FakeOptions opts_;
  std::vector<uint8_t> boxes_;
  std::vector<uint8_t> scores_;
};

}  // namespace

std::unique_ptr<Engine> CreateFakeEngine(const FakeOptions& opts) {
  return std::unique_ptr<Engine>(new FakeEngine(opts));
}

}  // namespace catnpu
