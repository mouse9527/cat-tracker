// Host unit tests for the YOLOv8 post-processing (run in CI, not on the Mac).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "engine.h"
#include "postprocess.h"

using namespace catnpu;

static int g_failed = 0;
#define CHECK(cond)                                                    \
  do {                                                                 \
    if (!(cond)) {                                                     \
      fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
      g_failed++;                                                      \
    }                                                                  \
  } while (0)
#define NEAR(a, b, eps) CHECK(std::fabs((a) - (b)) <= (eps))

static void TestFakeEngineQuantized() {
  auto e = CreateFakeEngine(FakeOptions{});
  std::vector<TensorView> outs;
  std::string err;
  std::vector<uint8_t> img(640 * 640 * 3, 0);
  CHECK(e->Run(img.data(), &outs, &err));
  PostprocessConfig cfg;
  float out[kMaxDetections * kDetectionCols];
  PostprocessStats st;
  CHECK(Postprocess(outs, cfg, out, &st, &err));
  // cat 0.9 and person 0.6 survive; duplicate cat removed by NMS; dog 0.2 dropped.
  CHECK(st.kept == 2);
  NEAR(out[0], 15.0f, 0);
  NEAR(out[1], 230.0f / 255.0f, 1e-5);
  // cat box: centre (320,320) w 200 h 160 -> x 220..420, y 240..400
  NEAR(out[2], 240.0f / 640, 0.005);
  NEAR(out[3], 220.0f / 640, 0.005);
  NEAR(out[4], 400.0f / 640, 0.005);
  NEAR(out[5], 420.0f / 640, 0.005);
  NEAR(out[6], 0.0f, 0);  // person
  NEAR(out[7], 153.0f / 255.0f, 1e-5);
  for (int i = 2 * kDetectionCols; i < kMaxDetections * kDetectionCols; ++i) NEAR(out[i], 0.0f, 0);

  // Class filter: only cats.
  cfg.allowed_classes = {15};
  CHECK(Postprocess(outs, cfg, out, &st, &err));
  CHECK(st.kept == 1);
  NEAR(out[0], 15.0f, 0);

  // Higher threshold drops the person.
  cfg.allowed_classes.clear();
  cfg.score_threshold = 0.7f;
  CHECK(Postprocess(outs, cfg, out, &st, &err));
  CHECK(st.kept == 1);
}

static void TestFloatCombinedAnchorMajor() {
  // Single [1, N, 4+C] float output (anchor-major), 3 classes.  Layout is
  // inferred from the larger dim being the anchor count, so N must exceed 4+C.
  const int N = 100, C = 3, CH = 4 + C;
  std::vector<float> t(N * CH, 0.0f);
  auto set = [&](int a, float x, float y, float w, float h, int cls, float s) {
    float* r = &t[a * CH];
    r[0] = x; r[1] = y; r[2] = w; r[3] = h;
    r[4 + cls] = s;
  };
  set(0, 100, 100, 20, 20, 2, 0.95f);
  set(1, 300, 300, 50, 50, 1, 0.5f);
  set(2, 600, 600, 100, 100, 0, 0.45f);  // clamps to 1.0 on the right/bottom
  TensorView v;
  v.data = t.data();
  v.dtype = DType::F32;
  v.dims = {1, N, CH};
  std::vector<TensorView> outs{v};
  PostprocessConfig cfg;
  float out[kMaxDetections * kDetectionCols];
  PostprocessStats st;
  std::string err;
  CHECK(Postprocess(outs, cfg, out, &st, &err));
  CHECK(st.kept == 3);
  NEAR(out[0], 2.0f, 0);
  NEAR(out[6], 1.0f, 0);
  NEAR(out[12], 0.0f, 0);
  NEAR(out[12 + 4], 1.0f, 1e-6);
  NEAR(out[12 + 5], 1.0f, 1e-6);
}

static void TestU16WithOffset() {
  // uint16 boxes with a negative offset, channel-first split outputs.
  const int N = 16;
  std::vector<uint16_t> boxes(4 * N, 0);
  std::vector<uint16_t> scores(2 * N, 0);
  // real = 0.1 * (q - 1000)
  auto q = [](float real) { return static_cast<uint16_t>(real / 0.1f + 1000.0f + 0.5f); };
  boxes[0 * N + 3] = q(64);
  boxes[1 * N + 3] = q(64);
  boxes[2 * N + 3] = q(32);
  boxes[3 * N + 3] = q(32);
  scores[1 * N + 3] = 60000;  // class 1, real = 60000/65535
  TensorView b, s;
  b.data = boxes.data(); b.dtype = DType::U16; b.scale = 0.1f; b.offset = -1000; b.dims = {1, 4, N};
  s.data = scores.data(); s.dtype = DType::U16; s.scale = 1.0f / 65535; s.offset = 0; s.dims = {1, 2, N};
  std::vector<TensorView> outs{b, s};
  PostprocessConfig cfg;
  cfg.input_width = 128;
  cfg.input_height = 128;
  float out[kMaxDetections * kDetectionCols];
  PostprocessStats st;
  std::string err;
  CHECK(Postprocess(outs, cfg, out, &st, &err));
  CHECK(st.kept == 1);
  NEAR(out[0], 1.0f, 0);
  NEAR(out[2], 48.0f / 128, 0.002);  // y1 = 64 - 16
  NEAR(out[3], 48.0f / 128, 0.002);
  NEAR(out[4], 80.0f / 128, 0.002);
}

static void TestBadLayouts() {
  std::vector<TensorView> none;
  PostprocessConfig cfg;
  float out[kMaxDetections * kDetectionCols];
  std::string err;
  CHECK(!Postprocess(none, cfg, out, nullptr, &err));
  std::vector<float> a(10), b(12);
  TensorView x, y;
  x.data = a.data(); x.dims = {1, 2, 5};
  y.data = b.data(); y.dims = {1, 2, 6};
  std::vector<TensorView> two{x, y};
  CHECK(!Postprocess(two, cfg, out, nullptr, &err));
}

int main() {
  TestFakeEngineQuantized();
  TestFloatCombinedAnchorMajor();
  TestU16WithOffset();
  TestBadLayouts();
  if (g_failed) {
    fprintf(stderr, "%d check(s) failed\n", g_failed);
    return 1;
  }
  printf("all postprocess tests passed\n");
  return 0;
}
