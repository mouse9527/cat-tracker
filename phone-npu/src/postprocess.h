// YOLOv8 post-processing for the phone service.
//
// Input: the two raw model outputs of the split YOLOv8 export
//   boxes  [1, 4, N]   xywh (centre, pixels of the model input)
//   scores [1, C, N]   per-class probabilities (sigmoid already applied)
// either quantized (uint8 / uint16, QNN scale-offset) or float32. The
// anchor-major layout ([1, N, 4] / [1, N, C]) and the original single
// [1, 4+C, N] output are accepted too.
//
// Output: Frigate's 20x6 float32 detection array, rows
//   [class_id, score, y_min, x_min, y_max, x_max]   (coords normalised 0..1)
// sorted by score (descending), zero-padded.  This is exactly what
// frigate/util/model.py post_process_yolo() produces for yolo-generic, so the
// gateway can forward it to Frigate unchanged.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace catnpu {

enum class DType { U8, U16, F32 };

struct TensorView {
  const void* data = nullptr;
  DType dtype = DType::F32;
  float scale = 1.0f;     // QNN convention: real = scale * (q + offset)
  int32_t offset = 0;
  std::vector<uint32_t> dims;
  std::string name;

  size_t elements() const;
  float at(size_t idx) const;      // dequantized value
  uint32_t raw(size_t idx) const;  // quantized value (U8/U16 only)
};

constexpr int kMaxDetections = 20;
constexpr int kDetectionCols = 6;

struct PostprocessConfig {
  float score_threshold = 0.4f;  // same default as Frigate's yolo post-process
  float iou_threshold = 0.4f;    // class-agnostic NMS, same as Frigate
  int input_width = 640;
  int input_height = 640;
  std::vector<int> allowed_classes;  // empty = all classes
};

struct PostprocessStats {
  int candidates = 0;
  int kept = 0;
};

// Fills out[20*6]. Returns false (and sets err) on an unsupported layout.
bool Postprocess(const std::vector<TensorView>& outputs, const PostprocessConfig& cfg,
                 float* out, PostprocessStats* stats, std::string* err);

}  // namespace catnpu
