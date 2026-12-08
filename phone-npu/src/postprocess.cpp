#include "postprocess.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace catnpu {

size_t TensorView::elements() const {
  size_t n = 1;
  for (uint32_t d : dims) n *= d;
  return n;
}

uint32_t TensorView::raw(size_t idx) const {
  switch (dtype) {
    case DType::U8:
      return static_cast<const uint8_t*>(data)[idx];
    case DType::U16:
      return static_cast<const uint16_t*>(data)[idx];
    case DType::F32:
      break;
  }
  return 0;
}

float TensorView::at(size_t idx) const {
  if (dtype == DType::F32) return static_cast<const float*>(data)[idx];
  return scale * (static_cast<float>(raw(idx)) + static_cast<float>(offset));
}

namespace {

// A [channels x anchors] window into a tensor (possibly a sub-range of the
// channels of a combined output).
struct Plane {
  const TensorView* t = nullptr;
  size_t anchors = 0;
  size_t total_channels = 0;
  size_t ch_base = 0;
  size_t channels = 0;
  bool channel_first = true;

  size_t index(size_t c, size_t a) const {
    return channel_first ? (ch_base + c) * anchors + a : a * total_channels + ch_base + c;
  }
  float value(size_t c, size_t a) const { return t->at(index(c, a)); }
};

bool Shape2(const TensorView& t, size_t* ch, size_t* anchors, bool* channel_first,
            std::string* err) {
  // Use the last two dims; all leading dims must be 1.
  if (t.dims.size() < 2) {
    *err = "output '" + t.name + "' has rank < 2";
    return false;
  }
  for (size_t i = 0; i + 2 < t.dims.size(); ++i) {
    if (t.dims[i] != 1) {
      *err = "output '" + t.name + "' has batch dim != 1";
      return false;
    }
  }
  size_t a = t.dims[t.dims.size() - 2];
  size_t b = t.dims[t.dims.size() - 1];
  *channel_first = a < b;
  *ch = std::min(a, b);
  *anchors = std::max(a, b);
  return true;
}

struct Candidate {
  float score;
  int cls;
  float x1, y1, x2, y2;
};

float IoU(const Candidate& a, const Candidate& b) {
  float ix1 = std::max(a.x1, b.x1), iy1 = std::max(a.y1, b.y1);
  float ix2 = std::min(a.x2, b.x2), iy2 = std::min(a.y2, b.y2);
  float iw = std::max(0.0f, ix2 - ix1), ih = std::max(0.0f, iy2 - iy1);
  float inter = iw * ih;
  float ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return ua <= 0.0f ? 0.0f : inter / ua;
}

float Clamp01(float v) { return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v); }

constexpr size_t kMaxNmsCandidates = 300;

}  // namespace

bool Postprocess(const std::vector<TensorView>& outputs, const PostprocessConfig& cfg,
                 float* out, PostprocessStats* stats, std::string* err) {
  std::memset(out, 0, sizeof(float) * kMaxDetections * kDetectionCols);
  if (stats) *stats = PostprocessStats{};

  Plane boxes, scores;
  if (outputs.size() == 1) {
    size_t ch, anchors;
    bool cf;
    if (!Shape2(outputs[0], &ch, &anchors, &cf, err)) return false;
    if (ch <= 4) {
      *err = "combined output has too few channels";
      return false;
    }
    boxes = Plane{&outputs[0], anchors, ch, 0, 4, cf};
    scores = Plane{&outputs[0], anchors, ch, 4, ch - 4, cf};
  } else if (outputs.size() == 2) {
    size_t ch[2], anchors[2];
    bool cf[2];
    for (int i = 0; i < 2; ++i) {
      if (!Shape2(outputs[i], &ch[i], &anchors[i], &cf[i], err)) return false;
    }
    int bi = -1;
    if (ch[0] == 4 && ch[1] != 4) bi = 0;
    if (ch[1] == 4 && ch[0] != 4) bi = 1;
    if (bi < 0) {
      for (int i = 0; i < 2; ++i) {
        if (outputs[i].name.find("box") != std::string::npos) bi = i;
      }
    }
    if (bi < 0) {
      *err = "cannot tell boxes from scores output";
      return false;
    }
    int si = 1 - bi;
    if (anchors[0] != anchors[1]) {
      *err = "boxes and scores have different anchor counts";
      return false;
    }
    boxes = Plane{&outputs[bi], anchors[bi], ch[bi], 0, 4, cf[bi]};
    scores = Plane{&outputs[si], anchors[si], ch[si], 0, ch[si], cf[si]};
  } else {
    *err = "expected 1 or 2 model outputs, got " + std::to_string(outputs.size());
    return false;
  }

  const size_t n = scores.anchors;
  const size_t nc = scores.channels;
  std::vector<char> allowed(nc, cfg.allowed_classes.empty() ? 1 : 0);
  for (int c : cfg.allowed_classes) {
    if (c >= 0 && static_cast<size_t>(c) < nc) allowed[c] = 1;
  }

  // Best class per anchor.  For quantized scores compare raw values (scale > 0
  // keeps the order), dequantize only the winner.
  std::vector<int> best_cls(n, -1);
  std::vector<float> best_score(n, -1.0f);
  const TensorView& st = *scores.t;
  if (st.dtype != DType::F32 && st.scale > 0.0f) {
    std::vector<uint32_t> best_raw(n, 0);
    for (size_t c = 0; c < nc; ++c) {
      if (!allowed[c]) continue;
      for (size_t a = 0; a < n; ++a) {
        uint32_t q = st.raw(scores.index(c, a));
        if (best_cls[a] < 0 || q > best_raw[a]) {
          best_raw[a] = q;
          best_cls[a] = static_cast<int>(c);
        }
      }
    }
    for (size_t a = 0; a < n; ++a) {
      if (best_cls[a] >= 0)
        best_score[a] = st.scale * (static_cast<float>(best_raw[a]) + static_cast<float>(st.offset));
    }
  } else {
    for (size_t c = 0; c < nc; ++c) {
      if (!allowed[c]) continue;
      for (size_t a = 0; a < n; ++a) {
        float v = scores.value(c, a);
        if (best_cls[a] < 0 || v > best_score[a]) {
          best_score[a] = v;
          best_cls[a] = static_cast<int>(c);
        }
      }
    }
  }

  std::vector<Candidate> cands;
  for (size_t a = 0; a < n; ++a) {
    if (best_cls[a] < 0 || best_score[a] < cfg.score_threshold) continue;
    float x = boxes.value(0, a), y = boxes.value(1, a);
    float w = boxes.value(2, a), h = boxes.value(3, a);
    Candidate cd;
    cd.score = best_score[a];
    cd.cls = best_cls[a];
    cd.x1 = x - w / 2;
    cd.y1 = y - h / 2;
    cd.x2 = x + w / 2;
    cd.y2 = y + h / 2;
    cands.push_back(cd);
  }
  if (stats) stats->candidates = static_cast<int>(cands.size());

  std::sort(cands.begin(), cands.end(),
            [](const Candidate& l, const Candidate& r) { return l.score > r.score; });
  if (cands.size() > kMaxNmsCandidates) cands.resize(kMaxNmsCandidates);

  std::vector<Candidate> kept;
  for (const Candidate& c : cands) {
    bool ok = true;
    for (const Candidate& k : kept) {
      if (IoU(c, k) > cfg.iou_threshold) {
        ok = false;
        break;
      }
    }
    if (!ok) continue;
    kept.push_back(c);
    if (kept.size() == static_cast<size_t>(kMaxDetections)) break;
  }

  const float W = static_cast<float>(cfg.input_width);
  const float H = static_cast<float>(cfg.input_height);
  for (size_t i = 0; i < kept.size(); ++i) {
    float* row = out + i * kDetectionCols;
    row[0] = static_cast<float>(kept[i].cls);
    row[1] = kept[i].score;
    row[2] = Clamp01(kept[i].y1 / H);
    row[3] = Clamp01(kept[i].x1 / W);
    row[4] = Clamp01(kept[i].y2 / H);
    row[5] = Clamp01(kept[i].x2 / W);
  }
  if (stats) stats->kept = static_cast<int>(kept.size());
  return true;
}

}  // namespace catnpu
