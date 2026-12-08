// QNN HTP engine: loads an HTP context binary once and keeps the graph
// resident, so every request is a single QnnGraph_execute() (the PoC used
// qnn-net-run, which re-creates everything per process).
//
// Flow (same as the QAIRT QNN SampleApp, "retrieve context" path):
//   dlopen libQnnHtp.so / libQnnSystem.so -> interface providers
//   logCreate -> backendCreate -> deviceCreate -> (HTP perf vote)
//   systemContextGetBinaryInfo (graph + tensor metadata)
//   contextCreateFromBinary -> graphRetrieve -> graphExecute per request
//
// Libraries are resolved through LD_LIBRARY_PATH and the DSP skel through
// ADSP_LIBRARY_PATH; the supervisor's launch command sets both.
#include <dlfcn.h>

#include <cmath>
#include <cstdarg>
#include <cstring>
#include <fstream>
#include <vector>

#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpPerfInfrastructure.h"
#include "QnnInterface.h"
#include "System/QnnSystemInterface.h"
#include "engine.h"
#include "log.h"

namespace catnpu {
namespace {

typedef Qnn_ErrorHandle_t (*GetProvidersFn)(const QnnInterface_t*** providers, uint32_t* num);
typedef Qnn_ErrorHandle_t (*GetSysProvidersFn)(const QnnSystemInterface_t*** providers,
                                               uint32_t* num);

void QnnLogCallback(const char* fmt, QnnLog_Level_t level, uint64_t /*ts*/, va_list args) {
  LogLevel l = LogLevel::Debug;
  if (level == QNN_LOG_LEVEL_ERROR) l = LogLevel::Error;
  else if (level == QNN_LOG_LEVEL_WARN) l = LogLevel::Warn;
  else if (level == QNN_LOG_LEVEL_INFO) l = LogLevel::Info;
  char buf[1536];
  vsnprintf(buf, sizeof(buf), fmt, args);
  Log(l, "[qnn] %s", buf);
}

// Common accessors over Qnn_Tensor_t v1/v2 (v2 is a superset with the same
// leading fields, but go through the right member anyway).
struct TensorRef {
  Qnn_Tensor_t* t;
  bool is_v2() const { return t->version == QNN_TENSOR_VERSION_2; }
  const char* name() const { return is_v2() ? t->v2.name : t->v1.name; }
  Qnn_DataType_t dtype() const { return is_v2() ? t->v2.dataType : t->v1.dataType; }
  uint32_t rank() const { return is_v2() ? t->v2.rank : t->v1.rank; }
  const uint32_t* dims() const { return is_v2() ? t->v2.dimensions : t->v1.dimensions; }
  const Qnn_QuantizeParams_t& quant() const {
    return is_v2() ? t->v2.quantizeParams : t->v1.quantizeParams;
  }
  void set_buffer(void* data, uint32_t size) {
    if (is_v2()) {
      t->v2.memType = QNN_TENSORMEMTYPE_RAW;
      t->v2.clientBuf.data = data;
      t->v2.clientBuf.dataSize = size;
    } else {
      t->v1.memType = QNN_TENSORMEMTYPE_RAW;
      t->v1.clientBuf.data = data;
      t->v1.clientBuf.dataSize = size;
    }
  }
};

size_t ElemSize(Qnn_DataType_t dt) {
  switch (dt) {
    case QNN_DATATYPE_UFIXED_POINT_8:
    case QNN_DATATYPE_SFIXED_POINT_8:
    case QNN_DATATYPE_UINT_8:
    case QNN_DATATYPE_INT_8:
    case QNN_DATATYPE_BOOL_8:
      return 1;
    case QNN_DATATYPE_UFIXED_POINT_16:
    case QNN_DATATYPE_SFIXED_POINT_16:
    case QNN_DATATYPE_UINT_16:
    case QNN_DATATYPE_INT_16:
    case QNN_DATATYPE_FLOAT_16:
      return 2;
    case QNN_DATATYPE_FLOAT_32:
    case QNN_DATATYPE_UINT_32:
    case QNN_DATATYPE_INT_32:
    case QNN_DATATYPE_UFIXED_POINT_32:
    case QNN_DATATYPE_SFIXED_POINT_32:
      return 4;
    default:
      return 0;
  }
}

bool GetScaleOffset(const Qnn_QuantizeParams_t& q, float* scale, int32_t* offset) {
  if (q.encodingDefinition == QNN_DEFINITION_DEFINED &&
      q.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
    *scale = q.scaleOffsetEncoding.scale;
    *offset = q.scaleOffsetEncoding.offset;
    return true;
  }
  *scale = 1.0f;
  *offset = 0;
  return false;
}

class QnnEngine : public Engine {
 public:
  ~QnnEngine() override { Shutdown(); }

  bool Init(const QnnOptions& o, std::string* err) {
    opts_ = o;
    if (!LoadInterfaces(err)) return false;
    if (!CreateBackend(err)) return false;
    SetPerf();
    if (!LoadContext(err)) return false;
    return SetupTensors(err);
  }

  int input_width() const override { return in_w_; }
  int input_height() const override { return in_h_; }
  std::string description() const override { return desc_; }

  bool Run(const uint8_t* nhwc, std::vector<TensorView>* outputs, std::string* err) override {
    FillInput(nhwc);
    Qnn_ErrorHandle_t rc = qnn_.graphExecute(graph_, inputs_.data(), (uint32_t)inputs_.size(),
                                             outputs_.data(), (uint32_t)outputs_.size(), nullptr,
                                             nullptr);
    if (rc != QNN_SUCCESS) {
      *err = "graphExecute failed: " + std::to_string(QNN_GET_ERROR_CODE(rc));
      return false;
    }
    *outputs = views_;
    return true;
  }

 private:
  bool LoadInterfaces(std::string* err) {
    backend_lib_ = dlopen(opts_.backend_lib.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (!backend_lib_) {
      *err = std::string("dlopen backend: ") + dlerror();
      return false;
    }
    auto get = reinterpret_cast<GetProvidersFn>(dlsym(backend_lib_, "QnnInterface_getProviders"));
    if (!get) {
      *err = "QnnInterface_getProviders not found";
      return false;
    }
    const QnnInterface_t** providers = nullptr;
    uint32_t n = 0;
    if (get(&providers, &n) != QNN_SUCCESS || !providers || n == 0) {
      *err = "no QNN interface providers";
      return false;
    }
    bool found = false;
    for (uint32_t i = 0; i < n; ++i) {
      const auto& v = providers[i]->apiVersion.coreApiVersion;
      if (v.major == QNN_API_VERSION_MAJOR && v.minor >= QNN_API_VERSION_MINOR) {
        qnn_ = providers[i]->QNN_INTERFACE_VER_NAME;
        found = true;
        break;
      }
    }
    if (!found) {
      *err = "no compatible QNN interface (headers " + std::to_string(QNN_API_VERSION_MAJOR) +
             "." + std::to_string(QNN_API_VERSION_MINOR) + ")";
      return false;
    }

    system_lib_ = dlopen(opts_.system_lib.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!system_lib_) {
      *err = std::string("dlopen system: ") + dlerror();
      return false;
    }
    auto gets =
        reinterpret_cast<GetSysProvidersFn>(dlsym(system_lib_, "QnnSystemInterface_getProviders"));
    if (!gets) {
      *err = "QnnSystemInterface_getProviders not found";
      return false;
    }
    const QnnSystemInterface_t** sproviders = nullptr;
    n = 0;
    if (gets(&sproviders, &n) != QNN_SUCCESS || !sproviders || n == 0) {
      *err = "no QNN system interface providers";
      return false;
    }
    found = false;
    for (uint32_t i = 0; i < n; ++i) {
      const auto& v = sproviders[i]->systemApiVersion;
      if (v.major == QNN_SYSTEM_API_VERSION_MAJOR && v.minor >= QNN_SYSTEM_API_VERSION_MINOR) {
        sys_ = sproviders[i]->QNN_SYSTEM_INTERFACE_VER_NAME;
        found = true;
        break;
      }
    }
    if (!found) {
      *err = "no compatible QNN system interface";
      return false;
    }
    return true;
  }

  bool CreateBackend(std::string* err) {
    if (qnn_.logCreate) {
      if (qnn_.logCreate(QnnLogCallback, static_cast<QnnLog_Level_t>(opts_.log_level), &log_) !=
          QNN_SUCCESS) {
        LOGW("QNN logCreate failed; continuing without QNN logs");
        log_ = nullptr;
      }
    }
    if (qnn_.backendCreate(log_, nullptr, &backend_) != QNN_SUCCESS) {
      *err = "backendCreate failed";
      return false;
    }
    if (qnn_.deviceCreate) {
      Qnn_ErrorHandle_t rc = qnn_.deviceCreate(log_, nullptr, &device_);
      if (rc != QNN_SUCCESS) {
        LOGW("deviceCreate returned %d; using default device", (int)QNN_GET_ERROR_CODE(rc));
        device_ = nullptr;
      }
    }
    return true;
  }

  // HTP DCVS vote.  Failure is not fatal: the PoC measured burst / sustained /
  // balanced within noise of each other.
  void SetPerf() {
    if (opts_.perf_mode == "off" || !qnn_.deviceGetInfrastructure) return;
    QnnDevice_Infrastructure_t infra = nullptr;
    if (qnn_.deviceGetInfrastructure(&infra) != QNN_SUCCESS || !infra) {
      LOGW("deviceGetInfrastructure failed; perf mode not set");
      return;
    }
    auto* htp = reinterpret_cast<QnnHtpDevice_Infrastructure_t*>(infra);
    if (htp->infraType != QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) {
      LOGW("unexpected HTP infrastructure type %d", (int)htp->infraType);
      return;
    }
    perf_ = htp->perfInfra;
    if (!perf_.createPowerConfigId || !perf_.setPowerConfig) return;
    if (perf_.createPowerConfigId(0, 0, &power_id_) != QNN_SUCCESS) {
      LOGW("createPowerConfigId failed");
      return;
    }
    have_power_id_ = true;

    QnnHtpPerfInfrastructure_PowerConfig_t cfg;
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
    QnnHtpPerfInfrastructure_DcvsV3_t& d = cfg.dcvsV3Config;
    d.contextId = power_id_;
    d.setDcvsEnable = 1;
    d.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
    d.setSleepDisable = 0;
    d.sleepDisable = 0;
    d.setSleepLatency = 1;
    d.setBusParams = 1;
    d.setCoreParams = 1;
    QnnHtpPerfInfrastructure_VoltageCorner_t lo, tgt, hi;
    if (opts_.perf_mode == "burst") {
      d.dcvsEnable = 0;
      d.sleepLatency = 40;
      lo = tgt = hi = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
    } else if (opts_.perf_mode == "balanced") {
      d.dcvsEnable = 1;
      d.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_ADJUST_UP_DOWN;
      d.sleepLatency = 1000;
      lo = DCVS_VOLTAGE_VCORNER_NOM_PLUS;
      tgt = DCVS_VOLTAGE_VCORNER_NOM_PLUS;
      hi = DCVS_VOLTAGE_VCORNER_NOM_PLUS;
    } else {  // "high" = sustained high performance
      d.dcvsEnable = 0;
      d.sleepLatency = 100;
      lo = DCVS_VOLTAGE_VCORNER_TURBO;
      tgt = DCVS_VOLTAGE_VCORNER_TURBO;
      hi = DCVS_VOLTAGE_VCORNER_TURBO;
    }
    d.busVoltageCornerMin = lo;
    d.busVoltageCornerTarget = tgt;
    d.busVoltageCornerMax = hi;
    d.coreVoltageCornerMin = lo;
    d.coreVoltageCornerTarget = tgt;
    d.coreVoltageCornerMax = hi;

    const QnnHtpPerfInfrastructure_PowerConfig_t* list[] = {&cfg, nullptr};
    if (perf_.setPowerConfig(power_id_, list) != QNN_SUCCESS) {
      LOGW("setPowerConfig(%s) failed", opts_.perf_mode.c_str());
    } else {
      LOGI("HTP perf mode: %s", opts_.perf_mode.c_str());
    }
  }

  bool LoadContext(std::string* err) {
    std::ifstream f(opts_.model_path, std::ios::binary | std::ios::ate);
    if (!f) {
      *err = "cannot open model " + opts_.model_path;
      return false;
    }
    std::streamsize size = f.tellg();
    f.seekg(0);
    blob_.resize(static_cast<size_t>(size));
    if (size <= 0 || !f.read(reinterpret_cast<char*>(blob_.data()), size)) {
      *err = "cannot read model " + opts_.model_path;
      return false;
    }

    if (sys_.systemContextCreate(&sys_ctx_) != QNN_SUCCESS) {
      *err = "systemContextCreate failed";
      return false;
    }
    const QnnSystemContext_BinaryInfo_t* info = nullptr;
    Qnn_ContextBinarySize_t info_size = 0;
    if (sys_.systemContextGetBinaryInfo(sys_ctx_, blob_.data(), blob_.size(), &info, &info_size) !=
            QNN_SUCCESS ||
        !info) {
      *err = "systemContextGetBinaryInfo failed (not a QNN context binary?)";
      return false;
    }

    uint32_t num_graphs = 0;
    QnnSystemContext_GraphInfo_t* graphs = nullptr;
    if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) {
      num_graphs = info->contextBinaryInfoV1.numGraphs;
      graphs = info->contextBinaryInfoV1.graphs;
    } else if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) {
      num_graphs = info->contextBinaryInfoV2.numGraphs;
      graphs = info->contextBinaryInfoV2.graphs;
    } else if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3) {
      num_graphs = info->contextBinaryInfoV3.numGraphs;
      graphs = info->contextBinaryInfoV3.graphs;
    } else {
      *err = "unknown context binary info version " + std::to_string((int)info->version);
      return false;
    }
    if (num_graphs == 0 || !graphs) {
      *err = "context binary has no graphs";
      return false;
    }

    bool picked = false;
    for (uint32_t i = 0; i < num_graphs && !picked; ++i) {
      const QnnSystemContext_GraphInfo_t& g = graphs[i];
      const char* name = nullptr;
      uint32_t nin = 0, nout = 0;
      Qnn_Tensor_t *in = nullptr, *out = nullptr;
      if (g.version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) {
        name = g.graphInfoV1.graphName;
        nin = g.graphInfoV1.numGraphInputs;
        in = g.graphInfoV1.graphInputs;
        nout = g.graphInfoV1.numGraphOutputs;
        out = g.graphInfoV1.graphOutputs;
      } else if (g.version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) {
        name = g.graphInfoV2.graphName;
        nin = g.graphInfoV2.numGraphInputs;
        in = g.graphInfoV2.graphInputs;
        nout = g.graphInfoV2.numGraphOutputs;
        out = g.graphInfoV2.graphOutputs;
      } else if (g.version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3) {
        name = g.graphInfoV3.graphName;
        nin = g.graphInfoV3.numGraphInputs;
        in = g.graphInfoV3.graphInputs;
        nout = g.graphInfoV3.numGraphOutputs;
        out = g.graphInfoV3.graphOutputs;
      } else {
        continue;
      }
      if (!opts_.graph_name.empty() && (!name || opts_.graph_name != name)) continue;
      graph_name_ = name ? name : "";
      // Shallow copies: dimension arrays and names stay owned by sys_ctx_,
      // which lives as long as the engine.
      inputs_.assign(in, in + nin);
      outputs_.assign(out, out + nout);
      picked = true;
    }
    if (!picked) {
      *err = "graph '" + opts_.graph_name + "' not found in context binary";
      return false;
    }

    if (qnn_.contextCreateFromBinary(backend_, device_, nullptr, blob_.data(), blob_.size(),
                                     &context_, nullptr) != QNN_SUCCESS) {
      *err = "contextCreateFromBinary failed (unsigned PD / skel / SoC mismatch? see log)";
      return false;
    }
    if (qnn_.graphRetrieve(context_, graph_name_.c_str(), &graph_) != QNN_SUCCESS) {
      *err = "graphRetrieve failed for " + graph_name_;
      return false;
    }
    // blob_ is kept: the binary-info metadata (tensor names/dims copied into
    // inputs_/outputs_) may point into it.
    return true;
  }

  bool SetupTensors(std::string* err) {
    if (inputs_.size() != 1) {
      *err = "expected 1 model input, got " + std::to_string(inputs_.size());
      return false;
    }
    TensorRef in{&inputs_[0]};
    const uint32_t* d = in.dims();
    if (in.rank() != 4 || d[0] != 1) {
      *err = "expected input [1,H,W,3] or [1,3,H,W]";
      return false;
    }
    if (d[3] == 3) {
      nchw_ = false;
      in_h_ = (int)d[1];
      in_w_ = (int)d[2];
    } else if (d[1] == 3) {
      nchw_ = true;
      in_h_ = (int)d[2];
      in_w_ = (int)d[3];
    } else {
      *err = "input has no channel dim of 3";
      return false;
    }
    in_dtype_ = in.dtype();
    size_t elems = (size_t)in_h_ * in_w_ * 3;
    size_t es = ElemSize(in_dtype_);
    if (in_dtype_ != QNN_DATATYPE_UFIXED_POINT_8 && in_dtype_ != QNN_DATATYPE_UINT_8 &&
        in_dtype_ != QNN_DATATYPE_FLOAT_32) {
      *err = "unsupported input dtype " + std::to_string((int)in_dtype_);
      return false;
    }
    in_buf_.assign(elems * es, 0);
    in.set_buffer(in_buf_.data(), (uint32_t)in_buf_.size());

    // Pixel -> input element mapping.  For a w8a8 export the input is usually
    // ufixed8 with scale 1/255, offset 0, i.e. identity on raw pixels.
    float scale = 1.0f;
    int32_t offset = 0;
    identity_lut_ = true;
    if (in_dtype_ == QNN_DATATYPE_UFIXED_POINT_8 && GetScaleOffset(in.quant(), &scale, &offset)) {
      for (int p = 0; p < 256; ++p) {
        float q = std::nearbyint((p / 255.0f) / scale - (float)offset);
        q = q < 0 ? 0 : (q > 255 ? 255 : q);
        lut_[p] = (uint8_t)q;
        if (lut_[p] != p) identity_lut_ = false;
      }
    } else {
      for (int p = 0; p < 256; ++p) lut_[p] = (uint8_t)p;
    }

    views_.clear();
    out_bufs_.resize(outputs_.size());
    for (size_t i = 0; i < outputs_.size(); ++i) {
      TensorRef o{&outputs_[i]};
      size_t n = 1;
      std::vector<uint32_t> dims(o.dims(), o.dims() + o.rank());
      for (uint32_t v : dims) n *= v;
      TensorView tv;
      tv.dims = dims;
      tv.name = o.name() ? o.name() : "";
      switch (o.dtype()) {
        case QNN_DATATYPE_UFIXED_POINT_8:
        case QNN_DATATYPE_UINT_8:
          tv.dtype = DType::U8;
          break;
        case QNN_DATATYPE_UFIXED_POINT_16:
        case QNN_DATATYPE_UINT_16:
          tv.dtype = DType::U16;
          break;
        case QNN_DATATYPE_FLOAT_32:
          tv.dtype = DType::F32;
          break;
        default:
          *err = "unsupported output dtype " + std::to_string((int)o.dtype()) + " for " + tv.name;
          return false;
      }
      GetScaleOffset(o.quant(), &tv.scale, &tv.offset);
      out_bufs_[i].assign(n * ElemSize(o.dtype()), 0);
      o.set_buffer(out_bufs_[i].data(), (uint32_t)out_bufs_[i].size());
      tv.data = out_bufs_[i].data();
      views_.push_back(tv);
    }

    desc_ = "qnn-htp graph=" + graph_name_ + " input=" + std::to_string(in_h_) + "x" +
            std::to_string(in_w_) + (nchw_ ? " nchw" : " nhwc") + " dtype=" +
            std::to_string((int)in_dtype_) + (identity_lut_ ? "" : " (requantized)");
    for (const auto& v : views_) {
      std::string ds;
      for (size_t k = 0; k < v.dims.size(); ++k) ds += (k ? "x" : "") + std::to_string(v.dims[k]);
      LOGI("output %s dims=%s dtype=%d scale=%g offset=%d", v.name.c_str(), ds.c_str(),
           (int)v.dtype, v.scale, v.offset);
    }
    LOGI("%s", desc_.c_str());
    return true;
  }

  void FillInput(const uint8_t* nhwc) {
    const size_t hw = (size_t)in_h_ * in_w_;
    if (in_dtype_ == QNN_DATATYPE_FLOAT_32) {
      float* dst = reinterpret_cast<float*>(in_buf_.data());
      for (size_t i = 0; i < hw; ++i)
        for (int c = 0; c < 3; ++c) {
          size_t di = nchw_ ? c * hw + i : i * 3 + c;
          dst[di] = nhwc[i * 3 + c] / 255.0f;
        }
      return;
    }
    uint8_t* dst = in_buf_.data();
    if (!nchw_ && identity_lut_) {
      std::memcpy(dst, nhwc, hw * 3);
      return;
    }
    for (size_t i = 0; i < hw; ++i)
      for (int c = 0; c < 3; ++c) {
        size_t di = nchw_ ? c * hw + i : i * 3 + c;
        dst[di] = lut_[nhwc[i * 3 + c]];
      }
  }

  void Shutdown() {
    if (have_power_id_ && perf_.destroyPowerConfigId) perf_.destroyPowerConfigId(power_id_);
    if (context_ && qnn_.contextFree) qnn_.contextFree(context_, nullptr);
    if (device_ && qnn_.deviceFree) qnn_.deviceFree(device_);
    if (backend_ && qnn_.backendFree) qnn_.backendFree(backend_);
    if (log_ && qnn_.logFree) qnn_.logFree(log_);
    if (sys_ctx_ && sys_.systemContextFree) sys_.systemContextFree(sys_ctx_);
    context_ = nullptr;
    device_ = nullptr;
    backend_ = nullptr;
    log_ = nullptr;
    sys_ctx_ = nullptr;
    // Libraries are intentionally not dlclose()d: the process is exiting.
  }

  QnnOptions opts_;
  void* backend_lib_ = nullptr;
  void* system_lib_ = nullptr;
  QNN_INTERFACE_VER_TYPE qnn_ = QNN_INTERFACE_VER_TYPE_INIT;
  QNN_SYSTEM_INTERFACE_VER_TYPE sys_ = QNN_SYSTEM_INTERFACE_VER_TYPE_INIT;
  Qnn_LogHandle_t log_ = nullptr;
  Qnn_BackendHandle_t backend_ = nullptr;
  Qnn_DeviceHandle_t device_ = nullptr;
  Qnn_ContextHandle_t context_ = nullptr;
  Qnn_GraphHandle_t graph_ = nullptr;
  QnnSystemContext_Handle_t sys_ctx_ = nullptr;
  QnnHtpDevice_PerfInfrastructure_t perf_ = QNN_HTP_DEVICE_PERF_INFRASTRUCTURE_INIT;
  uint32_t power_id_ = 0;
  bool have_power_id_ = false;

  std::vector<uint8_t> blob_;
  std::string graph_name_;
  std::vector<Qnn_Tensor_t> inputs_;
  std::vector<Qnn_Tensor_t> outputs_;
  std::vector<uint8_t> in_buf_;
  std::vector<std::vector<uint8_t>> out_bufs_;
  std::vector<TensorView> views_;
  Qnn_DataType_t in_dtype_ = QNN_DATATYPE_UFIXED_POINT_8;
  bool nchw_ = false;
  bool identity_lut_ = true;
  uint8_t lut_[256];
  int in_w_ = 0;
  int in_h_ = 0;
  std::string desc_;
};

}  // namespace

std::unique_ptr<Engine> CreateQnnEngine(const QnnOptions& opts, std::string* err) {
  std::unique_ptr<QnnEngine> e(new QnnEngine());
  if (!e->Init(opts, err)) return nullptr;
  return std::unique_ptr<Engine>(e.release());
}

}  // namespace catnpu
