#include "model.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>

#include "errors.hpp"

namespace gutteil {

namespace {
Ort::Env& env() {
  // Errors only: ONNX Runtime's warnings (for example its PCI device discovery on Linux, FAIL-011)
  // would otherwise interleave with the runner's own JSON error lines on stderr.
  static Ort::Env e(ORT_LOGGING_LEVEL_ERROR, "gutteil-runner");
  return e;
}

std::vector<std::string> names(const Ort::Session& s, bool inputs) {
  Ort::AllocatorWithDefaultOptions alloc;
  std::vector<std::string> out;
  const std::size_t n = inputs ? s.GetInputCount() : s.GetOutputCount();
  for (std::size_t i = 0; i < n; ++i) {
    auto name = inputs ? s.GetInputNameAllocated(i, alloc) : s.GetOutputNameAllocated(i, alloc);
    out.emplace_back(name.get());
  }
  return out;
}
}  // namespace

struct Model::Impl {
  Ort::Session session{nullptr};
  Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::vector<std::int64_t> shape;
  std::string input_name, score_name, map_name;
};

Model::Model(const Manifest& manifest, const std::string& path, int threads)
    : impl_(std::make_unique<Impl>()) {
  Ort::SessionOptions opts;
  opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  if (threads > 0) opts.SetIntraOpNumThreads(threads);
  try {
    impl_->session = Ort::Session(env(), path.c_str(), opts);
  } catch (const Ort::Exception& e) {
    throw PackageError("model " + path + " could not be loaded: " + e.what());
  }
  const auto in = names(impl_->session, true);
  const auto out = names(impl_->session, false);
  if (in.size() != 1 || in[0] != manifest.input_name) {
    throw PackageError("model input is not \"" + manifest.input_name + "\"");
  }
  for (const auto& want : {manifest.score_output, manifest.map_output}) {
    if (std::find(out.begin(), out.end(), want) == out.end()) {
      throw PackageError("model has no output \"" + want + "\"");
    }
  }
  // Keep the TypeInfo alive: the shape view below points into it.
  const Ort::TypeInfo type_info = impl_->session.GetInputTypeInfo(0);
  const auto info = type_info.GetTensorTypeAndShapeInfo();
  const auto dims = info.GetShape();
  const std::vector<std::int64_t> want{1, 3, manifest.pre.height, manifest.pre.width};
  if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || dims != want) {
    throw PackageError("model input shape or type differs from the manifest");
  }
  impl_->shape = want;
  impl_->input_name = manifest.input_name;
  impl_->score_name = manifest.score_output;
  impl_->map_name = manifest.map_output;
}

Model::~Model() = default;

ModelOutput Model::run(const std::vector<float>& input) const {
  const auto& s = impl_->shape;
  if (input.size() != static_cast<std::size_t>(s[1] * s[2] * s[3])) {
    throw RuntimeFailure("input tensor has the wrong number of values");
  }
  Ort::Value tensor = Ort::Value::CreateTensor<float>(impl_->memory, const_cast<float*>(input.data()),
                                                      input.size(), s.data(), s.size());
  const char* in_names[] = {impl_->input_name.c_str()};
  const char* out_names[] = {impl_->score_name.c_str(), impl_->map_name.c_str()};
  std::vector<Ort::Value> outputs;
  try {
    outputs = impl_->session.Run(Ort::RunOptions{nullptr}, in_names, &tensor, 1, out_names, 2);
  } catch (const Ort::Exception& e) {
    throw RuntimeFailure(std::string("inference failed: ") + e.what());
  }
  ModelOutput r;
  const auto score_info = outputs[0].GetTensorTypeAndShapeInfo();
  if (score_info.GetElementCount() != 1) throw RuntimeFailure("score output is not a scalar");
  r.score = outputs[0].GetTensorData<float>()[0];
  const std::size_t n = outputs[1].GetTensorTypeAndShapeInfo().GetElementCount();
  const float* m = outputs[1].GetTensorData<float>();
  r.anomaly_map.assign(m, m + n);
  return r;
}

std::string onnxruntime_version() { return Ort::GetVersionString(); }

}  // namespace gutteil
