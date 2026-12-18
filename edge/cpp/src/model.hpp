// ONNX Runtime session for one model file of a package (CPU execution provider).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "package.hpp"

namespace gutteil {

struct ModelOutput {
  float score = 0.0f;
  std::vector<float> anomaly_map;  // height x width
};

class Model {
 public:
  // Opens ``path`` with all graph optimisations and ``threads`` intra-op threads (0 = ONNX
  // Runtime's default, one per physical core, as in the Python reference). Checks the
  // model's input and outputs against the manifest; throws PackageError on a mismatch.
  Model(const Manifest& manifest, const std::string& path, int threads);
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  // Runs one (1, 3, H, W) tensor; throws RuntimeFailure when ONNX Runtime fails.
  ModelOutput run(const std::vector<float>& input) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

std::string onnxruntime_version();

}  // namespace gutteil
