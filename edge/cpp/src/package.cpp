#include "package.hpp"

#include <cmath>
#include <fstream>
#include <sstream>

#include "errors.hpp"
#include "sha256.hpp"

namespace gutteil {

namespace {

std::string read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw PackageError("cannot open " + path);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

const Json& field(const Json& obj, const std::string& key, const std::string& where) {
  const Json* v = obj.find(key);
  if (v == nullptr) throw PackageError("manifest: missing " + where + "." + key);
  return *v;
}

std::array<float, 3> triple(const Json& v, const std::string& where) {
  const auto& a = v.as_array();
  if (a.size() != 3) throw PackageError("manifest: " + where + " must have 3 values");
  std::array<float, 3> out{};
  for (std::size_t i = 0; i < 3; ++i) out[i] = static_cast<float>(a[i].as_number());
  return out;
}

bool safe_relative(const std::string& p) {
  if (p.empty() || p[0] == '/' || p.find('\\') != std::string::npos) return false;
  std::size_t start = 0;
  while (start <= p.size()) {
    const std::size_t end = p.find('/', start);
    const std::string part = p.substr(start, end == std::string::npos ? std::string::npos : end - start);
    if (part.empty() || part == "." || part == "..") return false;
    if (end == std::string::npos) break;
    start = end + 1;
  }
  return true;
}

Manifest parse(const Json& j, const std::string& dir) {
  Manifest m;
  m.dir = dir;
  if (field(j, "format", "").as_string() != "gutteil.package") {
    throw PackageError("manifest: format is not gutteil.package");
  }
  const double version = field(j, "format_version", "").as_number();
  if (version != kPackageFormatVersion) {
    throw PackageError("manifest: format_version " + json_number(version) +
                       " is not supported (this runner reads version " +
                       std::to_string(kPackageFormatVersion) + ")");
  }
  m.name = field(j, "name", "").as_string();

  const Json& input = field(j, "input", "");
  m.input_name = field(input, "name", "input").as_string();
  const auto& shape = field(input, "shape", "input").as_array();
  if (shape.size() != 4 || shape[0].as_number() != 1 || shape[1].as_number() != 3) {
    throw PackageError("manifest: input.shape must be [1, 3, H, W]");
  }
  if (field(input, "dtype", "input").as_string() != "float32") {
    throw PackageError("manifest: input.dtype must be float32");
  }
  const Json& outputs = field(j, "outputs", "");
  m.score_output = field(outputs, "score", "outputs").as_string();
  m.map_output = field(outputs, "anomaly_map", "outputs").as_string();

  const Json& pre = field(j, "preprocessing", "");
  if (field(pre, "decode", "preprocessing").as_string() != "rgb8") {
    throw PackageError("manifest: preprocessing.decode must be rgb8");
  }
  const Json& resize = field(pre, "resize", "preprocessing");
  m.pre.width = static_cast<int>(field(resize, "width", "preprocessing.resize").as_number());
  m.pre.height = static_cast<int>(field(resize, "height", "preprocessing.resize").as_number());
  m.pre.resize = field(resize, "method", "preprocessing.resize").as_string();
  if (m.pre.resize != "pillow_bilinear_antialias") {
    throw PackageError("manifest: resize method " + m.pre.resize + " is not supported");
  }
  if (m.pre.width <= 0 || m.pre.height <= 0 || m.pre.width != shape[3].as_number() ||
      m.pre.height != shape[2].as_number()) {
    throw PackageError("manifest: preprocessing size does not match input.shape");
  }
  m.pre.divide_by = static_cast<float>(field(pre, "divide_by", "preprocessing").as_number());
  m.pre.mean = triple(field(pre, "mean", "preprocessing"), "preprocessing.mean");
  m.pre.std = triple(field(pre, "std", "preprocessing"), "preprocessing.std");
  if (m.pre.divide_by <= 0 || m.pre.std[0] <= 0 || m.pre.std[1] <= 0 || m.pre.std[2] <= 0) {
    throw PackageError("manifest: divide_by and std must be positive");
  }
  if (field(pre, "layout", "preprocessing").as_string() != "NCHW") {
    throw PackageError("manifest: preprocessing.layout must be NCHW");
  }
  const Json* roi = pre.find("roi_mask");
  if (roi != nullptr && !roi->is_null()) {
    throw PackageError(
        "manifest: preprocessing.roi_mask is set, but this runner only reads packages whose "
        "region of interest is inside the ONNX graph (the field is reserved)");
  }

  for (const auto& kv : field(j, "files", "").as_object()) {
    if (!safe_relative(kv.first)) throw PackageError("manifest: unsafe file path " + kv.first);
    const std::string& sha = field(kv.second, "sha256", "files." + kv.first).as_string();
    if (sha.size() != 64) throw PackageError("manifest: bad sha256 for " + kv.first);
    m.file_sha256[kv.first] = sha;
  }

  for (const auto& kv : field(j, "precisions", "").as_object()) {
    Precision p;
    p.file = field(kv.second, "file", "precisions." + kv.first).as_string();
    if (m.file_sha256.count(p.file) == 0) {
      throw PackageError("manifest: model file " + p.file + " has no checksum in files");
    }
    for (const Json& t : field(kv.second, "thresholds", "precisions." + kv.first).as_array()) {
      Threshold th;
      const std::string where = "precisions." + kv.first + ".thresholds[]";
      th.alpha = field(t, "alpha", where).as_number();
      th.tau = field(t, "tau", where).as_number();
      th.n_calibration = static_cast<int>(field(t, "n_calibration", where).as_number());
      th.rank = static_cast<int>(field(t, "rank", where).as_number());
      th.method = field(t, "method", where).as_string();
      if (!(th.alpha > 0 && th.alpha < 1) || !std::isfinite(th.tau)) {
        throw PackageError("manifest: invalid threshold in " + where);
      }
      p.thresholds.push_back(th);
    }
    if (p.thresholds.empty()) {
      throw PackageError("manifest: precision " + kv.first + " has no thresholds");
    }
    m.precisions[kv.first] = p;
  }
  if (m.precisions.empty()) throw PackageError("manifest: no precisions");
  return m;
}

}  // namespace

Manifest load_manifest(const std::string& dir) {
  const std::string text = read_file(dir + "/manifest.json");
  try {
    return parse(Json::parse(text), dir);
  } catch (const JsonError& e) {
    throw PackageError(std::string("manifest: ") + e.what());
  }
}

void verify_checksums(const Manifest& m) {
  for (const auto& kv : m.file_sha256) {
    const std::string path = m.dir + "/" + kv.first;
    std::string actual;
    try {
      actual = sha256_file(path);
    } catch (const std::runtime_error&) {
      throw PackageError("package file missing or unreadable: " + kv.first);
    }
    if (actual != kv.second) {
      throw PackageError("checksum mismatch for " + kv.first + ": sha256 " + actual +
                         ", manifest says " + kv.second);
    }
  }
}

const Threshold& find_threshold(const Precision& p, double alpha) {
  for (const Threshold& t : p.thresholds) {
    if (std::fabs(t.alpha - alpha) < 1e-9) return t;
  }
  std::string have;
  for (const Threshold& t : p.thresholds) have += (have.empty() ? "" : ", ") + json_number(t.alpha);
  throw UsageError("no threshold for alpha " + json_number(alpha) + "; this package has " + have);
}

}  // namespace gutteil
