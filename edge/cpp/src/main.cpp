// gutteil-runner: judge parts with a Gutteil model package.
//
//   gutteil-runner --package DIR --alpha 0.01 [--precision fp32|int8] [--threads N] IMAGE...
//   gutteil-runner --package DIR --alpha 0.01 --dir IMAGE_DIR
//   gutteil-runner --package DIR --alpha 0.01 --bench RUNS IMAGE
//
// One JSON line per part on stdout: id, score, tau, alpha, verdict, latency. Errors are JSON
// too: a bad image gives an error line for that part and the run continues (exit 3 at the
// end); a bad package or command line stops before any part is judged (exit 2 or 64).
#include <sys/resource.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "errors.hpp"
#include "image.hpp"
#include "json.hpp"
#include "model.hpp"
#include "package.hpp"
#include "sha256.hpp"

namespace fs = std::filesystem;
using gutteil::json_number;
using gutteil::json_quote;

namespace {

constexpr const char* kVersion = "0.1.0";

struct Args {
  std::string package;
  std::string precision = "fp32";
  double alpha = -1.0;
  int threads = 0;
  std::string dir;
  int bench_runs = 0;
  std::string dump_input;
  std::vector<std::string> images;
};

const char* kUsage =
    "usage: gutteil-runner --package DIR --alpha A [--precision fp32|int8] [--threads N]\n"
    "                      (IMAGE... | --dir DIR | --bench RUNS IMAGE) [--dump-input FILE]\n"
    "       gutteil-runner --version\n";

double parse_double(const std::string& s, const std::string& flag) {
  char* end = nullptr;
  const double v = std::strtod(s.c_str(), &end);
  if (s.empty() || end != s.c_str() + s.size() || !std::isfinite(v)) {
    throw gutteil::UsageError(flag + " needs a number, got \"" + s + "\"");
  }
  return v;
}

int parse_int(const std::string& s, const std::string& flag) {
  const double v = parse_double(s, flag);
  if (v != std::floor(v) || v < 0 || v > 1e9) {
    throw gutteil::UsageError(flag + " needs a non-negative integer, got \"" + s + "\"");
  }
  return static_cast<int>(v);
}

Args parse_args(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) throw gutteil::UsageError(arg + " needs a value");
      return argv[++i];
    };
    if (arg == "--package") {
      a.package = value();
    } else if (arg == "--precision") {
      a.precision = value();
    } else if (arg == "--alpha") {
      a.alpha = parse_double(value(), arg);
    } else if (arg == "--threads") {
      a.threads = parse_int(value(), arg);
    } else if (arg == "--dir") {
      a.dir = value();
    } else if (arg == "--bench") {
      a.bench_runs = parse_int(value(), arg);
      if (a.bench_runs < 1) throw gutteil::UsageError("--bench needs at least 1 run");
    } else if (arg == "--dump-input") {
      a.dump_input = value();
    } else if (!arg.empty() && arg[0] == '-') {
      throw gutteil::UsageError("unknown option " + arg);
    } else {
      a.images.push_back(arg);
    }
  }
  if (a.package.empty()) throw gutteil::UsageError("--package is required");
  if (!(a.alpha > 0 && a.alpha < 1)) throw gutteil::UsageError("--alpha in (0, 1) is required");
  const int modes = (a.dir.empty() ? 0 : 1) + (a.bench_runs > 0 ? 1 : 0);
  if (modes > 1) throw gutteil::UsageError("--dir and --bench cannot be combined");
  if (!a.dir.empty() && !a.images.empty()) {
    throw gutteil::UsageError("give either --dir or image paths, not both");
  }
  if (a.dir.empty() && a.images.empty()) throw gutteil::UsageError("no image given");
  if (a.bench_runs > 0 && a.images.size() != 1) {
    throw gutteil::UsageError("--bench takes exactly one image");
  }
  if (!a.dump_input.empty() && (a.images.size() != 1 || a.bench_runs > 0)) {
    throw gutteil::UsageError("--dump-input needs exactly one image and no --bench");
  }
  return a;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// numpy.percentile's default (linear interpolation between closest ranks).
double percentile(std::vector<double> v, double q) {
  std::sort(v.begin(), v.end());
  const double pos = (static_cast<double>(v.size()) - 1.0) * q / 100.0;
  const auto lo = static_cast<std::size_t>(std::floor(pos));
  const auto hi = static_cast<std::size_t>(std::ceil(pos));
  return v[lo] + (v[hi] - v[lo]) * (pos - static_cast<double>(lo));
}

std::string stats_json(const std::vector<double>& v) {
  double mean = 0;
  for (const double x : v) mean += x;
  mean /= static_cast<double>(v.size());
  return "{\"p50\":" + json_number(percentile(v, 50)) + ",\"p95\":" + json_number(percentile(v, 95)) +
         ",\"mean\":" + json_number(mean) + "}";
}

double peak_rss_mb() {
  rusage u{};
  getrusage(RUSAGE_SELF, &u);
#ifdef __APPLE__
  return static_cast<double>(u.ru_maxrss) / (1024.0 * 1024.0);
#else
  return static_cast<double>(u.ru_maxrss) / 1024.0;
#endif
}

struct Judged {
  std::vector<float> tensor;
  double decode_ms = 0, resize_ms = 0, infer_ms = 0, total_ms = 0;
  float score = 0;
};

class Runner {
 public:
  Runner(const gutteil::Manifest& m, const gutteil::Precision& p, const gutteil::Threshold& t,
         int threads)
      : manifest_(m),
        threshold_(t),
        model_(m, m.dir + "/" + p.file, threads),
        model_id_(m.name + "@" + m.file_sha256.at(p.file).substr(0, 12)) {}

  std::vector<float> preprocess(const std::string& path, Judged& j) const {
    auto t0 = std::chrono::steady_clock::now();
    const gutteil::Image raw = gutteil::decode_image(path);
    j.decode_ms = ms_since(t0);
    t0 = std::chrono::steady_clock::now();
    const gutteil::Image small =
        gutteil::resize_bilinear_pillow(raw, manifest_.pre.width, manifest_.pre.height);
    auto tensor = gutteil::to_nchw(small, manifest_.pre.divide_by, manifest_.pre.mean,
                                   manifest_.pre.std);
    j.resize_ms = ms_since(t0);
    return tensor;
  }

  Judged judge(const std::string& path) const {
    Judged j;
    const auto t0 = std::chrono::steady_clock::now();
    j.tensor = preprocess(path, j);
    const auto t1 = std::chrono::steady_clock::now();
    j.score = model_.run(j.tensor).score;
    j.infer_ms = ms_since(t1);
    j.total_ms = ms_since(t0);
    if (std::isnan(j.score)) throw gutteil::RuntimeFailure("score is NaN");
    return j;
  }

  std::string verdict_line(const std::string& id, const Judged& j, const std::string& precision) const {
    const bool reject = static_cast<double>(j.score) > threshold_.tau;
    return "{\"id\":" + json_quote(id) + ",\"score\":" + json_number(j.score) +
           ",\"tau\":" + json_number(threshold_.tau) + ",\"alpha\":" + json_number(threshold_.alpha) +
           ",\"verdict\":" + json_quote(reject ? "ausschuss" : "gutteil") +
           ",\"precision\":" + json_quote(precision) + ",\"model\":" + json_quote(model_id_) +
           ",\"calibration_n\":" + std::to_string(threshold_.n_calibration) +
           ",\"latency_ms\":{\"decode\":" + json_number(j.decode_ms) +
           ",\"preprocess\":" + json_number(j.resize_ms) + ",\"inference\":" + json_number(j.infer_ms) +
           ",\"total\":" + json_number(j.total_ms) + "}}";
  }

  const gutteil::Model& model() const { return model_; }

 private:
  const gutteil::Manifest& manifest_;
  const gutteil::Threshold& threshold_;
  gutteil::Model model_;
  std::string model_id_;
};

std::string error_line(const std::string& id, const gutteil::Error& e) {
  return "{\"id\":" + json_quote(id) + ",\"error\":" + json_quote(e.code()) +
         ",\"message\":" + json_quote(e.what()) + "}";
}

bool is_image(const fs::path& p) {
  std::string ext = p.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
  return ext == ".png" || ext == ".jpg" || ext == ".jpeg";
}

int run(const Args& a) {
  const auto t_start = std::chrono::steady_clock::now();
  const gutteil::Manifest manifest = gutteil::load_manifest(a.package);
  gutteil::verify_checksums(manifest);
  const auto it = manifest.precisions.find(a.precision);
  if (it == manifest.precisions.end()) {
    throw gutteil::UsageError("package has no precision \"" + a.precision + "\"");
  }
  const gutteil::Threshold& threshold = gutteil::find_threshold(it->second, a.alpha);
  const Runner runner(manifest, it->second, threshold, a.threads);
  const double startup_ms = ms_since(t_start);

  if (a.bench_runs > 0) {
    const std::string& path = a.images[0];
    Judged j;
    for (int i = 0; i < 10; ++i) j = runner.judge(path);  // warm-up
    std::vector<double> model_ms, e2e_ms;
    for (int i = 0; i < a.bench_runs; ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      runner.model().run(j.tensor);
      model_ms.push_back(ms_since(t0));
    }
    for (int i = 0; i < a.bench_runs; ++i) e2e_ms.push_back(runner.judge(path).total_ms);
    std::cout << "{\"mode\":\"bench\",\"id\":" << json_quote(fs::path(path).filename().string())
              << ",\"runs\":" << a.bench_runs << ",\"warmup\":10,\"precision\":" << json_quote(a.precision)
              << ",\"threads\":" << a.threads << ",\"score\":" << json_number(j.score)
              << ",\"model_ms\":" << stats_json(model_ms) << ",\"end_to_end_ms\":" << stats_json(e2e_ms)
              << ",\"startup_ms\":" << json_number(startup_ms) << ",\"peak_rss_mb\":" << json_number(peak_rss_mb())
              << ",\"onnxruntime\":" << json_quote(gutteil::onnxruntime_version())
              << ",\"runner\":" << json_quote(kVersion) << "}" << std::endl;
    return 0;
  }

  std::vector<std::pair<std::string, std::string>> parts;  // (id, path)
  if (!a.dir.empty()) {
    std::error_code ec;
    fs::directory_iterator iter(a.dir, ec);
    if (ec) throw gutteil::UsageError("cannot read directory " + a.dir + ": " + ec.message());
    for (const auto& entry : iter) {
      if (entry.is_regular_file() && is_image(entry.path())) {
        parts.emplace_back(entry.path().filename().string(), entry.path().string());
      }
    }
    std::sort(parts.begin(), parts.end());
    if (parts.empty()) throw gutteil::UsageError("no .png or .jpg images in " + a.dir);
  } else {
    for (const auto& p : a.images) parts.emplace_back(fs::path(p).filename().string(), p);
  }

  int exit_code = 0;
  for (const auto& [id, path] : parts) {
    try {
      const Judged j = runner.judge(path);
      std::cout << runner.verdict_line(id, j, a.precision) << "\n";
      if (!a.dump_input.empty()) {
        std::ofstream out(a.dump_input, std::ios::binary);
        out.write(reinterpret_cast<const char*>(j.tensor.data()),
                  static_cast<std::streamsize>(j.tensor.size() * sizeof(float)));
        if (!out) throw gutteil::RuntimeFailure("cannot write " + a.dump_input);
      }
    } catch (const gutteil::InputError& e) {
      std::cout << error_line(id, e) << "\n";
      exit_code = std::max(exit_code, e.exit_code());
    } catch (const gutteil::RuntimeFailure& e) {
      std::cout << error_line(id, e) << "\n";
      exit_code = std::max(exit_code, e.exit_code());
    }
  }
  std::cout.flush();
  return exit_code;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--version") {
    std::cout << "{\"runner\":" << json_quote(kVersion)
              << ",\"onnxruntime\":" << json_quote(gutteil::onnxruntime_version())
              << ",\"package_format\":" << gutteil::kPackageFormatVersion
              << ",\"sha256\":" << json_quote(gutteil::sha256_backend()) << "}" << std::endl;
    return 0;
  }
  try {
    return run(parse_args(argc, argv));
  } catch (const gutteil::UsageError& e) {
    std::cerr << "{\"error\":" << json_quote(e.code()) << ",\"message\":" << json_quote(e.what())
              << "}\n" << kUsage;
    return e.exit_code();
  } catch (const gutteil::Error& e) {
    std::cerr << "{\"error\":" << json_quote(e.code()) << ",\"message\":" << json_quote(e.what())
              << "}" << std::endl;
    return e.exit_code();
  } catch (const std::exception& e) {
    std::cerr << "{\"error\":\"runtime_error\",\"message\":" << json_quote(e.what()) << "}"
              << std::endl;
    return 4;
  }
}
