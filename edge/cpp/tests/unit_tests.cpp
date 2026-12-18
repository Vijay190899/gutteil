// Unit tests for the runner's own code: SHA-256, JSON, resizing, tensor layout and manifest
// validation. End-to-end parity with the Python reference is tested from pytest
// (tests/test_cpp_runner.py), which builds a real package.
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

#include "errors.hpp"
#include "image.hpp"
#include "json.hpp"
#include "package.hpp"
#include "sha256.hpp"

namespace fs = std::filesystem;
using namespace gutteil;

namespace {
int failures = 0;
int checks = 0;

void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    ++failures;
    std::cerr << "FAIL: " << what << "\n";
  }
}

template <typename E>
void expect_throw(const std::function<void()>& fn, const std::string& what,
                  const std::string& needle = "") {
  ++checks;
  try {
    fn();
  } catch (const E& e) {
    if (!needle.empty() && std::string(e.what()).find(needle) == std::string::npos) {
      ++failures;
      std::cerr << "FAIL: " << what << ": message \"" << e.what() << "\" lacks \"" << needle
                << "\"\n";
    }
    return;
  } catch (const std::exception& e) {
    ++failures;
    std::cerr << "FAIL: " << what << ": wrong exception: " << e.what() << "\n";
    return;
  }
  ++failures;
  std::cerr << "FAIL: " << what << ": no exception\n";
}

void test_sha256() {
  check(sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "sha256 empty");
  check(sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "sha256 abc");
  check(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        "sha256 two blocks");
  check(sha256_hex(std::string(1000000, 'a')) ==
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
        "sha256 million a");
  expect_throw<std::runtime_error>([] { sha256_file("/nonexistent/file"); }, "sha256 missing");
}

void test_sha256_file(const fs::path& tmp) {
  // sha256_file may use the operating system's implementation; it must agree with the
  // portable one on a multi-chunk file (the reader uses 1 MiB chunks).
  fs::create_directories(tmp);
  std::string data(3 * (1 << 20) + 12345, '\0');
  for (std::size_t i = 0; i < data.size(); ++i) data[i] = static_cast<char>((i * 131) % 251);
  const fs::path f = tmp / "blob.bin";
  std::ofstream(f, std::ios::binary) << data;
  check(sha256_file(f.string()) == sha256_hex(data),
        std::string("sha256_file (") + sha256_backend() + ") agrees with the portable SHA-256");
  std::ofstream(tmp / "empty.bin", std::ios::binary);
  check(sha256_file((tmp / "empty.bin").string()) == sha256_hex(""), "sha256_file empty file");
}

void test_json() {
  const Json j = Json::parse(
      R"( {"a": [1, -2.5e3, true, false, null], "s": "x\"\\\/\b\f\n\r\t\u00e9\ud83d\ude00",
          "o": {"n": 0.1}} )");
  check(j.at("a").as_array().size() == 5, "json array size");
  check(j.at("a").as_array()[1].as_number() == -2500.0, "json exponent");
  check(j.at("a").as_array()[2].as_bool(), "json true");
  check(j.at("a").as_array()[4].is_null(), "json null");
  check(j.at("s").as_string() == "x\"\\/\b\f\n\r\t\xC3\xA9\xF0\x9F\x98\x80", "json escapes");
  check(j.at("o").at("n").as_number() == 0.1, "json nested");
  check(j.find("missing") == nullptr, "json find missing");
  check(Json::parse("[]").as_array().empty() && Json::parse("{}").as_object().empty(), "json empty");
  expect_throw<JsonError>([&] { (void)j.at("missing"); }, "json at missing", "missing key");
  expect_throw<JsonError>([&] { (void)j.at("a").as_string(); }, "json wrong type", "expected string");
  for (const char* bad : {"", "[1,]", "{\"a\":1,\"a\":2}", "\"\\x\"", "01", "[1 2]", "{\"a\"}",
                          "\"\\ud800\"", "nul", "1.", "-", "1e", "[1] x", "\"a\nb\"", "\"abc",
                          "1e999", "\"\\u12\""}) {
    expect_throw<JsonError>([&] { Json::parse(bad); }, std::string("json rejects ") + bad);
  }
  expect_throw<JsonError>([] { Json::parse(std::string(70, '[') + std::string(70, ']')); },
                          "json depth", "nesting");
  check(json_number(0.1) == "0.1" && json_number(3.0) == "3", "json_number shortest");
  check(Json::parse(json_number(1.0 / 3.0)).as_number() == 1.0 / 3.0, "json_number round trip");
  check(json_number(NAN) == "null", "json_number nan");
  check(json_quote("a\"b\\\n\x01") == "\"a\\\"b\\\\\\n\\u0001\"", "json_quote");
}

Image filled(int w, int h, std::uint8_t v) {
  Image img;
  img.width = w;
  img.height = h;
  img.rgb.assign(static_cast<std::size_t>(w) * h * 3, v);
  return img;
}

void test_resize_and_tensor() {
  const Image c = filled(37, 23, 200);
  for (const auto& [w, h] : std::vector<std::pair<int, int>>{{8, 8}, {37, 5}, {5, 23}, {64, 64},
                                                              {37, 23}, {3, 90}}) {
    const Image r = resize_bilinear_pillow(c, w, h);
    bool constant = r.width == w && r.height == h && r.rgb.size() == std::size_t(w) * h * 3;
    for (const auto v : r.rgb) constant = constant && v == 200;
    check(constant, "resize keeps a constant image constant " + std::to_string(w) + "x" +
                        std::to_string(h));
  }
  Image ramp = filled(4, 1, 0);
  for (int x = 0; x < 4; ++x) {
    for (int ch = 0; ch < 3; ++ch) ramp.rgb[x * 3 + ch] = static_cast<std::uint8_t>(x * 60);
  }
  const Image half = resize_bilinear_pillow(ramp, 2, 1);
  // Expected values from Pillow 13: a 1 x 4 RGB ramp 0, 60, 120, 180 resized to 2 x 1 with
  // Image.Resampling.BILINEAR gives 43 and 137 (edge kernels are truncated and renormalised).
  check(half.rgb[0] == 43 && half.rgb[3] == 137, "resize ramp downscale");
  expect_throw<InputError>([&] { resize_bilinear_pillow(c, 0, 4); }, "resize to empty");

  Image px = filled(2, 1, 0);
  px.rgb = {0, 51, 255, 102, 153, 204};
  const auto t = to_nchw(px, 255.0f, {0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f});
  check(t.size() == 6 && t[0] == 0.0f && t[1] == 102.0f / 255.0f && t[2] == 51.0f / 255.0f &&
            t[5] == 204.0f / 255.0f,
        "to_nchw planar layout");
  const auto n = to_nchw(px, 255.0f, {0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f});
  check(n[0] == -1.0f && n[4] == 1.0f, "to_nchw mean/std");
}

const char* kGood = R"({
  "format": "gutteil.package", "format_version": 1, "name": "unit",
  "input": {"name": "image", "shape": [1, 3, 8, 8], "dtype": "float32"},
  "outputs": {"score": "score", "anomaly_map": "anomaly_map"},
  "preprocessing": {"decode": "rgb8", "resize": {"width": 8, "height": 8,
                    "method": "pillow_bilinear_antialias"}, "divide_by": 255.0,
                    "mean": [0, 0, 0], "std": [1, 1, 1], "layout": "NCHW", "roi_mask": null},
  "precisions": {"fp32": {"file": "model.onnx", "thresholds": [
      {"alpha": 0.01, "tau": 2.5, "n_calibration": 100, "rank": 100, "method": "split_conformal"},
      {"alpha": 0.05, "tau": 2.0, "n_calibration": 100, "rank": 96, "method": "split_conformal"}]}},
  "files": {"model.onnx": {"sha256": "SHA", "bytes": 5}}
})";

std::string write_package(const fs::path& dir, std::string manifest, const std::string& model) {
  fs::create_directories(dir);
  std::ofstream(dir / "model.onnx", std::ios::binary) << model;
  const auto pos = manifest.find("SHA");
  if (pos != std::string::npos) manifest.replace(pos, 3, sha256_hex(model));
  std::ofstream(dir / "manifest.json") << manifest;
  return dir.string();
}

std::string replaced(std::string s, const std::string& from, const std::string& to) {
  const auto pos = s.find(from);
  if (pos == std::string::npos) throw std::logic_error("test bug: " + from);
  return s.replace(pos, from.size(), to);
}

void test_manifest(const fs::path& tmp) {
  const std::string dir = write_package(tmp / "good", kGood, "model");
  const Manifest m = load_manifest(dir);
  check(m.name == "unit" && m.pre.width == 8 && m.precisions.at("fp32").thresholds.size() == 2,
        "manifest parsed");
  verify_checksums(m);
  check(find_threshold(m.precisions.at("fp32"), 0.05).rank == 96, "threshold lookup");
  expect_throw<UsageError>([&] { find_threshold(m.precisions.at("fp32"), 0.1); },
                           "threshold missing", "0.01, 0.05");

  const std::string changed = write_package(tmp / "changed", kGood, "model");
  std::ofstream(fs::path(changed) / "model.onnx") << "tampered";
  expect_throw<PackageError>([&] { verify_checksums(load_manifest(changed)); }, "checksum",
                             "checksum mismatch");
  fs::remove(fs::path(changed) / "model.onnx");
  expect_throw<PackageError>([&] { verify_checksums(load_manifest(changed)); }, "file gone",
                             "missing");
  expect_throw<PackageError>([&] { load_manifest((tmp / "nothing").string()); }, "no manifest",
                             "cannot open");

  const std::vector<std::pair<std::string, std::pair<std::string, std::string>>> bad = {
      {"version", {"\"format_version\": 1", "\"format_version\": 2"}},
      {"format", {"gutteil.package", "other"}},
      {"roi", {"\"roi_mask\": null", "\"roi_mask\": \"roi.png\""}},
      {"resize", {"pillow_bilinear_antialias", "nearest"}},
      {"size", {"\"width\": 8,", "\"width\": 9,"}},
      {"path", {"\"files\": {\"model.onnx\"", "\"files\": {\"../model.onnx\""}},
      {"unlisted", {"\"file\": \"model.onnx\"", "\"file\": \"other.onnx\""}},
      {"json", {"\"name\": \"unit\",", "\"name\": \"unit\""}},
      {"type", {"\"name\": \"unit\"", "\"name\": 3"}},
      {"alpha", {"\"alpha\": 0.01", "\"alpha\": 1.5"}},
      {"std", {"\"std\": [1, 1, 1]", "\"std\": [1, 0, 1]"}},
      {"layout", {"\"NCHW\"", "\"NHWC\""}},
      {"dtype", {"\"float32\"", "\"uint8\""}},
      {"shape", {"[1, 3, 8, 8]", "[1, 8, 8, 3]"}},
      {"missing", {"\"outputs\": {\"score\": \"score\", ", "\"outputs\": {"}},
  };
  for (const auto& [name, edit] : bad) {
    const std::string d =
        write_package(tmp / ("bad_" + name), replaced(kGood, edit.first, edit.second), "model");
    expect_throw<PackageError>([&] { load_manifest(d); }, "manifest rejects " + name);
  }
}
}  // namespace

int main() {
  const fs::path tmp = fs::temp_directory_path() / ("gutteil-runner-tests-" + std::to_string(::getpid()));
  fs::remove_all(tmp);
  test_sha256();
  test_sha256_file(tmp / "sha");
  test_json();
  test_resize_and_tensor();
  test_manifest(tmp);
  fs::remove_all(tmp);
  std::cout << checks - failures << "/" << checks << " checks passed\n";
  return failures == 0 ? 0 : 1;
}
