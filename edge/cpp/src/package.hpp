// The model package: manifest.json plus the files it lists (docs/adr, "model package format").
#pragma once

#include <array>
#include <map>
#include <string>
#include <vector>

#include "json.hpp"

namespace gutteil {

constexpr int kPackageFormatVersion = 1;

struct Threshold {
  double alpha = 0.0;
  double tau = 0.0;
  int n_calibration = 0;
  int rank = 0;
  std::string method;
};

struct Precision {
  std::string file;  // relative to the package directory
  std::vector<Threshold> thresholds;
};

struct Preprocessing {
  int width = 0;
  int height = 0;
  std::string resize;  // "pillow_bilinear_antialias"
  float divide_by = 255.0f;
  std::array<float, 3> mean{0.0f, 0.0f, 0.0f};
  std::array<float, 3> std{1.0f, 1.0f, 1.0f};
};

struct Manifest {
  std::string dir;
  std::string name;
  std::string input_name;
  std::string score_output;
  std::string map_output;
  Preprocessing pre;
  std::map<std::string, Precision> precisions;      // "fp32", "int8"
  std::map<std::string, std::string> file_sha256;  // every listed file
};

// Reads and validates ``<dir>/manifest.json``. Throws PackageError on any problem: missing
// file, malformed JSON, unknown format version, missing or ill-typed fields, unsupported
// preprocessing, a reserved field set (``preprocessing.roi_mask``), a model file that is not
// listed with a checksum.
Manifest load_manifest(const std::string& dir);

// Recomputes the SHA-256 of every file listed in the manifest; throws PackageError on the
// first missing file or mismatch.
void verify_checksums(const Manifest& m);

// The threshold for ``alpha`` (matched to 1e-9); throws UsageError listing the budgets
// the package was calibrated for.
const Threshold& find_threshold(const Precision& p, double alpha);

}  // namespace gutteil
