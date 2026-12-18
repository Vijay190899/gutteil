// Error types of the runner. Each has a stable code (printed in JSON) and a process exit code,
// mirroring the error taxonomy of the Python package (gutteil.errors).
#pragma once

#include <stdexcept>
#include <string>
#include <utility>

namespace gutteil {

class Error : public std::runtime_error {
 public:
  Error(std::string code, int exit_code, const std::string& message)
      : std::runtime_error(message), code_(std::move(code)), exit_code_(exit_code) {}
  const std::string& code() const noexcept { return code_; }
  int exit_code() const noexcept { return exit_code_; }

 private:
  std::string code_;
  int exit_code_;
};

// The model package is unusable: missing or malformed manifest, checksum mismatch,
// a model whose inputs or outputs disagree with the manifest.
class PackageError : public Error {
 public:
  explicit PackageError(const std::string& message) : Error("bad_package", 2, message) {}
};

// One input image could not be used (unreadable, undecodable, too large).
class InputError : public Error {
 public:
  explicit InputError(const std::string& message) : Error("bad_input", 3, message) {}
};

// ONNX Runtime failed, or the model produced a value the decision cannot use (NaN).
class RuntimeFailure : public Error {
 public:
  explicit RuntimeFailure(const std::string& message) : Error("runtime_error", 4, message) {}
};

// The command line is wrong.
class UsageError : public Error {
 public:
  explicit UsageError(const std::string& message) : Error("bad_usage", 64, message) {}
};

}  // namespace gutteil
