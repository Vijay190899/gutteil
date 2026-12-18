// SHA-256 (FIPS 180-4) for checking the files of a model package against its manifest.
//
// ``Sha256`` is a portable implementation (about 0.4 GB/s on an M5 core). ``sha256_file``
// uses the operating system's hardware-accelerated SHA-256 where one is always present
// (CommonCrypto on macOS) and the portable class elsewhere (FAIL-012).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace gutteil {

class Sha256 {
 public:
  Sha256();
  void update(const std::uint8_t* data, std::size_t len);
  std::string hexdigest();  // finalises; the object must not be updated afterwards

 private:
  void block(const std::uint8_t* p);
  std::array<std::uint32_t, 8> h_;
  std::array<std::uint8_t, 64> buf_{};
  std::size_t buf_len_ = 0;
  std::uint64_t total_ = 0;
};

std::string sha256_hex(const std::string& data);

// Hex SHA-256 of a file, streamed; throws std::runtime_error when it cannot be read.
std::string sha256_file(const std::string& path);

// Which implementation sha256_file uses: "commoncrypto" or "portable".
const char* sha256_backend();

}  // namespace gutteil
