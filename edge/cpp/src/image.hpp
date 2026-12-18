// Image decoding, resizing and tensor layout, exactly as the package manifest specifies.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace gutteil {

// 8-bit RGB, rows top to bottom, pixels interleaved (R, G, B).
struct Image {
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> rgb;
};

// Decodes a PNG or JPEG file with stb_image (the only formats compiled in) and converts it to
// 8-bit RGB. Throws InputError when the file cannot be read or decoded, or exceeds
// ``max_pixels``.
Image decode_image(const std::string& path, std::int64_t max_pixels = 50'000'000);

// Resizes with Pillow's BILINEAR filter as ``PIL.Image.resize`` applies it to an RGB image
// (Pillow 13, libImaging/Resample.c): a triangle filter whose support grows with the
// downscale factor (antialiasing), 22-bit fixed-point coefficients, separable passes with
// rounding to 8 bits in between, horizontal pass first unless the height shrinks much more
// than the width. The output is bit-identical to Pillow's for the same input pixels.
Image resize_bilinear_pillow(const Image& in, int out_width, int out_height);

// (1, 3, H, W) float32 tensor: (pixel / divide_by - mean[c]) / std[c], computed in float32 in
// that order, which is what the Python reference does with NumPy.
std::vector<float> to_nchw(const Image& img, float divide_by, const std::array<float, 3>& mean,
                           const std::array<float, 3>& std);

}  // namespace gutteil
