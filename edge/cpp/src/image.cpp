#include "image.hpp"

#include <cmath>
#include <cstdio>
#include <memory>
#include <string>

#include "errors.hpp"
#include "stb_image.h"

namespace gutteil {

Image decode_image(const std::string& path, std::int64_t max_pixels) {
  int w = 0, h = 0, channels = 0;
  if (stbi_info(path.c_str(), &w, &h, &channels) == 0) {
    const char* why = stbi_failure_reason();
    throw InputError(path + ": not a readable PNG or JPEG (" + (why ? why : "unknown") + ")");
  }
  if (static_cast<std::int64_t>(w) * h > max_pixels) {
    throw InputError(path + ": " + std::to_string(w) + "x" + std::to_string(h) +
                     " exceeds the pixel limit");
  }
  std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> data(
      stbi_load(path.c_str(), &w, &h, &channels, 3), &stbi_image_free);
  if (!data) {
    const char* why = stbi_failure_reason();
    throw InputError(path + ": decoding failed (" + (why ? why : "unknown") + ")");
  }
  Image img;
  img.width = w;
  img.height = h;
  img.rgb.assign(data.get(), data.get() + static_cast<std::size_t>(w) * h * 3);
  return img;
}

namespace {

// libImaging/Resample.c, Pillow 13: PRECISION_BITS = 32 - 8 - 2.
constexpr int kPrecisionBits = 32 - 8 - 2;

double bilinear_filter(double x) {
  if (x < 0.0) x = -x;
  if (x < 1.0) return 1.0 - x;
  return 0.0;
}

struct Coeffs {
  int ksize = 0;
  std::vector<int> bounds;  // (xmin, count) per output pixel
  std::vector<int> kk;      // ksize fixed-point weights per output pixel
};

// precompute_coeffs + normalize_coeffs_8bpc for box (0, in_size), filter support 1.0.
Coeffs precompute(int in_size, int out_size) {
  const float in0 = 0.0f;
  const float in1 = static_cast<float>(in_size);
  double scale = static_cast<double>(in1 - in0) / out_size;
  double filterscale = scale;
  if (filterscale < 1.0) filterscale = 1.0;
  const double support = 1.0 * filterscale;
  Coeffs c;
  c.ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
  c.bounds.resize(static_cast<std::size_t>(out_size) * 2);
  std::vector<double> pre(static_cast<std::size_t>(out_size) * c.ksize, 0.0);
  const double inv_filterscale = 1.0 / filterscale;
  for (int xx = 0; xx < out_size; ++xx) {
    const double center = in0 + (xx + 0.5) * scale;
    double ww = 0.0;
    int xmin = static_cast<int>(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    int xmax = static_cast<int>(center + support + 0.5);
    if (xmax > in_size) xmax = in_size;
    xmax -= xmin;
    double* k = &pre[static_cast<std::size_t>(xx) * c.ksize];
    int x = 0;
    for (; x < xmax; ++x) {
      const double w = bilinear_filter((x + xmin - center + 0.5) * inv_filterscale);
      k[x] = w;
      ww += w;
    }
    if (ww != 0.0) {
      for (x = 0; x < xmax; ++x) k[x] /= ww;
    }
    for (; x < c.ksize; ++x) k[x] = 0;
    c.bounds[static_cast<std::size_t>(xx) * 2] = xmin;
    c.bounds[static_cast<std::size_t>(xx) * 2 + 1] = xmax;
  }
  c.kk.resize(pre.size());
  for (std::size_t i = 0; i < pre.size(); ++i) {
    if (pre[i] < 0) {
      c.kk[i] = static_cast<int>(-0.5 + pre[i] * (1 << kPrecisionBits));
    } else {
      c.kk[i] = static_cast<int>(0.5 + pre[i] * (1 << kPrecisionBits));
    }
  }
  return c;
}

inline std::uint8_t clip8(int in) {
  const int v = in >> kPrecisionBits;  // arithmetic shift, as in Pillow's clip8
  if (v < 0) return 0;
  if (v > 255) return 255;
  return static_cast<std::uint8_t>(v);
}

// Horizontal pass over rows [offset, offset + out_h) of ``in``.
Image horizontal(const Image& in, int out_w, int out_h, int offset, const Coeffs& c) {
  Image out;
  out.width = out_w;
  out.height = out_h;
  out.rgb.resize(static_cast<std::size_t>(out_w) * out_h * 3);
  for (int yy = 0; yy < out_h; ++yy) {
    const std::uint8_t* line = &in.rgb[static_cast<std::size_t>(yy + offset) * in.width * 3];
    std::uint8_t* dst = &out.rgb[static_cast<std::size_t>(yy) * out_w * 3];
    for (int xx = 0; xx < out_w; ++xx) {
      const int xmin = c.bounds[static_cast<std::size_t>(xx) * 2];
      const int xmax = c.bounds[static_cast<std::size_t>(xx) * 2 + 1];
      const int* k = &c.kk[static_cast<std::size_t>(xx) * c.ksize];
      int ss0 = 1 << (kPrecisionBits - 1), ss1 = ss0, ss2 = ss0;
      for (int x = 0; x < xmax; ++x) {
        const std::uint8_t* px = line + static_cast<std::size_t>(x + xmin) * 3;
        ss0 += px[0] * k[x];
        ss1 += px[1] * k[x];
        ss2 += px[2] * k[x];
      }
      dst[xx * 3 + 0] = clip8(ss0);
      dst[xx * 3 + 1] = clip8(ss1);
      dst[xx * 3 + 2] = clip8(ss2);
    }
  }
  return out;
}

Image vertical(const Image& in, int out_h, const Coeffs& c) {
  Image out;
  out.width = in.width;
  out.height = out_h;
  out.rgb.resize(static_cast<std::size_t>(in.width) * out_h * 3);
  const std::size_t stride = static_cast<std::size_t>(in.width) * 3;
  for (int yy = 0; yy < out_h; ++yy) {
    const int* k = &c.kk[static_cast<std::size_t>(yy) * c.ksize];
    const int ymin = c.bounds[static_cast<std::size_t>(yy) * 2];
    const int ymax = c.bounds[static_cast<std::size_t>(yy) * 2 + 1];
    std::uint8_t* dst = &out.rgb[static_cast<std::size_t>(yy) * stride];
    for (int xx = 0; xx < in.width; ++xx) {
      int ss0 = 1 << (kPrecisionBits - 1), ss1 = ss0, ss2 = ss0;
      for (int y = 0; y < ymax; ++y) {
        const std::uint8_t* px = &in.rgb[static_cast<std::size_t>(y + ymin) * stride + xx * 3];
        ss0 += px[0] * k[y];
        ss1 += px[1] * k[y];
        ss2 += px[2] * k[y];
      }
      dst[xx * 3 + 0] = clip8(ss0);
      dst[xx * 3 + 1] = clip8(ss1);
      dst[xx * 3 + 2] = clip8(ss2);
    }
  }
  return out;
}

}  // namespace

Image resize_bilinear_pillow(const Image& in, int out_w, int out_h) {
  if (out_w <= 0 || out_h <= 0 || in.width <= 0 || in.height <= 0) {
    throw InputError("cannot resize an empty image or to an empty size");
  }
  const bool need_h = out_w != in.width;
  const bool need_v = out_h != in.height;
  if (!need_h && !need_v) return in;
  // ImagingResampleInner: run the vertical pass first only when the height shrinks by more
  // than twice as many pixels as the width.
  const bool horizontal_first =
      !((in.height - out_h) > 0 && (in.height - out_h) > (in.width - out_w) * 2);
  Coeffs cv;
  if ((need_h && horizontal_first) || need_v) cv = precompute(in.height, out_h);
  if (horizontal_first) {
    Image tmp;
    const Image* src = &in;
    if (need_h) {
      const int ybox_first = cv.bounds[0];
      const int ybox_last = cv.bounds[static_cast<std::size_t>(out_h) * 2 - 2] +
                            cv.bounds[static_cast<std::size_t>(out_h) * 2 - 1];
      for (int i = 0; i < out_h; ++i) cv.bounds[static_cast<std::size_t>(i) * 2] -= ybox_first;
      tmp = horizontal(in, out_w, ybox_last - ybox_first, ybox_first, precompute(in.width, out_w));
      src = &tmp;
    }
    return need_v ? vertical(*src, out_h, cv) : *src;
  }
  Image tmp = need_v ? vertical(in, out_h, cv) : in;
  return need_h ? horizontal(tmp, out_w, out_h, 0, precompute(in.width, out_w)) : tmp;
}

std::vector<float> to_nchw(const Image& img, float divide_by, const std::array<float, 3>& mean,
                           const std::array<float, 3>& std) {
  const std::size_t plane = static_cast<std::size_t>(img.width) * img.height;
  std::vector<float> out(plane * 3);
  for (std::size_t i = 0; i < plane; ++i) {
    for (std::size_t ch = 0; ch < 3; ++ch) {
      const float v = static_cast<float>(img.rgb[i * 3 + ch]) / divide_by;
      out[ch * plane + i] = (v - mean[ch]) / std[ch];
    }
  }
  return out;
}

}  // namespace gutteil
