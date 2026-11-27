#include "util/image_io.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4244 4267 4334 4456 4996)
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wsign-compare"
#endif
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb/stb_image_write.h"
#include "gif-h/gif.h"
#if defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace lenia {

static uint8_t to_u8(float v) {
  if (!(v > 0.0f)) return 0;  // also maps NaN to 0
  if (v >= 1.0f) return 255;
  return static_cast<uint8_t>(std::lround(v * 255.0f));
}

Image state_to_image(const HostState& st, int max_dim) {
  int scale_num = 1, scale_den = 1;
  int big = std::max(st.nx, st.ny);
  if (max_dim > 0 && big > max_dim) {
    scale_num = max_dim;
    scale_den = big;
  }
  Image img;
  img.w = std::max(1, static_cast<int>(static_cast<long long>(st.nx) * scale_num / scale_den));
  img.h = std::max(1, static_cast<int>(static_cast<long long>(st.ny) * scale_num / scale_den));
  img.rgb.resize(static_cast<size_t>(img.w) * img.h * 3);
  for (int y = 0; y < img.h; ++y) {
    int sy = static_cast<int>(static_cast<long long>(y) * st.ny / img.h);
    for (int x = 0; x < img.w; ++x) {
      int sx = static_cast<int>(static_cast<long long>(x) * st.nx / img.w);
      for (int c = 0; c < 3; ++c) img.rgb[(static_cast<size_t>(y) * img.w + x) * 3 + c] = to_u8(st.at(sx, sy, c));
    }
  }
  return img;
}

void write_png(const std::string& path, const Image& img) {
  if (!stbi_write_png(path.c_str(), img.w, img.h, 3, img.rgb.data(), img.w * 3))
    throw std::runtime_error("cannot write PNG '" + path + "'");
}

struct GifRecorder::Impl {
  GifWriter writer{};
  std::vector<uint8_t> rgba;
};

GifRecorder::GifRecorder() : impl_(new Impl) {}
GifRecorder::~GifRecorder() {
  if (open_) close();
}

void GifRecorder::open(const std::string& path, int w, int h, int delay_cs) {
  if (open_) close();
  if (!GifBegin(&impl_->writer, path.c_str(), static_cast<uint32_t>(w), static_cast<uint32_t>(h),
                static_cast<uint32_t>(delay_cs)))
    throw std::runtime_error("cannot write GIF '" + path + "'");
  open_ = true;
  w_ = w;
  h_ = h;
  delay_ = delay_cs;
  frames_ = 0;
  path_ = path;
  impl_->rgba.assign(static_cast<size_t>(w) * h * 4, 255);
}

void GifRecorder::add_frame(const Image& img) {
  if (!open_) throw std::runtime_error("GifRecorder: not open");
  if (img.w != w_ || img.h != h_) throw std::runtime_error("GifRecorder: frame size mismatch");
  for (size_t i = 0, n = static_cast<size_t>(w_) * h_; i < n; ++i) {
    impl_->rgba[i * 4 + 0] = img.rgb[i * 3 + 0];
    impl_->rgba[i * 4 + 1] = img.rgb[i * 3 + 1];
    impl_->rgba[i * 4 + 2] = img.rgb[i * 3 + 2];
    impl_->rgba[i * 4 + 3] = 255;
  }
  GifWriteFrame(&impl_->writer, impl_->rgba.data(), static_cast<uint32_t>(w_), static_cast<uint32_t>(h_),
                static_cast<uint32_t>(delay_));
  ++frames_;
}

void GifRecorder::close() {
  if (!open_) return;
  GifEnd(&impl_->writer);
  open_ = false;
}

}  // namespace lenia
