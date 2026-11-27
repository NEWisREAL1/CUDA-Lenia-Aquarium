// Visual outputs: state -> RGB8 (3 channels map directly to R,G,B), PNG snapshots, animated GIF.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/state.h"

namespace lenia {

struct Image {
  int w = 0, h = 0;
  std::vector<uint8_t> rgb;  // w*h*3
};

// clip(v,0,1)*255 per channel; nearest-neighbour downscale so max(w,h) <= max_dim (0 = no limit).
Image state_to_image(const HostState& st, int max_dim = 0);

void write_png(const std::string& path, const Image& img);

// Animated GIF writer (gif.h). Frames must all have the same size.
class GifRecorder {
 public:
  GifRecorder();
  ~GifRecorder();
  GifRecorder(const GifRecorder&) = delete;
  GifRecorder& operator=(const GifRecorder&) = delete;

  void open(const std::string& path, int w, int h, int delay_cs);
  void add_frame(const Image& img);
  void close();
  bool is_open() const { return open_; }
  int frames() const { return frames_; }

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  bool open_ = false;
  int w_ = 0, h_ = 0, delay_ = 4, frames_ = 0;
  std::string path_;
};

}  // namespace lenia
