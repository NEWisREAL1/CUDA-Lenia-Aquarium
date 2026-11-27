// Deterministic, platform-independent RNG.
// Never use std::uniform_real_distribution: its output differs between MSVC and gcc.
#pragma once
#include <cstdint>

namespace lenia {

// splitmix64: used to expand a user seed into PCG state.
inline uint64_t splitmix64(uint64_t& x) {
  uint64_t z = (x += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

// PCG32 (XSH RR), O'Neill 2014.
class Pcg32 {
 public:
  explicit Pcg32(uint64_t seed) {
    uint64_t s = seed;
    state_ = splitmix64(s);
    inc_ = splitmix64(s) | 1ull;
    next_u32();
  }
  uint32_t next_u32() {
    uint64_t old = state_;
    state_ = old * 6364136223846793005ull + inc_;
    uint32_t xorshifted = static_cast<uint32_t>(((old >> 18u) ^ old) >> 27u);
    uint32_t rot = static_cast<uint32_t>(old >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((32u - rot) & 31u));
  }
  // Uniform in [0,1) with 32 bits of resolution (exactly representable in double).
  double uniform01() { return next_u32() * (1.0 / 4294967296.0); }

 private:
  uint64_t state_ = 0, inc_ = 1;
};

}  // namespace lenia
