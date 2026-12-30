// Turns the matrices of GGUF files into those of the engine, while they are read.
//
// In a GGUF file, the scales stand between the weights, which are also in another order. The
// engine wants the weights in order, then a scale and a bias for every 32 of them. The types with
// one scale for 32 weights and up to 5 bits, and Q8_0, keep every weight as it is. The scales are
// rounded to bfloat16. Q6_K has a scale for 16 weights, so it is rounded to 8 bits, as are
// weights that are not quantized.
#pragma once
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ggml {

constexpr int kGroup = 32;

// Values of ggml_type.
enum Type { F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8,
            Q4_K = 12, Q5_K = 13, Q6_K = 14, BF16 = 30 };

struct Block {
  int weights, bytes;
};

inline Block block_of(int type) {
  switch (type) {
    case F32: return {32, 128};
    case F16: case BF16: return {32, 64};
    case Q4_0: return {32, 18};
    case Q4_1: return {32, 20};
    case Q5_0: return {32, 22};
    case Q5_1: return {32, 24};
    case Q8_0: return {32, 34};
    case Q4_K: return {256, 144};
    case Q5_K: return {256, 176};
    case Q6_K: return {256, 210};
  }
  return {0, 0};
}

inline bool has_four_bits(int type) { return type == Q4_0 || type == Q4_1 || type == Q4_K; }

// Whether the bias of a group follows from its scale.
inline bool is_symmetric(int type) {
  return type != Q4_1 && type != Q5_1 && type != Q4_K && type != Q5_K;
}

// The bytes of a row of so many weights, or 0 if the engine cannot use it.
inline uint64_t row_bytes(int type, int in) {
  const Block b = block_of(type);
  return b.weights && in % b.weights == 0 ? (uint64_t)in / b.weights * b.bytes : 0;
}

template <typename N>
inline N read(const uint8_t* from) {
  N value;
  memcpy(&value, from, sizeof value);
  return value;
}

inline float half_at(const uint8_t* from) { return read<_Float16>(from); }

inline uint16_t to_bfloat(float x) {
  uint32_t bits;
  memcpy(&bits, &x, 4);
  return (bits + 0x7fff + (bits >> 16 & 1)) >> 16;
}

inline float round_bfloat(float x) {
  const uint32_t bits = (uint32_t)to_bfloat(x) << 16;
  memcpy(&x, &bits, 4);
  return x;
}

// 32 weights are scale * code + bias.
struct Group {
  uint8_t code[kGroup];
  float scale, bias;
};

inline void split_nibbles(const uint8_t* q, uint8_t* code) {
  for (int i = 0; i < 16; i++) code[i] = q[i] & 15, code[i + 16] = q[i] >> 4;
}

// Codes from 1 to 255 with 128 as zero.
inline void round_group(const float* x, Group& g) {
  float largest = 0;
  for (int i = 0; i < kGroup; i++) largest = std::max(largest, std::fabs(x[i]));
  g.scale = round_bfloat(largest / 127);
  g.bias = -128 * g.scale;
  const float up = g.scale > 0 ? 1 / g.scale : 0;
  for (int i = 0; i < kGroup; i++)
    g.code[i] = 128 + (int)std::clamp(std::rint(x[i] * up), -127.0f, 127.0f);
}

// Rounds the scale, and makes up for that in the bias, so that the mean of the weights stays.
inline void round_scale(Group& g) {
  int sum = 0;
  for (int i = 0; i < kGroup; i++) sum += g.code[i];
  const float scale = round_bfloat(g.scale);
  g.bias += (g.scale - scale) * sum / kGroup;
  g.scale = scale;
}

// Reads the part-th group of a block.
inline void read_group(int type, const uint8_t* b, int part, Group& g) {
  float x[kGroup];
  switch (type) {
    case Q4_0:
      split_nibbles(b + 2, g.code);
      g.scale = round_bfloat(half_at(b));
      g.bias = -8 * g.scale;
      return;
    case Q4_1:
      split_nibbles(b + 4, g.code);
      g.scale = half_at(b);
      g.bias = half_at(b + 2);
      round_scale(g);
      return;
    case Q5_0:
    case Q5_1: {
      const int before = type == Q5_0 ? 2 : 4;
      const uint32_t high = read<uint32_t>(b + before);
      split_nibbles(b + before + 4, g.code);
      for (int i = 0; i < kGroup; i++) g.code[i] |= (high >> i & 1) << 4;
      g.scale = half_at(b);
      if (type == Q5_1) {
        g.bias = half_at(b + 2);
        round_scale(g);
        return;
      }
      for (int i = 0; i < kGroup; i++) g.code[i] += 128 - 16;  // the middle of 8 bits
      g.scale = round_bfloat(g.scale);
      g.bias = -128 * g.scale;
      return;
    }
    case Q8_0:
      for (int i = 0; i < kGroup; i++) g.code[i] = b[2 + i] ^ 128;
      g.scale = round_bfloat(half_at(b));
      g.bias = -128 * g.scale;
      return;
    case Q4_K:
    case Q5_K: {
      const uint8_t *s = b + 4, *q = b + (type == Q4_K ? 16 : 48) + part / 2 * 32;
      for (int i = 0; i < kGroup; i++) g.code[i] = part % 2 ? q[i] >> 4 : q[i] & 15;
      if (type == Q5_K)
        for (int i = 0; i < kGroup; i++) g.code[i] |= (b[16 + i] >> part & 1) << 4;
      const int scale = part < 4 ? s[part] & 63 : (s[part + 4] & 15) | s[part - 4] >> 6 << 4;
      const int least = part < 4 ? s[part + 4] & 63 : s[part + 4] >> 4 | s[part] >> 6 << 4;
      g.scale = half_at(b) * scale;
      g.bias = -half_at(b + 2) * least;
      round_scale(g);
      return;
    }
    case Q6_K: {
      const int half = part / 4, quarter = part % 4;
      const uint8_t *low = b + half * 64 + quarter % 2 * 32, *high = b + 128 + half * 32;
      const float scale = half_at(b + 208);
      for (int i = 0; i < kGroup; i++) {
        const int q = (quarter < 2 ? low[i] & 15 : low[i] >> 4) | (high[i] >> quarter * 2 & 3) << 4;
        x[i] = scale * (int8_t)b[192 + part * 2 + i / 16] * (q - 32);
      }
      break;
    }
    case F32: memcpy(x, b, sizeof x); break;
    case F16:
      for (int i = 0; i < kGroup; i++) x[i] = half_at(b + i * 2);
      break;
    case BF16:
      for (int i = 0; i < kGroup; i++) {
        const uint32_t bits = (uint32_t)read<uint16_t>(b + i * 2) << 16;
        memcpy(&x[i], &bits, 4);
      }
      break;
  }
  round_group(x, g);
}

// Writes [rows][in] weights with bits each, and their scales and biases in bfloat16. biases
// can be null for symmetric types. See ulm_set_ggml for the rest.
inline bool convert(const char* path, uint64_t offset, int type, int in, int rows,
                    const int32_t* from_row, const int32_t* from_columns, int bits, uint8_t* w,
                    uint16_t* scales, uint16_t* biases) {
  const int fd = open(path, O_RDONLY);
  if (fd < 0) return false;
  const Block block = block_of(type);
  const uint64_t row = row_bytes(type, in);
  const int groups = in / kGroup, parts = block.weights / kGroup;
  const int chunk = (int)std::max<uint64_t>(1, (4 << 20) / row);  // rows that a thread takes
  std::atomic<bool> failed{false}, *stop = &failed;  // blocks copy what they use
  dispatch_apply((rows + chunk - 1) / chunk, DISPATCH_APPLY_AUTO, ^(size_t c) {
    const int first = (int)c * chunk, last = std::min(rows, first + chunk);
    std::vector<uint8_t> data((last - first) * row);
    for (int r = first, end; r < last && !*stop; r = end) {  // rows that are neighbours in the file
      for (end = r + 1; end < last && (!from_row || from_row[end] == from_row[end - 1] + 1);) end++;
      const uint64_t size = (end - r) * row, start = offset + (from_row ? from_row[r] : r) * row;
      for (uint64_t done = 0; done < size && !*stop;) {
        const ssize_t got = pread(fd, &data[(r - first) * row + done], size - done, start + done);
        if (got <= 0) *stop = true;
        else done += got;
      }
    }
    for (int r = first; r < last && !*stop; r++) {
      const uint8_t* source = &data[(r - first) * row];
      uint8_t* to = w + (uint64_t)r * in * bits / 8;
      for (int i = 0; i < groups; i++) {
        const int from = from_columns ? from_columns[i] : i;
        Group g;
        read_group(type, source + (uint64_t)(from / parts) * block.bytes, from % parts, g);
        if (bits == 8) memcpy(to, g.code, kGroup), to += kGroup;
        else
          for (int k = 0; k < kGroup; k += 2) *to++ = g.code[k] | g.code[k + 1] << 4;
        scales[(uint64_t)r * groups + i] = to_bfloat(g.scale);
        if (biases) biases[(uint64_t)r * groups + i] = to_bfloat(g.bias);
      }
    }
  });
  close(fd);
  return !failed;
}

}  // namespace ggml
