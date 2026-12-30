// Turns the matrices of GGUF files into those of the engine, while they are read.
//
// In a GGUF file, the scales stand between the weights, which are also in another order. The
// engine wants the weights in order, then a scale and a bias for every 32 of them. The types with
// one scale for 32 weights and up to 5 bits, and Q8_0, keep every weight as it is. The scales are
// rounded to bfloat16. Q6_K has a scale for 16 weights, so it is rounded to 8 bits, as are
// weights that are not quantized.
//
// Types with 2 or 3 bits become 4 bits. IQ3_S fits in them as it is, and IQ3_XXS and IQ2_XXS
// nearly do. The others have a scale for 16 weights, so fit_group looks for the closest 16 levels.
// The 16 levels of IQ4 are not evenly spaced, so they need 8 bits.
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

#include "ggml_grids.h"

namespace ggml {

constexpr int kGroup = 32;

// Values of ggml_type.
enum Type { F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8,
            Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ2_XXS = 16, IQ2_XS = 17,
            IQ3_XXS = 18, IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23, BF16 = 30,
            MXFP4 = 39 };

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
    case Q2_K: return {256, 84};
    case Q3_K: return {256, 110};
    case Q4_K: return {256, 144};
    case Q5_K: return {256, 176};
    case Q6_K: return {256, 210};
    case IQ2_XXS: return {256, 66};
    case IQ2_XS: return {256, 74};
    case IQ2_S: return {256, 82};
    case IQ3_XXS: return {256, 98};
    case IQ3_S: return {256, 110};
    case IQ4_NL: return {32, 18};
    case IQ4_XS: return {256, 136};
    case MXFP4: return {32, 17};
  }
  return {0, 0};
}

inline bool has_few_bits(int type) {  // 2 or 3
  return type == Q2_K || type == Q3_K || type == IQ2_XXS || type == IQ2_XS || type == IQ2_S ||
         type == IQ3_XXS || type == IQ3_S;
}

// Whether a type fits in 4 bits.
inline bool has_four_bits(int type) {
  return type == Q4_0 || type == Q4_1 || type == Q4_K || has_few_bits(type);
}

// Whether the bias of a group follows from its scale.
inline bool is_symmetric(int type) {
  return type != Q4_1 && type != Q5_1 && type != Q4_K && type != Q5_K && !has_few_bits(type);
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

// Finds 16 evenly spaced levels for weights that have others. These are often halfway between two,
// and several choices are often as good. kTie makes sure that rounding does not decide then.
constexpr float kTie = 1e-4f;
inline void fit_group(const float* x, Group& g) {
  float least = x[0], most = x[0], sum = 0;
  for (int i = 0; i < kGroup; i++)
    least = std::min(least, x[i]), most = std::max(most, x[i]), sum += x[i];
  g.scale = 0, g.bias = least;
  memset(g.code, 0, kGroup);
  if (most <= least) return;
  float best = -1;
  // With fewer levels in use, more of the weights' own ones may be close to one of them.
  for (int steps = 15; steps >= 7; steps--) {
    const float up = steps / (most - least);
    float code[kGroup], codes = 0, squares = 0, products = 0;
    for (int i = 0; i < kGroup; i++) {
      code[i] = std::rint((x[i] - least) * up - kTie);
      codes += code[i], squares += code[i] * code[i], products += code[i] * x[i];
    }
    // The line through these points with the smallest squared distance.
    const float spread = squares - codes * codes / kGroup;
    const float along = products - codes * sum / kGroup;
    const float explained = along * along / spread;
    if (explained <= best * (1 + kTie)) continue;
    best = explained;
    g.scale = along / spread;
    g.bias = (sum - g.scale * codes) / kGroup;
    for (int i = 0; i < kGroup; i++) g.code[i] = code[i];
  }
}

// The IQ types have the sizes of 4 or 8 neighbours as a row of a table, and their signs apart.
constexpr float kSizes2[] = {8, 25, 43, 0};
constexpr float kSizes3Small[] = {4, 12, 20, 28, 36, 44, 52, 62};
constexpr float kSizes3[] = {1, 3, 5, 7, 9, 11, 13, 15};
constexpr int8_t kLevels4[] = {-127, -104, -83, -65, -49, -35, -22, -10,
                               1,    13,   25,  38,  53,  69,  89,  113};

// A row for count neighbours with a number of bits for each. Bit i of signs is for the i-th.
inline void read_row(uint16_t row, int count, int bits, const float* sizes, int signs, float scale,
                     float* x) {
  for (int i = 0; i < count; i++) {
    const float size = scale * sizes[row >> i * bits & ((1 << bits) - 1)];
    x[i] = signs >> i & 1 ? -size : size;
  }
}

// The last of 8 signs makes the number of negative ones even.
inline int with_last_sign(int seven) { return seven | (__builtin_popcount(seven) & 1) << 7; }

// Reads the part-th group of a block whose type has 2 or 3 bits.
inline void read_few_bits(int type, const uint8_t* b, int part, float* x) {
  const float unit = half_at(b);  // in most types
  switch (type) {
    case Q2_K: {
      const uint8_t* q = b + 16 + part / 4 * 32;
      for (int i = 0; i < kGroup; i++) {
        const uint8_t s = b[part * 2 + i / 16];
        x[i] = half_at(b + 80) * (s & 15) * (q[i] >> part % 4 * 2 & 3) - half_at(b + 82) * (s >> 4);
      }
      return;
    }
    case Q3_K: {
      const uint8_t *q = b + 32 + part / 4 * 32, *s = b + 96;
      float scale[2];
      for (int k = 0; k < 2; k++) {
        const int i = part * 2 + k, low = i < 8 ? s[i] & 15 : s[i - 8] >> 4;
        scale[k] = half_at(b + 108) * ((low | (s[8 + i % 4] >> i / 4 * 2 & 3) << 4) - 32);
      }
      for (int i = 0; i < kGroup; i++)
        x[i] = scale[i / 16] * ((q[i] >> part % 4 * 2 & 3) - (b[i] >> part & 1 ? 0 : 4));
      return;
    }
    case IQ2_XXS: {
      const uint8_t* rows = b + 2 + part * 8;
      const uint32_t rest = read<uint32_t>(rows + 4);
      const float scale = unit * (0.5f + (rest >> 28)) / 4;
      for (int k = 0; k < 4; k++)
        read_row(kPairs8x256[rows[k]], 8, 2, kSizes2, with_last_sign(rest >> 7 * k & 127), scale,
                 x + k * 8);
      return;
    }
    case IQ2_XS:
    case IQ2_S: {
      const uint8_t scales = b[(type == IQ2_XS ? 66 : 74) + part];
      for (int k = 0; k < 4; k++) {
        const float scale = unit * (0.5f + (k < 2 ? scales & 15 : scales >> 4)) / 4;
        if (type == IQ2_XS) {
          const uint16_t row = read<uint16_t>(b + 2 + part * 8 + k * 2);
          read_row(kPairs8x512[row & 511], 8, 2, kSizes2, with_last_sign(row >> 9), scale,
                   x + k * 8);
        } else {
          const int row = b[2 + part * 4 + k] | (b[66 + part] >> 2 * k & 3) << 8;
          read_row(kPairs8x1024[row], 8, 2, kSizes2, b[34 + part * 4 + k], scale, x + k * 8);
        }
      }
      return;
    }
    case IQ3_XXS: {
      const uint8_t* rows = b + 2 + part * 8;
      const uint32_t rest = read<uint32_t>(b + 66 + part * 4);
      const float scale = unit * (0.5f + (rest >> 28)) / 2;
      for (int k = 0; k < 8; k++)
        read_row(kTriples4x256[rows[k]], 4, 3, kSizes3Small,
                 with_last_sign(rest >> k / 2 * 7 & 127) >> k % 2 * 4, scale, x + k * 4);
      return;
    }
    case IQ3_S: {
      const uint8_t* rows = b + 2 + part * 8;
      const float scale = unit * (1 + 2 * (b[106 + part / 2] >> part % 2 * 4 & 15));
      for (int k = 0; k < 8; k++)
        read_row(kTriples4x512[rows[k] | (b[66 + part] >> k & 1) << 8], 4, 3, kSizes3,
                 b[74 + part * 4 + k / 2] >> k % 2 * 4, scale, x + k * 4);
      return;
    }
  }
}

// Reads the part-th group of a block.
inline void read_group(int type, const uint8_t* b, int part, Group& g) {
  float x[kGroup];
  if (has_few_bits(type)) {
    read_few_bits(type, b, part, x);
    fit_group(x, g);
    round_scale(g);
    return;
  }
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
    case IQ4_NL:
    case IQ4_XS: {
      int scale = 1;
      if (type == IQ4_XS)
        scale = ((b[4 + part / 2] >> part % 2 * 4 & 15) |
                 (read<uint16_t>(b + 2) >> 2 * part & 3) << 4) - 32;
      split_nibbles(b + (type == IQ4_NL ? 2 : 8 + part * 16), g.code);
      for (int i = 0; i < kGroup; i++) g.code[i] = kLevels4[g.code[i]] + 128;
      g.scale = round_bfloat(half_at(b) * scale);
      g.bias = -128 * g.scale;
      return;
    }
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

// Writes a row of groups with bits per weight. biases can be null.
inline void write_groups(int type, const uint8_t* row, const int32_t* from_columns, int groups,
                         int bits, uint8_t* w, uint16_t* scales, uint16_t* biases) {
  const Block block = block_of(type);
  const int parts = block.weights / kGroup;
  for (int i = 0; i < groups; i++) {
    const int from = from_columns ? from_columns[i] : i;
    Group g;
    read_group(type, row + (uint64_t)(from / parts) * block.bytes, from % parts, g);
    if (bits == 8) memcpy(w, g.code, kGroup), w += kGroup;
    else
      for (int k = 0; k < kGroup; k += 2) *w++ = g.code[k] | g.code[k + 1] << 4;
    scales[i] = to_bfloat(g.scale);
    if (biases) biases[i] = to_bfloat(g.bias);
  }
}

// The same for MXFP4, whose codes and scales stay as they are.
inline void write_tiny_groups(const uint8_t* row, int groups, uint8_t* w, uint8_t* scales) {
  for (int i = 0; i < groups; i++, row += 17) {
    uint8_t code[kGroup];
    split_nibbles(row + 1, code);
    for (int k = 0; k < kGroup; k += 2) *w++ = code[k] | code[k + 1] << 4;
    scales[i] = row[0];
  }
}

// Writes [rows][in] weights with bits each, and their scales and biases in bfloat16. biases
// can be null for symmetric types. The scales of MXFP4 take a byte. See ulm_set_ggml for the rest.
inline bool convert(const char* path, uint64_t offset, int type, int in, int rows,
                    const int32_t* from_row, const int32_t* from_columns, int bits, uint8_t* w,
                    uint16_t* scales, uint16_t* biases) {
  const int fd = open(path, O_RDONLY);
  if (fd < 0) return false;
  const uint64_t row = row_bytes(type, in);
  const int groups = in / kGroup;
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
      const uint64_t at = (uint64_t)r * groups;
      if (type == MXFP4) write_tiny_groups(source, groups, to, (uint8_t*)scales + at);
      else write_groups(type, source, from_columns, groups, bits, to, scales + at,
                        biases ? biases + at : nullptr);
    }
  });
  close(fd);
  return !failed;
}

}  // namespace ggml
