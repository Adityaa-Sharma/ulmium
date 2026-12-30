// Metal kernels for encoders: small transformers in which the tokens of a text see each other.
//
// A step is a flat list of tokens from many texts, without padding between them. Activations
// have 32 bits, as those of EmbeddingGemma outgrow 16. Python compiles this file with:
//   TENSOR   whether to use the GPU's neural accelerators
//   Weight   the type of the matrices: half with the accelerators, float without
//
// How things lie in memory:
//   stream   [tokens][width]
//   heads    [tokens][heads][head elements]
//   weights  [outputs][inputs]
// There is room for a multiple of 32 tokens. What lies after the last one is never used.
using namespace metal;
#if TENSOR
using namespace mpp::tensor_ops;
constant constexpr auto ANY = dynamic_extent;
constant constexpr auto ADD_UP = matmul2d_descriptor::mode::multiply_accumulate;
#endif

constant int IN [[function_constant(0)]];
constant int OUT [[function_constant(1)]];

// ---------------------------------------------------------------- embeddings

constant int ABSOLUTE [[function_constant(2)]];  // learned vectors for positions and types
constant int BITS [[function_constant(3)]];  // of the table: 4, 8, or 16 if it is not quantized
constant constexpr int GROUP = 64;

kernel void embed(device const uchar* table [[buffer(0)]],
                  device const half* scales [[buffer(1)]],  // of quantized tables
                  device const half* biases [[buffer(2)]],
                  device const half* positions [[buffer(3)]],
                  device const half* types [[buffer(4)]],
                  device const int4* tokens [[buffer(5)]],  // id, position, type
                  device float* stream [[buffer(6)]],
                  constant float& scale [[buffer(7)]],
                  uint2 at [[thread_position_in_grid]]) {
  const int4 t = tokens[at.y];
  const ulong i = ulong(t.x) * OUT + at.x;
  float x;
  if (BITS == 16) {
    x = ((device const half*)table)[i];
  } else {
    const int code = BITS == 8 ? table[i] : table[i / 2] >> (i % 2 * 4) & 15;
    x = code * float(scales[i / GROUP]) + float(biases[i / GROUP]);
  }
  x *= scale;
  if (ABSOLUTE) x += float(positions[ulong(t.y) * OUT + at.x]) + float(types[t.z * OUT + at.x]);
  stream[ulong(at.y) * OUT + at.x] = x;
}

// ---------------------------------------------------------------- products

constant int ACTIVATION [[function_constant(4)]];
constant constexpr int GELU = 1, TANH_GELU = 2;  // or 0 for none

// Within 1.2e-7 of the real one (W. J. Cody, or Numerical Recipes, chapter 6.2).
inline float erfc_of(float x) {
  const float z = abs(x), t = 1.0f / (1.0f + 0.5f * z);
  float p = 0.17087277f;
  p = p * t - 0.82215223f;
  p = p * t + 1.48851587f;
  p = p * t - 1.13520398f;
  p = p * t + 0.27886807f;
  p = p * t - 0.18628806f;
  p = p * t + 0.09678418f;
  p = p * t + 0.37409196f;
  p = p * t + 1.00002368f;
  p = t * exp(-z * z - 1.26551223f + p * t);
  return x < 0 ? 2.0f - p : p;
}

inline float activate(float x) {
  if (ACTIVATION == GELU) return x * 0.5f * erfc_of(x * -M_SQRT1_2_F);
  if (ACTIVATION == TANH_GELU) {
    // tanh is 1 long before 9, and its exp() would overflow later.
    return 0.5f * x * (1.0f + tanh(clamp(0.7978845608f * (x + 0.044715f * x * x * x), -9.0f, 9.0f)));
  }
  return x;
}

// Every simdgroup makes 32 tokens x 64 outputs with the accelerators, and 16 x 16 without.
constant constexpr int ROWS = TENSOR ? 32 : 16, COLUMNS = TENSOR ? 64 : 16;

kernel void product(device float* x [[buffer(0)]],
                    device Weight* weights [[buffer(1)]],
                    device const float* bias [[buffer(2)]],
                    device float* y [[buffer(3)]],
                    uint2 tg [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
  const int out = tg.x * COLUMNS, tok = tg.y * ROWS;
  x += ulong(tok) * IN;
  weights += ulong(out) * IN;
  y += ulong(tok) * OUT + out;
  bias += out;
#if TENSOR
  using X = tensor<device float, extents<int, ANY, ROWS>, tensor_inline>;
  using W = tensor<device Weight, extents<int, ANY, COLUMNS>, tensor_inline>;
  matmul2d<matmul2d_descriptor(ROWS, COLUMNS, int(ANY), false, true), execution_simdgroup> multiply;
  auto made = multiply.template get_destination_cooperative_tensor<X, W, float>();
  X a(x, extents<int, ANY, ROWS>(IN));
  W b(weights, extents<int, ANY, COLUMNS>(IN));
  multiply.run(a, b, made);
#pragma clang loop unroll(full)
  for (ushort i = 0; i < made.get_capacity(); i++) {
    if (!made.is_valid_element(i)) continue;
    const auto at = made.get_multidimensional_index(i);
    y[ulong(at[1]) * OUT + at[0]] = activate(made[i] + bias[at[0]]);
  }
#else
  simdgroup_float8x8 sums[2][2];
  for (int r = 0; r < 2; r++)
    for (int c = 0; c < 2; c++) sums[r][c] = simdgroup_float8x8(0.0f);
  for (int i = 0; i < IN; i += 8) {
    simdgroup_float8x8 a[2], b[2];
#pragma clang loop unroll(full)
    for (int j = 0; j < 2; j++) {
      simdgroup_load(a[j], x + j * 8 * IN + i, IN);
      simdgroup_load(b[j], weights + j * 8 * IN + i, IN, ulong2(0), true);
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < 2; r++)
#pragma clang loop unroll(full)
      for (int c = 0; c < 2; c++) simdgroup_multiply_accumulate(sums[r][c], a[r], b[c], sums[r][c]);
  }
  for (int r = 0; r < 2; r++)
    for (int c = 0; c < 2; c++) simdgroup_store(sums[r][c], y + r * 8 * OUT + c * 8, OUT);
  simdgroup_barrier(mem_flags::mem_device);
  for (int i = lane; i < 256; i += 32) {
    device float& z = y[i / 16 * OUT + i % 16];
    z = activate(z + bias[i % 16]);
  }
#endif
}

kernel void times(device float* x [[buffer(0)]],
                  device const float* y [[buffer(1)]],
                  uint2 at [[thread_position_in_grid]]) {
  const ulong i = ulong(at.y) * OUT + at.x;
  x[i] *= y[i];
}

// ---------------------------------------------------------------- norms

constant int NORM [[function_constant(5)]];
constant constexpr int LAYER = 1, RMS = 2;
// What is added to the stream first: nothing, what a layer made, or that after an RMS norm.
constant int ADDS [[function_constant(6)]];
constant int KEEPS [[function_constant(7)]];  // the sum in the stream, not only its norm

inline float together(float mine, uint sg, uint sgs, threadgroup float* shared) {
  shared[sg] = simd_sum(mine);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sum = 0;
  for (uint i = 0; i < sgs; i++) sum += shared[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return sum / IN;
}

// to = norm(stream + made) * scale + shift. A threadgroup is a token, and a thread 4 values.
kernel void norm(device float4* stream [[buffer(0)]],
                 device const float4* made [[buffer(1)]],
                 device const float4* gain [[buffer(2)]],  // of the norm of what is added
                 device const float4* scale [[buffer(3)]],
                 device const float4* shift [[buffer(4)]],
                 device float4* to [[buffer(5)]],
                 constant float& eps [[buffer(6)]],
                 uint2 tg [[threadgroup_position_in_grid]],
                 uint i [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]],
                 uint sgs [[simdgroups_per_threadgroup]],
                 threadgroup float* shared [[threadgroup(0)]]) {
  const ulong at = ulong(tg.x) * (IN / 4) + i;
  float4 x = stream[at];
  if (ADDS) {
    float4 y = made[at];
    if (ADDS == 2) y *= rsqrt(together(dot(y, y), sg, sgs, shared) + eps) * gain[i];
    x += y;
    if (KEEPS) stream[at] = x;
  }
  if (NORM == LAYER) x -= together(dot(x, 1.0f), sg, sgs, shared);
  x *= rsqrt(together(dot(x, x), sg, sgs, shared) + eps);
  to[at] = x * scale[i] + (NORM == LAYER ? shift[i] : 0.0f);
}

// ---------------------------------------------------------------- attention

constant int WIDTH [[function_constant(8)]];  // elements per head
constant int HEADS [[function_constant(9)]];
constant int KV_HEADS [[function_constant(10)]];

// Normalizes queries or keys, and rotates them by their position. A threadgroup is a head.
kernel void rotate(device float* heads [[buffer(0)]],
                   device const float* gain [[buffer(1)]],
                   device const float* speeds [[buffer(2)]],
                   device const int4* tokens [[buffer(3)]],
                   constant float& eps [[buffer(4)]],
                   uint2 tg [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
  const int half_ = WIDTH / 2;
  heads += (ulong(tg.y) * HEADS + tg.x) * WIDTH;
  float squares = 0;
  for (int i = lane; i < WIDTH; i += 32) squares += heads[i] * heads[i];
  const float inv = rsqrt(simd_sum(squares) / WIDTH + eps);
  for (int i = lane; i < half_; i += 32) {
    float cosine;
    const float sine = sincos(tokens[tg.y].y * speeds[i], cosine);
    const float a = heads[i] * inv * gain[i], b = heads[i + half_] * inv * gain[i + half_];
    heads[i] = a * cosine - b * sine;
    heads[i + half_] = a * sine + b * cosine;
  }
}

constant constexpr int TILE = 16, KEYS = 32;  // tokens that ask, and that they look at at once
constant constexpr float LOWEST = -1e30f;

// scores = q x k^T
inline void compare(device float* q, device float* k, threadgroup float* scores) {
#if TENSOR
  using Q = tensor<device float, extents<int, ANY, TILE>, tensor_inline>;
  using K = tensor<device float, extents<int, ANY, KEYS>, tensor_inline>;
  using S = tensor<threadgroup float, extents<int, KEYS, TILE>, tensor_inline>;
  matmul2d<matmul2d_descriptor(TILE, KEYS, int(ANY), false, true), execution_simdgroup> multiply;
  Q a(q, extents<int, ANY, TILE>(WIDTH), array<int, 2>{1, HEADS * WIDTH});
  K b(k, extents<int, ANY, KEYS>(WIDTH), array<int, 2>{1, KV_HEADS * WIDTH});
  S s(scores, extents<int, KEYS, TILE>());
  multiply.run(a, b, s);
#else
  simdgroup_float8x8 sums[2][4];
  for (int r = 0; r < 2; r++)
    for (int c = 0; c < 4; c++) sums[r][c] = simdgroup_float8x8(0.0f);
  for (int i = 0; i < WIDTH; i += 8) {
    simdgroup_float8x8 a[2], b;
    for (int r = 0; r < 2; r++) simdgroup_load(a[r], q + r * 8 * HEADS * WIDTH + i, HEADS * WIDTH);
#pragma clang loop unroll(full)
    for (int c = 0; c < 4; c++) {
      simdgroup_load(b, k + c * 8 * KV_HEADS * WIDTH + i, KV_HEADS * WIDTH, ulong2(0), true);
      for (int r = 0; r < 2; r++) simdgroup_multiply_accumulate(sums[r][c], a[r], b, sums[r][c]);
    }
  }
  for (int r = 0; r < 2; r++)
    for (int c = 0; c < 4; c++) simdgroup_store(sums[r][c], scores + r * 8 * KEYS + c * 8, KEYS);
#endif
}

// sums += weights x v
inline void collect(threadgroup float* weights, device float* v, threadgroup float* sums) {
#if TENSOR
  using W = tensor<threadgroup float, extents<int, KEYS, TILE>, tensor_inline>;
  using V = tensor<device float, extents<int, 32, KEYS>, tensor_inline>;
  using Y = tensor<threadgroup float, extents<int, 32, TILE>, tensor_inline>;
  constexpr auto shape = matmul2d_descriptor(TILE, 32, KEYS, false, false, false, ADD_UP);
  matmul2d<shape, execution_simdgroup> multiply;
  W w(weights, extents<int, KEYS, TILE>());
  for (int i = 0; i < WIDTH; i += 32) {
    V b(v + i, extents<int, 32, KEYS>(), array<int, 2>{1, KV_HEADS * WIDTH});
    Y y(sums + i, extents<int, 32, TILE>(), array<int, 2>{1, WIDTH});
    multiply.run(w, b, y);
  }
#else
  simdgroup_float8x8 w[2][4];
  for (int r = 0; r < 2; r++)
    for (int c = 0; c < 4; c++) simdgroup_load(w[r][c], weights + r * 8 * KEYS + c * 8, KEYS);
  for (int i = 0; i < WIDTH; i += 8) {
    simdgroup_float8x8 y[2], b;
    for (int r = 0; r < 2; r++) simdgroup_load(y[r], sums + r * 8 * WIDTH + i, WIDTH);
#pragma clang loop unroll(full)
    for (int c = 0; c < 4; c++) {
      simdgroup_load(b, v + c * 8 * KV_HEADS * WIDTH + i, KV_HEADS * WIDTH);
      for (int r = 0; r < 2; r++) simdgroup_multiply_accumulate(y[r], w[r][c], b, y[r]);
    }
    for (int r = 0; r < 2; r++) simdgroup_store(y[r], sums + r * 8 * WIDTH + i, WIDTH);
  }
#endif
}

// A threadgroup is one head of up to 16 tokens of the same text. The softmax runs along with
// the keys: weights are relative to the best score so far, and shrink when a better one comes.
kernel void attention(device float* q [[buffer(0)]],
                      device float* k [[buffer(1)]],
                      device float* v [[buffer(2)]],
                      device float* to [[buffer(3)]],         // [tokens][HEADS][WIDTH]
                      device const int4* tiles [[buffer(4)]],  // first, end, first and end of text
                      constant int2& c [[buffer(5)]],  // scale, tokens to see on each side
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],
                      threadgroup float* scores [[threadgroup(0)]],  // [TILE][KEYS]
                      threadgroup float* sums [[threadgroup(1)]]) {  // [TILE][WIDTH]
  const int4 tile = tiles[tg.y];
  const int head = tg.x, count = tile.y - tile.x, window = c.y;
  const float scale = as_type<float>(c.x);
  q += (ulong(tile.x) * HEADS + head) * WIDTH;
  to += (ulong(tile.x) * HEADS + head) * WIDTH;
  k += head / (HEADS / KV_HEADS) * WIDTH;
  v += head / (HEADS / KV_HEADS) * WIDTH;
  for (int i = lane; i < TILE * WIDTH; i += 32) sums[i] = 0;
  float best[TILE], total[TILE];
  for (int r = 0; r < TILE; r++) best[r] = LOWEST, total[r] = 0;
  const int first = max(tile.z, tile.x - window), end = min(tile.w, tile.y + window);
  for (int at = first; at < end; at += KEYS) {
    const ulong row = ulong(at) * KV_HEADS * WIDTH;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    compare(q, k + row, scores);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int key = at + lane;
    for (int r = 0; r < count; r++) {
      const bool seen = key < end && abs(key - tile.x - r) <= window;
      const float s = seen ? scores[r * KEYS + lane] * scale : LOWEST;
      const float top = max(best[r], simd_max(s));
      if (top > best[r]) {
        const float shrink = exp(best[r] - top);
        for (int i = lane; i < WIDTH; i += 32) sums[r * WIDTH + i] *= shrink;
        total[r] *= shrink;
        best[r] = top;
      }
      const float weight = seen ? exp(s - top) : 0.0f;
      total[r] += simd_sum(weight);
      scores[r * KEYS + lane] = weight;
    }
    for (int r = count; r < TILE; r++) scores[r * KEYS + lane] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    collect(scores, v + row, sums);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int r = 0; r < count; r++)
    for (int i = lane; i < WIDTH; i += 32)
      to[ulong(r) * HEADS * WIDTH + i] = sums[r * WIDTH + i] / total[r];
}
