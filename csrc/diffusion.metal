// Metal kernels for image models: large transformers in which every token sees every other.
//
// They need the GPU's neural accelerators. Products take activations in groups of 64 with a
// scale each, rounded to 8 bits (Code is int8_t) or kept in 16 (half). Python compiles this
// file once for each, and defines before it:
//   Code     the type of the activations in products
//   EXACT    whether that is half
//
// How things lie in memory, so that every simdgroup reads one piece:
//   codes    [tokens / 16][groups][16 tokens][64]
//   steps    [tokens / 16][groups][16 tokens], the scale and the sum of a group of them
//   weights  [outputs / 64][groups][64 outputs][64], 8-bit and signed
//   table    [outputs / 64][groups][64 outputs], the scale and bias of a group of weights
//   heads    [head][tokens][head elements]
//   stream   [tokens][width], in 32 bits, as it can outgrow 16
// Tokens are padded to 128, and nobody reads what the padding holds.
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int GROUP = 64, ROWS = 16, SGS = 8;
constant constexpr float LOWEST = -1e30f;
constant constexpr auto ADD_UP = matmul2d_descriptor::mode::multiply_accumulate;

#if EXACT
typedef float Dot;
constant constexpr float LIMIT = 1024;  // larger values would not fit their sums any better
#else
typedef int Dot;
constant constexpr float LIMIT = 127;
#endif

using Code4 = vec<Code, 4>;

constant int IN [[function_constant(0)]];
constant int OUT [[function_constant(1)]];

// A lane of a simdgroup that makes 16 rows x 64 columns holds 32 numbers. Apple does not
// document which, so layout_check compares this with the truth when a model loads.
inline uint lane_row(uint lane) { return ((lane >> 1) & 3) | ((lane >> 2) & 4); }
inline uint lane_col(uint lane) { return ((lane & 1) | ((lane >> 2) & 2)) * 4; }
inline uint row_of(uint lane, uint i) { return lane_row(lane) + (i / 4 % 2) * 8; }
inline uint col_of(uint lane, uint i) { return lane_col(lane) + i % 4 + i / 8 * 16; }

// Adds up or compares what the lanes with the same rows hold.
inline float2 row_max(float2 x) {
  x = max(x, simd_shuffle_xor(x, 1));
  return max(x, simd_shuffle_xor(x, 8));
}
inline float2 row_sum(float2 x) {
  x += simd_shuffle_xor(x, 1);
  return x + simd_shuffle_xor(x, 8);
}

using CodeRows = tensor<device Code, extents<int, GROUP, ROWS>, tensor_inline>;
using Weights = tensor<device int8_t, extents<int, GROUP, 64>, tensor_inline>;
using Product = matmul2d<matmul2d_descriptor(ROWS, 64, GROUP, false, true), execution_simdgroup>;

kernel void layout_check(device uint* wrong [[buffer(0)]],
                         uint lane [[thread_index_in_simdgroup]]) {
  Product product;
  auto y = product.template get_destination_cooperative_tensor<CodeRows, Weights, Dot>();
  bool ok = y.get_capacity() == 32;
  for (ushort i = 0; ok && i < 32; i++) {
    const auto at = y.get_multidimensional_index(i);
    ok = uint(at[0]) == col_of(lane, i) && uint(at[1]) == row_of(lane, i);
  }
  wrong[lane] = !ok;
}

// ---------------------------------------------------------------- products

// 16 tokens x 64 outputs. The pointers are at the first of both.
inline void multiply(device Code* codes, device const float2* steps, device int8_t* weights,
                     device const bfloat2* table, int groups, uint lane, thread float4 (&acc)[8]) {
  Product product;
#pragma clang loop unroll(full)
  for (int k = 0; k < 8; k++) acc[k] = 0;
  steps += lane_row(lane);
  table += lane_col(lane);
  for (int g = 0; g < groups; g++) {
    CodeRows x(codes + g * ROWS * GROUP, extents<int, GROUP, ROWS>());
    Weights w(weights + g * 64 * GROUP, extents<int, GROUP, 64>());
    auto part = product.template get_destination_cooperative_tensor<CodeRows, Weights, Dot>();
    product.run(x, w, part);
    const float2 step[2] = {steps[g * ROWS], steps[g * ROWS + 8]};
#pragma clang loop unroll(full)
    for (int c = 0; c < 4; c++) {
      float4 scale, bias;
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; i++) {
        const float2 t = float2(table[g * 64 + c * 16 + i]);
        scale[i] = t.x;
        bias[i] = t.y;
      }
#pragma clang loop unroll(full)
      for (int r = 0; r < 2; r++) {
        const int k = c * 2 + r;
        const float4 dot(part[4 * k], part[4 * k + 1], part[4 * k + 2], part[4 * k + 3]);
        acc[k] += dot * (scale * step[r].x) + bias * step[r].y;
      }
    }
  }
}

// Rounds a tile of 16 tokens x 64 values, which are one group each.
inline void round_tile(thread float4 (&v)[8], device Code* codes, device float2* steps,
                       uint lane) {
  float2 top = LIMIT * FLT_MIN, sum = 0;
#pragma clang loop unroll(full)
  for (int k = 0; k < 8; k++) {
    const float4 m = abs(v[k]);
    top[k % 2] = max(top[k % 2], max(max(m.x, m.y), max(m.z, m.w)));
    sum[k % 2] += dot(v[k], 1.0f);
  }
  top = row_max(top);
  sum = row_sum(sum);
  const uint row = lane_row(lane), col = lane_col(lane);
  if (col == 0)
#pragma clang loop unroll(full)
    for (int r = 0; r < 2; r++) steps[row + r * 8] = float2(top[r] / LIMIT, sum[r]);
  const float2 up = LIMIT / top;
#pragma clang loop unroll(full)
  for (int k = 0; k < 8; k++) {
    device Code4* to =
        (device Code4*)(codes + (row + k % 2 * 8) * GROUP + col + k / 2 * 16);
#if EXACT
    *to = Code4(v[k] * up[k % 2]);
#else
    *to = Code4(clamp(rint(v[k] * up[k % 2]), -127.0f, 127.0f));
#endif
  }
}

// Large products go through their outputs in strips, so that the weights are still cached for
// the next tokens. A threadgroup makes 64 outputs for 16 tokens per simdgroup.
struct Place {
  int out, tok;  // the first of each
  Place(uint tg, uint sg, int strip, int rows, int sgs) {
    const int per = strip * rows, i = tg % per;
    out = (tg / per * strip + i % strip) * 64;
    tok = (i / strip * sgs + sg) * ROWS;
  }
};

// Values of some models are too large for 16 bits. Then products make them 2^LOUD times smaller
// for attention, which turns that back.
constant int LOUD [[function_constant(17)]];

// What a product is for.
constant int GOAL [[function_constant(2)]];
constant constexpr int HEADS = 0, STREAM = 1, PLAIN = 2;
constant int STRIDE [[function_constant(3)]];  // elements per head
constant int TOKENS [[function_constant(4)]];  // tokens per head, with padding
// The first tokens have scales, shifts and gates of their own, which lie after those of the rest.
constant int OTHERS [[function_constant(28)]];
constant bool TO_HEADS = GOAL == HEADS, TO_STREAM = GOAL == STREAM, TO_PLAIN = GOAL == PLAIN;

kernel void product(device Code* codes [[buffer(0)]],
                    device const float2* steps [[buffer(1)]],
                    device int8_t* weights [[buffer(2)]],
                    device const bfloat2* table [[buffer(3)]],
                    device half* heads [[buffer(4), function_constant(TO_HEADS)]],
                    device float* stream [[buffer(4), function_constant(TO_STREAM)]],
                    device float* plain [[buffer(4), function_constant(TO_PLAIN)]],
                    device const float* gate [[buffer(5)]],  // or a bias
                    device const float* more [[buffer(6)]],   // the gate times the bias
                    constant int* c [[buffer(7)]],            // strip, rows of groups, tokens, simdgroups
                    uint tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
  const Place at(tg, sg, c[0], c[1], c[3]);
  if (at.tok >= c[2]) return;
  const int groups = IN / GROUP;
  float4 y[8];
  multiply(codes + ulong(at.tok) * IN, steps + at.tok * groups, weights + ulong(at.out) * IN,
           table + at.out * groups, groups, lane, y);
  const uint row = lane_row(lane), col = lane_col(lane);
#pragma clang loop unroll(full)
  for (int k = 0; k < 8; k++) {
    const int tok = at.tok + row + k % 2 * 8, out = at.out + col + k / 2 * 16;
    if (TO_HEADS) {
      const ulong i = (ulong(out / STRIDE) * TOKENS + tok) * STRIDE + out % STRIDE;
      *(device half4*)(heads + i) = 
          half4((y[k] + *(device const float4*)(gate + out)) * (1.0f / float(1 << LOUD)));
    } else if (TO_STREAM) {
      const int from = OTHERS && tok < c[4] ? OUT + out : out;
      *(device float4*)(stream + ulong(tok) * OUT + out) +=
          y[k] * *(device const float4*)(gate + from) + *(device const float4*)(more + from);
    } else {
      *(device float4*)(plain + ulong(tok) * OUT + out) =
          y[k] + *(device const float4*)(gate + out);
    }
  }
}

// The two products of a gated MLP, its activation function, and rounding for the next product.
constant int TO_GROUPS [[function_constant(5)]];  // groups of that product, and where these start
constant int TO_FIRST [[function_constant(6)]];

kernel void gated_mlp(device Code* codes [[buffer(0)]],
                      device const float2* steps [[buffer(1)]],
                      device int8_t* gate [[buffer(2)]],
                      device const bfloat2* gate_table [[buffer(3)]],
                      device int8_t* up [[buffer(4)]],
                      device const bfloat2* up_table [[buffer(5)]],
                      device Code* next_codes [[buffer(6)]],
                      device float2* next_steps [[buffer(7)]],
                      constant int* c [[buffer(8)]],
                      uint tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  const Place at(tg, sg, c[0], c[1], c[3]);
  if (at.tok >= c[2]) return;
  const int groups = IN / GROUP;
  const ulong w = ulong(at.out) * IN;
  codes += ulong(at.tok) * IN;
  steps += at.tok * groups;
  float4 a[8], b[8];
  multiply(codes, steps, gate + w, gate_table + at.out * groups, groups, lane, a);
  multiply(codes, steps, up + w, up_table + at.out * groups, groups, lane, b);
#pragma clang loop unroll(full)
  for (int k = 0; k < 8; k++) a[k] = a[k] / (1.0f + exp(-a[k])) * b[k];
  const ulong to = ulong(at.tok) * TO_GROUPS + (TO_FIRST + at.out / 64) * ROWS;
  round_tile(a, next_codes + to * GROUP, next_steps + to, lane);
}

// The first product of an MLP without a gate, whose activation function is GELU.
kernel void gelu_mlp(device Code* codes [[buffer(0)]],
                     device const float2* steps [[buffer(1)]],
                     device int8_t* weights [[buffer(2)]],
                     device const bfloat2* table [[buffer(3)]],
                     device const float* bias [[buffer(4)]],
                     device Code* next_codes [[buffer(5)]],
                     device float2* next_steps [[buffer(6)]],
                     constant int* c [[buffer(7)]],
                     uint tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  const Place at(tg, sg, c[0], c[1], c[3]);
  if (at.tok >= c[2]) return;
  const int groups = IN / GROUP;
  float4 y[8];
  multiply(codes + ulong(at.tok) * IN, steps + at.tok * groups, weights + ulong(at.out) * IN,
           table + at.out * groups, groups, lane, y);
  const uint col = lane_col(lane);
#pragma clang loop unroll(full)
  for (int k = 0; k < 8; k++) {
    // The usual approximation. tanh is 1 long before 9, and its exp() would overflow later.
    const float4 x = y[k] + *(device const float4*)(bias + at.out + col + k / 2 * 16);
    const float4 z = clamp(0.7978845608f * (x + 0.044715f * x * x * x), -9.0f, 9.0f);
    y[k] = 0.5f * x * (1.0f + tanh(z));
  }
  const ulong to = ulong(at.tok) * TO_GROUPS + (TO_FIRST + at.out / 64) * ROWS;
  round_tile(y, next_codes + to * GROUP, next_steps + to, lane);
}

// ---------------------------------------------------------------- norms

// Turns the stream into the input of products: norm(x) * scale + shift, rounded. A
// threadgroup is one token, a thread 16 values, and four threads a group.
constant int NORM [[function_constant(8)]];
constant constexpr int LAYER = 1, RMS = 2;  // or 0 for none
constant int ADDS [[function_constant(9)]];  // first adds what a layer made, with a norm too
constant constexpr float LAYER_EPS = 1e-6f;

inline float together(float mine, uint sg, uint sgs, threadgroup float* shared) {
  shared[sg] = simd_sum(mine);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sum = 0;
  for (uint i = 0; i < sgs; i++) sum += shared[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return sum;
}

kernel void prepare(device float* stream [[buffer(0)]],
                    device const float* scale [[buffer(1)]],
                    device const float* shift [[buffer(2)]],
                    device Code* codes [[buffer(3)]],
                    device float2* steps [[buffer(4)]],
                    device const float* made [[buffer(5)]],   // only read if ADDS
                    device const float* gate [[buffer(6)]],
                    constant float* eps [[buffer(7)]],  // and with OTHERS their number, as an int
                    uint tok [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint sgs [[simdgroups_per_threadgroup]],
                    uint tid [[thread_index_in_threadgroup]],
                    threadgroup float* shared [[threadgroup(0)]]) {
  const int first = tid * 16;
  const bool used = first < IN;
  if (OTHERS && int(tok) < as_type<int>(eps[1])) {
    scale += IN;
    shift += IN;
  }
  float4 v[4];
  device float4* from = (device float4*)(stream + ulong(tok) * IN + (used ? first : 0));
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; i++) v[i] = used ? from[i] : 0.0f;
  if (ADDS) {
    device const float4* add = (device const float4*)(made + ulong(tok) * IN + (used ? first : 0));
    device const float4* by = (device const float4*)(gate + (used ? first : 0));
    float4 y[4];
    float square = 0;
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) {
      y[i] = used ? add[i] : 0.0f;
      square += dot(y[i], y[i]);
    }
    const float inv = rsqrt(together(square, sg, sgs, shared) / IN + eps[0]);
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) {
      v[i] += y[i] * inv * by[i];
      if (used) from[i] = v[i];
    }
  }
  float mean = 0, inv = 1;
  if (NORM == LAYER) {
    float sum = 0, square = 0;
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) sum += dot(v[i], 1.0f);
    mean = together(sum, sg, sgs, shared) / IN;
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) {
      const float4 d = used ? v[i] - mean : 0.0f;
      square += dot(d, d);
    }
    inv = rsqrt(together(square, sg, sgs, shared) / IN + LAYER_EPS);
  } else if (NORM == RMS) {
    float square = 0;
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) square += dot(v[i], v[i]);
    inv = rsqrt(together(square, sg, sgs, shared) / IN + eps[0]);
  }
  if (!used) return;
  float top = LIMIT * FLT_MIN, sum = 0;
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; i++) {
    v[i] = (v[i] - mean) * inv * ((device const float4*)(scale + first))[i] +
           ((device const float4*)(shift + first))[i];
    const float4 m = abs(v[i]);
    top = max(top, max(max(m.x, m.y), max(m.z, m.w)));
    sum += dot(v[i], 1.0f);
  }
  top = quad_max(top);
  sum = quad_sum(sum);
  const ulong to = ulong(tok / ROWS) * ROWS * (IN / GROUP) + first / GROUP * ROWS + tok % ROWS;
  if (tid % 4 == 0) steps[to] = float2(top / LIMIT, sum);
  device Code4* out = (device Code4*)(codes + to * GROUP + first % GROUP);
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; i++) {
#if EXACT
    out[i] = Code4(v[i] * (LIMIT / top));
#else
    out[i] = Code4(clamp(rint(v[i] * (LIMIT / top)), -127.0f, 127.0f));
#endif
  }
}

kernel void copy(device const float4* from [[buffer(0)]],
                 device float4* to [[buffer(1)]],
                 constant int& count [[buffer(2)]],
                 uint i [[thread_position_in_grid]]) {
  if (int(i) < count) to[i] = from[i];
}

// ---------------------------------------------------------------- attention

constant int WIDTH [[function_constant(10)]];  // elements per head
constant int PAIRED [[function_constant(11)]];  // rotates neighbours, not the halves of a head
constant int NORMED [[function_constant(12)]];
// The norm is over all heads of a token, each has its own turns, and a threadgroup has them all.
constant int WHOLE [[function_constant(18)]];
constant int STILL [[function_constant(19)]];  // without turns

// Normalizes the queries and keys of a head, rotates them by position and rounds them. One
// simdgroup per head and token, with 4 elements per lane for heads of 128.
kernel void rotate(device const half* heads [[buffer(0)]],   // [head][TOKENS][WIDTH]
                   device const float* norm [[buffer(1)]],
                   device const float2* turns [[buffer(2)]],  // [token][WIDTH / 2], cos and sin
                   device Code* codes [[buffer(3)]],          // like heads
                   device float* scales [[buffer(4)]],        // [head][TOKENS]
                   constant int* c [[buffer(5)]],              // tokens per head, 1e9 * eps
                   uint2 tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]],
                   uint sgs [[simdgroups_per_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]],
                   threadgroup float* shared [[threadgroup(0)]]) {
  const int per = WIDTH / 32, tokens = c[0];  // at most 16, for heads of 512
  const int head = WHOLE ? sg : tg.y;
  const ulong at = ulong(head) * tokens + tg.x;
  heads += at * WIDTH;
  float v[16];
  float square = 0;
  for (int i = 0; i < per; i++) {
    // Lanes 0 to 15 take the first element of each pair, and the others the second.
    const int pair = lane % 16 * per + i, second = lane / 16;
    v[i] = heads[PAIRED ? pair * 2 + second : pair + second * WIDTH / 2];
    square += v[i] * v[i];
  }
  float inv = 1;
  if (WHOLE) {
    inv = rsqrt(together(square, sg, sgs, shared) / (WIDTH * sgs) + c[1] * 1e-9f);
    norm += head * WIDTH;
    turns += (ulong(tg.x) * (sgs - 1) + head) * (WIDTH / 2);
  } else if (NORMED) {
    inv = rsqrt(simd_sum(square) / WIDTH + c[1] * 1e-9f);
  }
  float top = LIMIT * FLT_MIN;
  for (int i = 0; i < per; i++) {
    const int pair = lane % 16 * per + i, second = lane / 16;
    if (NORMED) v[i] *= inv * norm[PAIRED ? pair * 2 + second : pair + second * WIDTH / 2];
    if (!STILL) {
      const float2 turn = turns[tg.x * (WIDTH / 2) + pair];
      const float other = simd_shuffle_xor(v[i], 16);
      v[i] = v[i] * turn.x + (second ? other : -other) * turn.y;
    }
    top = max(top, abs(v[i]));
  }
  top = simd_max(top);
  if (lane == 0) scales[at] = top / LIMIT;
  codes += at * WIDTH;
  for (int i = 0; i < per; i++) {
    const int pair = lane % 16 * per + i, second = lane / 16;
    const float x = v[i] * (LIMIT / top);
#if EXACT
    codes[PAIRED ? pair * 2 + second : pair + second * WIDTH / 2] = half(x);
#else
    codes[PAIRED ? pair * 2 + second : pair + second * WIDTH / 2] =
        char(clamp(rint(x), -127.0f, 127.0f));
#endif
  }
}

// Attention for 16 tokens of a head per simdgroup. For each 64 keys, scores = Q x K^T, softmax
// weights in registers, then acc += weights x V. The weights are relative to a reference score
// per token. It moves only when a score passes it by MARGIN, which keeps exp() within half's
// range. The result goes straight into the codes of the next product.
constant constexpr float MARGIN = 8;
constant constexpr int KEYS = 64;
constant int CAUSAL [[function_constant(13)]];  // tokens only see those before them
constant int SHARE [[function_constant(14)]];   // query heads per head of keys and values
constant int SPLIT [[function_constant(7)]];   // simdgroups that share the elements of a head
constant int GATED [[function_constant(20)]];  // heads have a gate that depends on the token

template <int PART>
kernel void attention(device Code* q [[buffer(0)]],
                      device const float* q_scales [[buffer(1)]],
                      device Code* k [[buffer(2)]],
                      device const float* k_scales [[buffer(3)]],
                      device half* v [[buffer(4)]],
                      device Code* codes [[buffer(5)]],
                      device float2* steps [[buffer(6)]],
                      device const float* gates [[buffer(7)]],  // [tokens][64]
                      constant int* c [[buffer(8)]],  // tokens per head of q and of k, keys to see
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint sgs [[simdgroups_per_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      threadgroup float* shared [[threadgroup(0)]]) {
  const int head = tg.y, tok = (tg.x * (sgs / SPLIT) + sg / SPLIT) * ROWS;
  const int piece = sg % SPLIT;  // of the head's elements
  if (tok >= c[3]) return;
  const ulong mine = ulong(head) * c[0], theirs = ulong(head / SHARE) * c[1];
  q += (mine + tok) * WIDTH + piece * PART;
  q_scales += mine + tok;
  k += theirs * WIDTH + piece * PART;
  v += theirs * WIDTH + piece * PART;
  k_scales += theirs;

  using Q = tensor<device Code, extents<int, PART, ROWS>, tensor_inline>;
  using K = tensor<device Code, extents<int, PART, KEYS>, tensor_inline>;
  using V = tensor<device half, extents<int, GROUP, KEYS>, tensor_inline>;
  matmul2d<matmul2d_descriptor(ROWS, KEYS, PART, false, true), execution_simdgroup> score;
  matmul2d<matmul2d_descriptor(ROWS, GROUP, KEYS, false, false, false, ADD_UP),
           execution_simdgroup> mix;
  auto weights = mix.template get_left_input_cooperative_tensor<half, half, float>();
  using W = decltype(weights);
  auto a = mix.template get_destination_cooperative_tensor<W, V, float>();
  auto b = mix.template get_destination_cooperative_tensor<W, V, float>();
#pragma clang loop unroll(full)
  for (ushort i = 0; i < 32; i++) a[i] = b[i] = 0;

  const uint row = lane_row(lane), col = lane_col(lane);
  const float2 q_scale = float2(q_scales[row], q_scales[row + 8]) * rsqrt(float(WIDTH));
  float2 ref = LOWEST, total = 0;
  const int keys = CAUSAL ? min(c[2], tok + ROWS) : c[2];
  for (int first = 0; first < keys; first += KEYS) {
    auto part = score.template get_destination_cooperative_tensor<Q, K, Dot>();
    Q queries(q, extents<int, PART, ROWS>(), array<int, 2>{1, WIDTH});
    K some(k + ulong(first) * WIDTH, extents<int, PART, KEYS>(), array<int, 2>{1, WIDTH});
    score.run(queries, some, part);
    float s[32];
#pragma clang loop unroll(full)
    for (ushort i = 0; i < 32; i++) s[i] = float(part[i]);
    if (SPLIT > 1) {
      // Two buffers in turns, so that nobody waits for the others to finish reading.
      const int group = sg / SPLIT * SPLIT;
      threadgroup float* turn = shared + first / KEYS % 2 * sgs * 1024;
#pragma clang loop unroll(full)
      for (int i = 0; i < 32; i++) turn[(sg * 32 + lane) * 32 + i] = s[i];
      threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
      for (int i = 0; i < 32; i++) {
        float sum = 0;
        for (int p = 0; p < SPLIT; p++) sum += turn[((group + p) * 32 + lane) * 32 + i];
        s[i] = sum;
      }
    }
    float2 top = LOWEST;
    const bool partly = first + KEYS > c[2] || (CAUSAL && first + KEYS > tok);
#pragma clang loop unroll(full)
    for (int i = 0; i < 32; i++) {
      const int key = first + col + i % 4 + i / 8 * 16, r = i / 4 % 2;
      s[i] *= q_scale[r] * k_scales[key];
      if (partly && (key >= c[2] || (CAUSAL && key > int(tok + row + r * 8)))) s[i] = LOWEST;
      top[r] = max(top[r], s[i]);
    }
    if (first == 0 || simd_any(any(top > ref + MARGIN))) {
      top = max(row_max(top), ref);
      const float2 shrink = exp(ref - top);
      ref = top;
      total *= shrink;
#pragma clang loop unroll(full)
      for (ushort i = 0; i < 32; i++) {
        a[i] *= shrink[i / 4 % 2];
        b[i] *= shrink[i / 4 % 2];
      }
    }
#pragma clang loop unroll(full)
    for (ushort i = 0; i < 32; i++) {
      weights[i] = half(exp(s[i] - ref[i / 4 % 2]));
      total[i / 4 % 2] += float(weights[i]);
    }
    V low(v + ulong(first) * WIDTH, extents<int, GROUP, KEYS>(), array<int, 2>{1, WIDTH});
    mix.run(weights, low, a);
    if (PART > GROUP) {
      V high(v + ulong(first) * WIDTH + GROUP, extents<int, GROUP, KEYS>(),
             array<int, 2>{1, WIDTH});
      mix.run(weights, high, b);
    }
  }
  total = float(1 << LOUD) / row_sum(total);
  if (GATED) {
    gates += (tok + row) * 64 + head;
    total *= 2.0f / (1.0f + exp(-float2(gates[0], gates[8 * 64])));
  }
  const ulong to =
      ulong(tok) * TO_GROUPS + (TO_FIRST + (head * WIDTH + piece * PART) / GROUP) * ROWS;
#pragma clang loop unroll(full)
  for (int half_ = 0; half_ < PART / GROUP; half_++) {
    float4 y[8];
#pragma clang loop unroll(full)
    for (ushort i = 0; i < 32; i++) y[i / 4][i % 4] = (half_ ? b[i] : a[i]) * total[i / 4 % 2];
    round_tile(y, codes + (to + half_ * ROWS) * GROUP, steps + to + half_ * ROWS, lane);
  }
}
template [[host_name("attention64")]] kernel decltype(attention<64>) attention<64>;
template [[host_name("attention128")]] kernel decltype(attention<128>) attention<128>;

// ---------------------------------------------------------------- images and videos

// Convolutions are products too: every one of their taps multiplies 16 neighbouring pixels by
// a matrix. Images are videos of one frame, and lie in memory so:
//   maps     [frame][y][x][channels], in 16 bits, with room for a multiple of 16 pixels per row
//   codes    [frame][group][2 + y + 1][1 + x + 1][64], with a border of zeros
//   steps    [frame][group][2 + y + 1][1 + x + 1], whose sums nobody needs
//   weights  [outputs / 64][group][tap][64 outputs][64], 8-bit without a bias
//   factors  [outputs / 64][group][tap][64 outputs]
//   sums     [channels / 64][threadgroup][16], sums and sums of squares of 4 channels each
constant int TAPS [[function_constant(15)]];  // 27 with the frames before and after, 9 or 1
constant int UP [[function_constant(16)]];  // repeats every pixel this many times each way
constant int REPEAT [[function_constant(21)]];  // the first and last frame outside of the video
// Outputs become pixels: this many each way, and frames, the very first of which is left out.
constant int WIDER [[function_constant(22)]];
constant int LONGER [[function_constant(23)]];
constant int SUMMED [[function_constant(24)]];  // collects sums for a group norm
// Leaves out every other pixel each way, from the first one on. size has the new height.
constant int HALVED [[function_constant(27)]];

struct Size {
  int strip, rows, width, height, room, frames;  // room is the padded width
};

inline int room_for(int width) { return (width + ROWS - 1) / ROWS * ROWS; }

// Sums for the next norm of a tile of 16 pixels x 64 channels.
inline void sum_up(thread float4 (&v)[8], int valid, device float2* sums, uint sg, uint lane,
                   threadgroup float2* shared) {
  float4 sum = 0, square = 0;
#pragma clang loop unroll(full)
  for (int k = 0; k < 8; k++) {
    if (int(lane_row(lane)) + k % 2 * 8 >= valid) continue;
    sum[k / 2] += dot(v[k], 1.0f);
    square[k / 2] += dot(v[k], v[k]);
  }
#pragma clang loop unroll(full)
  for (int bit = 2; bit <= 16; bit = bit == 4 ? 16 : bit * 2) {
    sum += simd_shuffle_xor(sum, bit);
    square += simd_shuffle_xor(square, bit);
  }
  if (lane_row(lane) != 0) lane = 32;
  const uint first = lane_col(lane % 32) / 4;
  if (lane < 32)
    for (int c = 0; c < 4; c++) shared[sg * 16 + first + c * 4] = float2(sum[c], square[c]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0 || lane == 32) return;
  for (int c = 0; c < 4; c++) {
    float2 all = 0;
    for (int i = 0; i < SGS; i++) all += shared[i * 16 + first + c * 4];
    sums[first + c * 4] = all;
  }
}

kernel void convolve(device Code* codes [[buffer(0)]],
                     device const float2* steps [[buffer(1)]],
                     device int8_t* weights [[buffer(2)]],
                     device const bfloat* factors [[buffer(3)]],
                     device const float* bias [[buffer(4)]],
                     device half* to [[buffer(5)]],
                     device float2* sums [[buffer(6)]],
                     constant Size& size [[buffer(7)]],
                     uint tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]],
                     threadgroup float2* shared [[threadgroup(0)]]) {
  const Place at(tg, sg, size.strip, size.rows, SGS);
  const int tile = at.tok / ROWS, across = size.room / ROWS;
  const int frame = tile / across / size.height, y = tile / across % size.height;
  const int x = tile % across * ROWS;
  const bool used = frame < size.frames;
  const uint row = lane_row(lane), col = lane_col(lane);
  float4 acc[8];
#pragma clang loop unroll(full)
  for (int k = 0; k < 8; k++) acc[k] = 0;
  if (used) {
    Product product;
    const int line = size.room + 2;
    const long plane = long(line) * (size.height * (HALVED ? 2 : 1) + 3);
    const int middle = HALVED ? y * 2 + 1 : y;
    const ulong part_of = ulong(at.out / 64) * (IN / GROUP) * TAPS;
    weights += part_of * 64 * GROUP;
    factors += part_of * 64 + col;
    for (int g = 0; g < IN / GROUP; g++) {
#pragma clang loop unroll(full)
      for (int t = 0; t < TAPS; t++) {
        // CAUSAL looks at two rows above instead of one above and one below.
        const int dy = TAPS > 1 ? t / 3 % 3 - 1 - CAUSAL : 0, dx = TAPS > 1 ? t % 3 - 1 : 0;
        int other = frame + (TAPS == 27 ? t / 9 - 1 : 0);
        if (REPEAT) other = clamp(other, 0, size.frames - 1);
        if (TAPS == 27 && (other < 0 || other >= size.frames)) continue;
        const long from =
            (long(other) * (IN / GROUP) + g) * plane + long(middle + 2 + dy) * line + x + 1 + dx;
        CodeRows a(codes + from * GROUP, extents<int, GROUP, ROWS>());
        Weights w(weights + long(g * TAPS + t) * 64 * GROUP, extents<int, GROUP, 64>());
        auto part = product.template get_destination_cooperative_tensor<CodeRows, Weights, Dot>();
        product.run(a, w, part);
        const float2 step(steps[from + row].x, steps[from + row + 8].x);
        device const bfloat* f = factors + (g * TAPS + t) * 64;
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; k++) {
          const int c = k / 2 * 16;
          const float4 factor = float4(f[c], f[c + 1], f[c + 2], f[c + 3]);
          const float4 dot(part[4 * k], part[4 * k + 1], part[4 * k + 2], part[4 * k + 3]);
          acc[k] += dot * (factor * step[k % 2]);
        }
      }
    }
#pragma clang loop unroll(full)
    for (int k = 0; k < 8; k++) {
      const int out = at.out + col + k / 2 * 16;
      const int px = x + row + k % 2 * 8;
      acc[k] += *(device const float4*)(bias + out);
      if (WIDER * LONGER > 1) {
        const int parts = WIDER * WIDER * LONGER, room = room_for(size.width * WIDER);
        if (px >= size.width) continue;
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; i++) {
          const int o = out + i, f = frame * LONGER + o / (WIDER * WIDER) % LONGER - (LONGER > 1);
          if (f < 0) continue;
          const ulong line = ulong(f) * size.height * WIDER + y * WIDER + o / WIDER % WIDER;
          to[(line * room + px * WIDER + o % WIDER) * (OUT / parts) + o / parts] = half(acc[k][i]);
        }
        continue;
      }
      if (HALVED && px % 2 == 0) {
        acc[k] = 0;
        continue;
      }
      const ulong line = ulong(frame) * size.height + y;
      const ulong pixel =
          HALVED ? line * room_for(size.width / 2) + px / 2 : line * size.room + px;
      device half4* v = (device half4*)(to + pixel * OUT + out);
      if (ADDS) acc[k] += float4(*v);
      *v = half4(acc[k]);
    }
  }
  if (SUMMED)
    sum_up(acc, used ? size.width - x : 0, sums + (at.out / 64 * size.rows + at.tok / 128) * 16,
           sg, lane, shared);
}

// Adds tokens to a map.
kernel void from_tokens(device const float* tokens [[buffer(0)]],
                        device half* to [[buffer(1)]],
                        device float2* sums [[buffer(2)]],
                        constant Size& size [[buffer(3)]],
                        uint tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        threadgroup float2* shared [[threadgroup(0)]]) {
  const Place at(tg, sg, size.strip, size.rows, SGS);
  const int tile = at.tok / ROWS, across = size.room / ROWS;
  const int y = tile / across, x = tile % across * ROWS + lane_row(lane);
  float4 v[8];
#pragma clang loop unroll(full)
  for (int k = 0; k < 8; k++) {
    v[k] = 0;
    const int px = x + k % 2 * 8, out = at.out + lane_col(lane) + k / 2 * 16;
    if (y >= size.height || px >= size.width) continue;
    device half4* old = (device half4*)(to + (ulong(y) * size.room + px) * OUT + out);
    v[k] = float4(*old) +
           *(device const float4*)(tokens + (ulong(y) * size.width + px) * OUT + out);
    *old = half4(v[k]);
  }
  const int left = size.width - tile % across * ROWS;
  sum_up(v, y < size.height ? left : 0,
         sums + (at.out / 64 * size.rows + at.tok / 128) * 16, sg, lane, shared);
}

// The mean and the inverse of the deviation of each of 32 groups of channels.
kernel void settle(device const float2* sums [[buffer(0)]],
                   device float2* norms [[buffer(1)]],
                   constant Size& size [[buffer(2)]],
                   uint tg [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]],
                   uint threads [[threads_per_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]],
                   uint sgs [[simdgroups_per_threadgroup]],
                   threadgroup float2* shared [[threadgroup(0)]]) {
  const int per = IN / 128;
  float2 sum = 0;
  for (int c = tg * per; c < int(tg + 1) * per; c++)
    for (int i = tid; i < size.rows; i += threads)
      sum += sums[(c / 16 * size.rows + i) * 16 + c % 16];
  shared[sg] = simd_sum(sum);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0) return;
  sum = 0;
  for (uint i = 0; i < sgs; i++) sum += shared[i];
  sum /= float(size.width) * size.height * size.frames * (IN / 32);
  norms[tg] = float2(sum.x, rsqrt(max(sum.y - sum.x * sum.x, 0.0f) + LAYER_EPS));
}

// Rounds 4 channels of a pixel. A simdgroup has 128 of them.
inline void round_pixel(float4 v, device Code* codes, device float2* steps, int first, int frame,
                        int y, int x, constant int* c, uint lane) {
  const float4 m = abs(v);
  float top = max(LIMIT * FLT_MIN, max(max(m.x, m.y), max(m.z, m.w)));
#pragma clang loop unroll(full)
  for (int bit = 1; bit < 16; bit *= 2) top = max(top, simd_shuffle_xor(top, bit));
  const long line = c[2] + 2, plane = line * (c[1] + 3);
  const long at = (long(frame) * (IN / GROUP) + first / GROUP) * plane + (y + 2) * line + x + 1;
#if EXACT
  *(device Code4*)(codes + at * GROUP + first % GROUP) = Code4(v * (LIMIT / top));
#else
  *(device Code4*)(codes + at * GROUP + first % GROUP) =
      Code4(clamp(rint(v * (LIMIT / top)), -127.0f, 127.0f));
#endif
  if (lane % 16 != 0) return;
  steps[at] = float2(top / LIMIT, 0);
  // Pixels at the edge clear the border next to them. Zero steps are enough.
  const int left = x == 0 ? -1 : 0, right = x == c[0] - 1 ? 1 : 0;
  const int above = y == 0 ? -2 : 0, below = y == c[1] - 1 ? 1 : 0;
  for (int i = above; i <= below; i++)
    for (int j = left; j <= right; j++)
      if (i != 0 || j != 0) steps[at + i * line + j] = 0;
}

// Makes the codes for a convolution, after a group norm and SiLU if NORMED. A simdgroup does
// 128 channels of a pixel.
kernel void activate(device const half* from [[buffer(0)]],
                     device const float2* norms [[buffer(1)]],
                     device const float* scale [[buffer(2)]],
                     device const float* shift [[buffer(3)]],
                     device Code* codes [[buffer(4)]],
                     device float2* steps [[buffer(5)]],
                     constant int* c [[buffer(6)]],  // width, height, padded width, and that of from
                     uint3 tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  const int x = tg.x * SGS + sg, y = tg.y % c[1], frame = tg.y / c[1];
  const int first = tg.z * 128 + lane * 4;
  if (x >= c[0]) return;
  const ulong line = ulong(frame) * (c[1] / UP) + y / UP;
  float4 v = float4(*(device const half4*)(from + (line * c[3] + x / UP) * IN + first));
  if (NORMED) {
    const float2 norm = norms[first * 32 / IN];
    v = (v - norm.x) * norm.y * *(device const float4*)(scale + first) +
        *(device const float4*)(shift + first);
    v = v / (1.0f + exp(-v));
  }
  round_pixel(v, codes, steps, first, frame, y, x, c, lane);
}

// The same after an RMS norm over the channels of each pixel. A threadgroup does some pixels.
kernel void activate_pixels(device const half* from [[buffer(0)]],
                            device Code* codes [[buffer(1)]],
                            device float2* steps [[buffer(2)]],
                            constant int* c [[buffer(3)]],  // width, height, padded width
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint sgs [[simdgroups_per_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            threadgroup float* shared [[threadgroup(0)]]) {
  const int per = IN / 128, x = tg.x * (sgs / per) + sg / per;
  const int y = tg.y % c[1], frame = tg.y / c[1], first = sg % per * 128 + lane * 4;
  float4 v = 0;
  if (x < c[0]) v = float4(*(device const half4*)(from + (ulong(tg.y) * c[2] + x) * IN + first));
  float square = simd_sum(dot(v, v));
  if (per > 1) {
    shared[sg] = square;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    square = 0;
    for (int i = 0; i < per; i++) square += shared[sg / per * per + i];
  }
  if (x >= c[0]) return;
  v *= rsqrt(square / IN + 1e-8f);
  round_pixel(v / (1.0f + exp(-v)), codes, steps, first, frame, y, x, c, lane);
}

// map = silu(map + norm(from)). A thread does 4 channels.
kernel void add_normed(device const half* from [[buffer(0)]],
                       device const float2* norms [[buffer(1)]],
                       device const float* scale [[buffer(2)]],
                       device const float* shift [[buffer(3)]],
                       device half* map [[buffer(4)]],
                       constant int* c [[buffer(5)]],  // padded width
                       uint2 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
  const int first = tid * 4;
  const ulong at = (ulong(tg.y) * c[0] + tg.x) * IN + first;
  const float2 norm = norms[first * 32 / IN];
  const float4 v = (float4(*(device const half4*)(from + at)) - norm.x) * norm.y *
                       *(device const float4*)(scale + first) +
                   *(device const float4*)(shift + first);
  const float4 sum = ADDS ? v + float4(*(device half4*)(map + at)) : v;
  *(device half4*)(map + at) = half4(sum / (1.0f + exp(-sum)));
}

// The colors of 4 x 4 pixels from 48 channels, in 8 bits.
kernel void show(device const half* from [[buffer(0)]],
                 device uchar* pixels [[buffer(1)]],  // [frame][y][x][3]
                 constant int* c [[buffer(2)]],       // width, padded width
                 uint2 p [[thread_position_in_grid]]) {
  if (int(p.x) >= c[0]) return;
  from += (ulong(p.y) * c[1] + p.x) * IN;
  for (int i = 0; i < 48; i++) {
    const ulong line = ulong(p.y) * 4 + i % 4;
    const float v = clamp(float(from[i]), -1.0f, 1.0f);
    pixels[(line * c[0] * 4 + p.x * 4 + i / 4 % 4) * 3 + i / 16] = uchar(rint((v + 1) * 127.5f));
  }
}

// A map after its group norm, as a stream of tokens. A thread does 4 channels.
kernel void to_tokens(device const half* from [[buffer(0)]],
                      device const float2* norms [[buffer(1)]],
                      device const float* scale [[buffer(2)]],
                      device const float* shift [[buffer(3)]],
                      device float* tokens [[buffer(4)]],
                      constant int* c [[buffer(5)]],  // width, padded width
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
  const int first = tid * 4;
  if (first >= IN) return;
  const float2 norm = norms[first * 32 / IN];
  const float4 v = float4(*(device const half4*)(from + (ulong(tg.y) * c[1] + tg.x) * IN + first));
  *(device float4*)(tokens + (ulong(tg.y) * c[0] + tg.x) * IN + first) =
      (v - norm.x) * norm.y * *(device const float4*)(scale + first) +
      *(device const float4*)(shift + first);
}

// ---------------------------------------------------------------- sound

// Errors in sound are easy to hear, so these kernels round nothing to 8 bits. Sound lies so:
//   maps     [sample][channels], in 32 bits, with channels padded to a multiple of 64
//   codes    [group][EDGE + sample + EDGE][64], where the edges are zeros
//   steps    [group][EDGE + sample + EDGE], only a scale
//   weights  [outputs / 64][group][tap][64 outputs][64], in half precision
constant int DILATION [[function_constant(25)]];  // samples between the taps
constant constexpr int EDGE = 32;

// A thread does 4 channels, and half a simdgroup a group of 64.
kernel void round_sound(device const float* from [[buffer(0)]],
                        device half* codes [[buffer(1)]],
                        device float* steps [[buffer(2)]],
                        constant int& samples [[buffer(3)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
  const int x = tg.x * 2 + lane / 16, line = samples + 2 * EDGE;
  if (x >= line) return;
  float4 v = 0;
  const int sample = x - EDGE, first = lane % 16 * 4;
  if (sample >= 0 && sample < samples)
    v = *(device const float4*)(from + ulong(sample) * IN + tg.y * GROUP + first);
  float top = max(max(abs(v.x), abs(v.y)), max(max(abs(v.z), abs(v.w)), 1e-30f));
#pragma clang loop unroll(full)
  for (int bit = 1; bit < 16; bit *= 2) top = max(top, simd_shuffle_xor(top, bit));
  const ulong at = ulong(tg.y) * line + x;
  *(device half4*)(codes + at * GROUP + first) = half4(v * (1024 / top));
  if (lane % 16 == 0) steps[at] = top / 1024;
}

// With STRIDE above 1 this is a transposed convolution: each of the STRIDE output samples after
// an input has its own part of the taps. A simdgroup makes 16 of those that have the same part.
kernel void convolve_sound(device half* codes [[buffer(0)]],
                           device const float* steps [[buffer(1)]],
                           device half* weights [[buffer(2)]],
                           device const float* bias [[buffer(3)]],
                           device float* to [[buffer(4)]],
                           constant int* c [[buffer(5)]],  // samples, padding of a transposed one
                           uint3 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  using X = tensor<device half, extents<int, GROUP, ROWS>, tensor_inline>;
  using W = tensor<device half, extents<int, GROUP, 64>, tensor_inline>;
  Product product;
  const int x = (tg.x * SGS + sg) * ROWS, samples = c[0], line = samples + 2 * EDGE;
  if (x >= samples) return;
  const int part = tg.y, out = tg.z * 64;
  const uint row = lane_row(lane), col = lane_col(lane);
  weights += ulong(out) * (IN * TAPS);
  float4 acc[8];
#pragma clang loop unroll(full)
  for (int k = 0; k < 8; k++) acc[k] = 0;
  for (int t = 0; t < TAPS; t++) {
    int shift = (t - TAPS / 2) * DILATION;
    if (STRIDE > 1) {
      if ((part + c[1] - t) % STRIDE != 0) continue;
      shift = (part + c[1] - t) / STRIDE;
    }
    for (int g = 0; g < IN / GROUP; g++) {
      const long from = long(g) * line + EDGE + x + shift;
      // The last tile may reach beyond a group, into zeros or a part of the next that nobody uses.
      X a(codes + from * GROUP, extents<int, GROUP, ROWS>());
      W w(weights + long(g * TAPS + t) * 64 * GROUP, extents<int, GROUP, 64>());
      auto y = product.template get_destination_cooperative_tensor<X, W, float>();
      product.run(a, w, y);
      const float step[2] = {steps[from + row], steps[from + row + 8]};
#pragma clang loop unroll(full)
      for (int k = 0; k < 8; k++)
        acc[k] += float4(y[4 * k], y[4 * k + 1], y[4 * k + 2], y[4 * k + 3]) * step[k % 2];
    }
  }
#pragma clang loop unroll(full)
  for (int k = 0; k < 8; k++) {
    const int sample = x + row + k % 2 * 8, o = out + col + k / 2 * 16;
    if (sample >= samples) continue;
    device float4* v = (device float4*)(to + (ulong(sample) * STRIDE + part) * OUT + o);
    const float4 sum = acc[k] + *(device const float4*)(bias + o);
    *v = ADDS ? *v + sum : sum;
  }
}

// The activation function x + sin(ax)^2 / b, at twice as many samples to keep out frequencies
// that are too high. This makes the samples, and the next kernel filters them. A thread does 4
// channels.
kernel void snake(device const float* from [[buffer(0)]],
                  device const float* a [[buffer(1)]],
                  device const float* b [[buffer(2)]],  // 1 / b
                  device const float* filter [[buffer(3)]],
                  device float* to [[buffer(4)]],
                  constant int& samples [[buffer(5)]],
                  uint tg [[threadgroup_position_in_grid]],
                  uint tid [[thread_index_in_threadgroup]],
                  uint threads [[threads_per_threadgroup]]) {
  const int columns = IN / 4, first = tid % columns * 4;
  const int x = tg * (threads / columns) + tid / columns;
  if (x >= samples * 2) return;
  float4 v = 0;
  // Every other sample is 0, also where the last one would repeat.
  for (int j = 0; j < 12; j++) {
    const int at = x + j - 6;
    if ((at > 0 && at % 2 == 1) || at >= samples * 2) continue;
    v += filter[j] * *(device const float4*)(from + ulong(max(at, 0) / 2) * IN + first);
  }
  v *= 2;
  const float4 s = sin(*(device const float4*)(a + first) * v);
  *(device float4*)(to + ulong(x) * IN + first) = v + *(device const float4*)(b + first) * s * s;
}

kernel void halve(device const float* from [[buffer(0)]],
                  device const float* filter [[buffer(1)]],
                  device float* to [[buffer(2)]],
                  constant int& samples [[buffer(3)]],
                  uint tg [[threadgroup_position_in_grid]],
                  uint tid [[thread_index_in_threadgroup]],
                  uint threads [[threads_per_threadgroup]]) {
  const int columns = IN / 4, first = tid % columns * 4;
  const int x = tg * (threads / columns) + tid / columns;
  if (x >= samples) return;
  float4 v = 0;
  for (int j = 0; j < 12; j++) {
    const int at = clamp(x * 2 + j - 5, 0, samples * 2 - 1);
    v += filter[j] * *(device const float4*)(from + ulong(at) * IN + first);
  }
  *(device float4*)(to + ulong(x) * IN + first) = v;
}

// to = from * scale, or that added to it.
kernel void add_sound(device const float4* from [[buffer(0)]],
                      device float4* to [[buffer(1)]],
                      constant int* c [[buffer(2)]],  // values / 4, 1 / scale
                      uint i [[thread_position_in_grid]]) {
  if (int(i) >= c[0]) return;
  const float4 v = from[i] / float(c[1]);
  to[i] = ADDS ? to[i] + v : v;
}

// Puts the weights of these convolutions in order. As quantize_taps, but in half precision.
template <typename T>
kernel void arrange_taps(device const T* weights [[buffer(0)]],
                         device half* tiles [[buffer(1)]],
                         constant int* c [[buffer(2)]],
                         uint2 p [[thread_position_in_grid]]) {
  const int group = p.x / TAPS, tap = p.x % TAPS, out = p.y;
  const ulong to = (ulong(out / 64) * (IN / GROUP * TAPS) + p.x) * 64 + out % 64;
  for (int i = 0; i < GROUP; i++) {
    const int in = group * GROUP + i;
    const bool real = out < c[0] && in < c[1];
    tiles[to * GROUP + i] = real ? half(weights[(ulong(out) * TAPS + tap) * c[1] + in]) : 0.0h;
  }
}
template [[host_name("arrange_taps_F32")]] kernel decltype(arrange_taps<float>)
    arrange_taps<float>;
template [[host_name("arrange_taps_BF16")]] kernel decltype(arrange_taps<bfloat>)
    arrange_taps<bfloat>;

// ---------------------------------------------------------------- loading

// Puts quantized weights of a checkpoint in the order above. One thread per output and group.
kernel void arrange(device const uchar* weights [[buffer(0)]],  // [OUT][IN]
                    device const ushort* scales [[buffer(1)]],  // [OUT][IN / GROUP], bfloat
                    device const ushort* biases [[buffer(2)]],
                    device uint* tiles [[buffer(3)]],
                    device bfloat2* table [[buffer(4)]],
                    uint2 p [[thread_position_in_grid]]) {
  const int groups = IN / GROUP;
  const ulong to = (ulong(p.y / 64) * groups + p.x) * 64 + p.y % 64;
  const ulong from = ulong(p.y) * groups + p.x;
  device const packed_uint4* w = (device const packed_uint4*)(weights + from * GROUP);
  for (int i = 0; i < 4; i++) {
    const uint4 v = uint4(w[i]) ^ 0x80808080u;  // the same as minus 128
    for (int j = 0; j < 4; j++) tiles[to * 16 + i * 4 + j] = v[j];
  }
  const float scale = float(as_type<bfloat>(scales[from]));
  const float bias = float(as_type<bfloat>(biases[from]));
  table[to] = bfloat2(bfloat(scale), bfloat(fma(128.0f, scale, bias)));
}

// Rounds a group of weights to 8 bits.
inline void round_weights(thread const float (&w)[GROUP], device char4* tiles,
                          device bfloat2* table) {
  float low = 0, high = 0;
  for (int i = 0; i < GROUP; i++) {
    low = min(low, w[i]);
    high = max(high, w[i]);
  }
  // The table has 16 bits, so its values are rounded before the weights are.
  const bfloat scale = bfloat(max((high - low) * (1.004f / 255), 1e-30f));
  const bfloat bias = bfloat(low + 127.75f * float(scale));
  for (int i = 0; i < 16; i++) {
    const float4 v(w[i * 4], w[i * 4 + 1], w[i * 4 + 2], w[i * 4 + 3]);
    tiles[i] = char4(clamp(rint((v - float(bias)) / float(scale)), -128.0f, 127.0f));
  }
  *table = bfloat2(scale, bias);
}

constant int CHANGED [[function_constant(26)]];  // LoRAs add something to the weights first
constant bool HAS_CHANGE = CHANGED;

// Quantizes weights to 8 bits and puts them in the order above. One thread as in arrange.
template <typename T>
kernel void quantize(device const T* weights [[buffer(0)]],  // [OUT][IN]
                     device char4* tiles [[buffer(1)]],
                     device bfloat2* table [[buffer(2)]],
                     device const float* change [[buffer(3), function_constant(HAS_CHANGE)]],
                     uint2 p [[thread_position_in_grid]]) {
  const ulong to = (ulong(p.y / 64) * (IN / GROUP) + p.x) * 64 + p.y % 64;
  const ulong from = ulong(p.y) * IN + p.x * GROUP;
  float w[GROUP];
  for (int i = 0; i < GROUP; i++) {
    w[i] = float(weights[from + i]);
    if (CHANGED) w[i] += change[from + i];
  }
  round_weights(w, tiles + to * 16, table + to);
}

// The same for weights that are quantized already. Groups that do not change stay as they are.
kernel void requantize(device const uchar* weights [[buffer(0)]],
                       device const ushort* scales [[buffer(1)]],
                       device const ushort* biases [[buffer(2)]],
                       device char4* tiles [[buffer(3)]],
                       device bfloat2* table [[buffer(4)]],
                       device const float* change [[buffer(5)]],  // [OUT][IN]
                       uint2 p [[thread_position_in_grid]]) {
  const int groups = IN / GROUP;
  const ulong to = (ulong(p.y / 64) * groups + p.x) * 64 + p.y % 64;
  const ulong from = ulong(p.y) * groups + p.x;
  weights += from * GROUP;
  change += from * GROUP;
  const float scale = float(as_type<bfloat>(scales[from]));
  const float bias = float(as_type<bfloat>(biases[from]));
  float w[GROUP];
  bool any = false;
  for (int i = 0; i < GROUP; i++) {
    w[i] = weights[i] * scale + bias + change[i];
    any |= change[i] != 0;
  }
  if (any) {
    round_weights(w, tiles + to * 16, table + to);
    return;
  }
  for (int i = 0; i < 16; i++) {
    const int4 v(weights[i * 4], weights[i * 4 + 1], weights[i * 4 + 2], weights[i * 4 + 3]);
    tiles[to * 16 + i] = char4(v - 128);
  }
  table[to] = bfloat2(bfloat(scale), bfloat(fma(128.0f, scale, bias)));
}

// The same for convolutions, without biases. What the kernels need beyond the real sizes is 0.
template <typename T>
kernel void quantize_taps(device const T* weights [[buffer(0)]],  // [output][tap][input]
                          device char4* tiles [[buffer(1)]],
                          device bfloat* factors [[buffer(2)]],
                          constant int* c [[buffer(3)]],  // the real outputs and inputs
                          uint2 p [[thread_position_in_grid]]) {
  const int group = p.x / TAPS, tap = p.x % TAPS, out = p.y;
  const ulong to = (ulong(out / 64) * (IN / GROUP * TAPS) + p.x) * 64 + out % 64;
  float w[GROUP], top = 0;
  for (int i = 0; i < GROUP; i++) {
    const int in = group * GROUP + i;
    const bool real = out < c[0] && in < c[1];
    w[i] = real ? float(weights[(ulong(out) * TAPS + tap) * c[1] + in]) : 0.0f;
    top = max(top, abs(w[i]));
  }
  // A little more than needed, as factors have 16 bits.
  const bfloat factor = bfloat(max(top * (1.004f / 127), 1e-30f));
  for (int i = 0; i < 16; i++) {
    const float4 v(w[i * 4], w[i * 4 + 1], w[i * 4 + 2], w[i * 4 + 3]);
    tiles[to * 16 + i] = char4(clamp(rint(v / float(factor)), -127.0f, 127.0f));
  }
  factors[to] = factor;
}
template [[host_name("quantize_taps_F32")]] kernel decltype(quantize_taps<float>)
    quantize_taps<float>;
template [[host_name("quantize_taps_BF16")]] kernel decltype(quantize_taps<bfloat>)
    quantize_taps<bfloat>;
template [[host_name("quantize_taps_F16")]] kernel decltype(quantize_taps<half>)
    quantize_taps<half>;
template [[host_name("quantize_F32")]] kernel decltype(quantize<float>) quantize<float>;
template [[host_name("quantize_BF16")]] kernel decltype(quantize<bfloat>) quantize<bfloat>;
template [[host_name("quantize_F16")]] kernel decltype(quantize<half>) quantize<half>;
