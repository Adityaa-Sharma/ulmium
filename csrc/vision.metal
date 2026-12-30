// Metal kernels for the part of a language model that looks at images: a transformer in which
// every patch of an image sees all the others.
//
// Python compiles this for the sizes of a model, and defines before it:
//   T            the type of the weights and of what products read and make, bfloat or half
//   TENSOR       whether to use the GPU's neural accelerators
//   DIM, HEADS, HEAD, EPS
//   BIASES       1 for towers with LayerNorm and biases, 0 for those of Gemma 4 with RMSNorm
//   CLIPS        1 if what products read and make stays within ranges from the checkpoint
//   PLAIN        1 for that of Mistral, with RMSNorm only before the parts of a layer, and silu
//
// How things lie in memory:
//   stream   [patches][DIM], in 32 bits
//   weights  [outputs][inputs], both padded with zeros to a multiple of 64
//   heads    [head][patches][SPAN], or [WIDE] for values, both padded with zeros
// Patches are padded to a multiple of 64, and nobody reads what the padding holds.
using namespace metal;

constant constexpr float LOWEST = -1e30f;
constant constexpr int SPAN = (HEAD + 15) / 16 * 16, WIDE = (HEAD + 63) / 64 * 64;

constant int IN [[function_constant(0)]];
constant int OUT [[function_constant(1)]];
constant int ADDS [[function_constant(2)]];    // first adds what a layer made
constant int VALUES [[function_constant(3)]];  // these are neither scaled nor rotated

// Keeps numbers in a range, whose ends are the bits of floats.
template <typename V>
inline V clip(V v, constant int* range) {
#if CLIPS
  return clamp(v, V(as_type<float>(range[0])), V(as_type<float>(range[1])));
#else
  return v;
#endif
}

// ---------------------------------------------------------------- products

#if TENSOR
using namespace mpp::tensor_ops;

// 32 patches x 64 outputs.
kernel void product(device T* x [[buffer(0)]],
                    device T* weights [[buffer(1)]],
                    device T* y [[buffer(2)]],
                    constant int& n [[buffer(3)]],
                    uint2 tg [[threadgroup_position_in_grid]]) {
  using Rows = tensor<device T, dextents<int, 2>, tensor_inline>;
  constexpr auto how = matmul2d_descriptor(32, 64, static_cast<int>(dynamic_extent), false, true);
  matmul2d<how, execution_simdgroup> op;
  Rows left(x + ulong(tg.y) * 32 * IN, dextents<int, 2>(IN, 32));
  Rows right(weights + ulong(tg.x) * 64 * IN, dextents<int, 2>(IN, 64));
  Rows to(y + ulong(tg.y) * 32 * OUT + tg.x * 64, dextents<int, 2>(64, 32),
          array<int, 2>{1, OUT});
  op.run(left, right, to);
}
#else
// A threadgroup of 4 simdgroups makes 32 patches x 32 outputs.
kernel void product(device const T* x [[buffer(0)]],
                    device const T* weights [[buffer(1)]],
                    device T* y [[buffer(2)]],
                    constant int& n [[buffer(3)]],
                    uint2 tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    threadgroup float* xt [[threadgroup(0)]],
                    threadgroup float* wt [[threadgroup(1)]]) {
  const int out0 = tg.x * 32, tok0 = tg.y * 32;
  const int row = tid / 4, col = tid % 4 * 8;
  const int si = sg / 2 * 16, sj = sg % 2 * 16;
  const bool used = tok0 + row < n;
  x += ulong(tok0 + row) * IN + col;
  weights += ulong(out0 + row) * IN + col;
  threadgroup float* xd = xt + row * 32 + col;
  threadgroup float* wd = wt + row * 32 + col;
  simdgroup_float8x8 c00(0), c01(0), c10(0), c11(0);
  for (int k = 0; k < IN; k += 32) {
    for (int i = 0; i < 8; i++) {
      xd[i] = used ? float(x[k + i]) : 0.0f;
      wd[i] = float(weights[k + i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int q = 0; q < 32; q += 8) {
      simdgroup_float8x8 a0, a1, b0, b1;
      simdgroup_load(a0, xt + si * 32 + q, 32);
      simdgroup_load(a1, xt + (si + 8) * 32 + q, 32);
      simdgroup_load(b0, wt + sj * 32 + q, 32, ulong2(0), true);
      simdgroup_load(b1, wt + (sj + 8) * 32 + q, 32, ulong2(0), true);
      simdgroup_multiply_accumulate(c00, a0, b0, c00);
      simdgroup_multiply_accumulate(c01, a0, b1, c01);
      simdgroup_multiply_accumulate(c10, a1, b0, c10);
      simdgroup_multiply_accumulate(c11, a1, b1, c11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  simdgroup_store(c00, xt + si * 32 + sj, 32);
  simdgroup_store(c01, xt + si * 32 + sj + 8, 32);
  simdgroup_store(c10, xt + (si + 8) * 32 + sj, 32);
  simdgroup_store(c11, xt + (si + 8) * 32 + sj + 8, 32);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!used) return;
  y += ulong(tok0 + row) * OUT + out0 + col;
  for (int i = 0; i < 8; i++) y[i] = T(xd[i]);
}
#endif

// The usual approximation. tanh is 1 long before 9, and its exp() would overflow later.
inline float4 gelu(float4 x) {
  return 0.5f * x * (1.0f + tanh(clamp(0.7978845608f * (x + 0.044715f * x * x * x), -9.0f, 9.0f)));
}

inline float4 silu(float4 x) { return x / (1.0f + exp(-x)); }

#if BIASES
// gelu(made + bias)
kernel void gate(device const vec<T, 4>* made [[buffer(0)]],
                 device const float4* bias [[buffer(1)]],
                 device vec<T, 4>* to [[buffer(2)]],
                 constant int& count [[buffer(3)]],
                 uint i [[thread_position_in_grid]]) {
  if (int(i) >= count) return;
  to[i] = vec<T, 4>(gelu(float4(made[i]) + bias[i % (OUT / 4)]));
}
#else
// gelu(gate) * up, or with silu
kernel void gate(device const vec<T, 4>* gates [[buffer(0)]],
                 device const vec<T, 4>* ups [[buffer(1)]],
                 device vec<T, 4>* to [[buffer(2)]],
                 constant int* c [[buffer(3)]],  // count, and the ranges of all three
                 uint i [[thread_position_in_grid]]) {
  if (int(i) >= c[0]) return;
  const float4 gate = clip(float4(gates[i]), c + 1), up = clip(float4(ups[i]), c + 3);
  to[i] = vec<T, 4>(clip((PLAIN ? silu(gate) : gelu(gate)) * up, c + 5));
}
#endif

// ---------------------------------------------------------------- norms

inline float together(float v, uint sg, uint sgs, threadgroup float* shared) {
  shared[sg] = simd_sum(v);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sum = 0;
  for (uint i = 0; i < sgs; i++) sum += shared[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return sum;
}

#if BIASES
// stream += made + bias, and then x = norm(stream) * scale + shift. A threadgroup is a patch.
kernel void prepare(device float4* stream [[buffer(0)]],
                    device const vec<T, 4>* made [[buffer(1)]],  // only read if ADDS
                    device const float4* bias [[buffer(2)]],
                    device const float4* scale [[buffer(3)]],
                    device vec<T, 4>* x [[buffer(4)]],
                    device const float4* shift [[buffer(5)]],
                    uint tok [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint sgs [[simdgroups_per_threadgroup]],
                    threadgroup float* shared [[threadgroup(0)]]) {
  const ulong at = ulong(tok) * (DIM / 4) + tid;
  float4 h = stream[at];
  if (ADDS) stream[at] = h = h + float4(made[at]) + bias[tid];
  h -= together(dot(h, float4(1)), sg, sgs, shared) / DIM;
  const float square = together(dot(h, h), sg, sgs, shared) / DIM;
  x[at] = vec<T, 4>(h * rsqrt(square + EPS) * scale[tid] + shift[tid]);
}
#else
// stream += norm(made) * after, and then x = norm(stream) * before. A threadgroup is a patch.
// If the tower is PLAIN, made is added as it is.
kernel void prepare(device float4* stream [[buffer(0)]],
                    device const vec<T, 4>* made [[buffer(1)]],  // only read if ADDS
                    device const float4* after [[buffer(2)]],
                    device const float4* before [[buffer(3)]],
                    device vec<T, 4>* x [[buffer(4)]],
                    constant int* ranges [[buffer(5)]],  // of made and x
                    uint tok [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint sgs [[simdgroups_per_threadgroup]],
                    threadgroup float* shared [[threadgroup(0)]]) {
  const ulong at = ulong(tok) * (DIM / 4) + tid;
  float4 h = stream[at];
  if (ADDS) {
    const float4 v = clip(float4(made[at]), ranges);
#if PLAIN
    h += v;
#else
    h += v * rsqrt(together(dot(v, v), sg, sgs, shared) / DIM + EPS) * after[tid];
#endif
    stream[at] = h;
  }
  h = h * rsqrt(together(dot(h, h), sg, sgs, shared) / DIM + EPS) * before[tid];
  x[at] = vec<T, 4>(clip(h, ranges + 2));
}
#endif

// ---------------------------------------------------------------- attention

#if BIASES || PLAIN
// Adds the bias to one head of a patch, which is zero if the tower is PLAIN. Queries and keys are scaled, so that their products come
// out divided by sqrt(HEAD), and rotated: element i together with i + HEAD / 2.
kernel void rotate(device const T* made [[buffer(0)]],        // [patch][HEADS][HEAD]
                   device const float* bias [[buffer(1)]],    // [HEADS][HEAD]
                   device const float2* turns [[buffer(2)]],  // [patch][HEAD / 2], cos and sin
                   device half* heads [[buffer(3)]],
                   constant int& room [[buffer(4)]],          // for patches per head
                   uint2 tg [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
  constexpr int HALF = HEAD / 2;
  const int width = VALUES ? WIDE : SPAN;
  made += (ulong(tg.x) * HEADS + tg.y) * HEAD;
  bias += tg.y * HEAD;
  heads += (ulong(tg.y) * room + tg.x) * width;
  turns += tg.x * HALF;
  const float scale = rsqrt(sqrt(float(HEAD)));
  for (int e = lane; e < width; e += 32) {
    if (VALUES || e >= HEAD) {
      heads[e] = e < HEAD ? half(float(made[e]) + bias[e]) : 0.0h;
      continue;
    }
    const bool low = e < HALF;
    const int other = low ? e + HALF : e - HALF;
    const float2 turn = turns[e % HALF];
    const float a = float(made[e]) + bias[e], b = float(made[other]) + bias[other];
    heads[e] = half(scale * (low ? a * turn.x - b * turn.y : a * turn.x + b * turn.y));
  }
}
#else
// Normalizes one head of a patch. In queries and keys, the first half of a head is then rotated
// by the patch's column, and the second half by its row.
kernel void rotate(device const T* made [[buffer(0)]],        // [patch][HEADS][HEAD]
                   device const float* norm [[buffer(1)]],
                   device const float2* turns [[buffer(2)]],  // [patch][HEAD / 2], cos and sin
                   device half* heads [[buffer(3)]],
                   constant int* c [[buffer(4)]],  // room for patches per head, and made's range
                   uint2 tg [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
  constexpr int QUARTER = HEAD / 4;
  const int width = VALUES ? WIDE : SPAN;
  made += (ulong(tg.x) * HEADS + tg.y) * HEAD;
  heads += (ulong(tg.y) * c[0] + tg.x) * width;
  turns += tg.x * (HEAD / 2);
  float square = 0;
  for (int e = lane; e < HEAD; e += 32) {
    const float v = clip(float(made[e]), c + 1);
    square += v * v;
  }
  const float inv = rsqrt(simd_sum(square) / HEAD + EPS);
  for (int e = lane; e < width; e += 32) {
    if (VALUES || e >= HEAD) {
      heads[e] = e < HEAD ? half(clip(float(made[e]), c + 1) * inv) : 0.0h;
      continue;
    }
    const int axis = e / (2 * QUARTER), i = e % (2 * QUARTER);
    const bool low = i < QUARTER;
    const int other = low ? e + QUARTER : e - QUARTER;
    const float2 turn = turns[axis * QUARTER + i % QUARTER];
    const float a = clip(float(made[e]), c + 1) * inv * norm[e];
    const float b = clip(float(made[other]), c + 1) * inv * norm[other];
    heads[e] = half(low ? a * turn.x - b * turn.y : a * turn.x + b * turn.y);
  }
}
#endif

#if TENSOR
// A simdgroup is 16 patches of a head. For each 64 keys, scores = Q x K^T, softmax weights in
// registers, then acc += weights x V. The weights are relative to a reference score per patch.
// It moves only when a score passes it by MARGIN, which keeps exp() within half's range.
constant constexpr float MARGIN = 8;
constant constexpr int KEYS = 64, ROWS = 16;

// A lane holds four neighbouring columns from two rows, and then the same from the next 16
// columns. Apple does not document that, so layout_check compares it when a model loads.
inline uint lane_row(uint lane) { return ((lane >> 1) & 3) | ((lane >> 2) & 4); }
inline uint lane_col(uint lane) { return ((lane & 1) | ((lane >> 2) & 2)) * 4; }

using Heads = tensor<device half, extents<int, SPAN, ROWS>, tensor_inline>;
using Keys = tensor<device half, extents<int, SPAN, KEYS>, tensor_inline>;
using Values = tensor<device half, extents<int, 64, KEYS>, tensor_inline>;
using Score = matmul2d<matmul2d_descriptor(ROWS, KEYS, SPAN, false, true), execution_simdgroup>;
using Mix = matmul2d<matmul2d_descriptor(ROWS, 64, KEYS, false, false, false,
                                         matmul2d_descriptor::mode::multiply_accumulate),
                     execution_simdgroup>;

template <typename Tensor>
inline bool in_order(thread const Tensor& t, uint lane) {
  bool ok = t.get_capacity() == 32;
  for (ushort i = 0; ok && i < 32; i++) {
    const auto at = t.get_multidimensional_index(i);
    ok = uint(at[0]) == lane_col(lane) + i % 4 + i / 8 * 16 &&
         uint(at[1]) == lane_row(lane) + i / 4 % 2 * 8;
  }
  return ok;
}

kernel void layout_check(device uint* wrong [[buffer(0)]],
                         uint lane [[thread_index_in_simdgroup]]) {
  Score score;
  Mix mix;
  auto s = score.template get_destination_cooperative_tensor<Heads, Keys, float>();
  auto w = mix.template get_left_input_cooperative_tensor<half, half, float>();
  auto a = mix.template get_destination_cooperative_tensor<decltype(w), Values, float>();
  wrong[lane] = !(in_order(s, lane) && in_order(w, lane) && in_order(a, lane));
}

kernel void attention(device half* q [[buffer(0)]],
                      device half* k [[buffer(1)]],
                      device half* v [[buffer(2)]],
                      device T* out [[buffer(3)]],     // [patch][HEADS][HEAD]
                      constant int* c [[buffer(4)]],  // patches, room for them, and out's range
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
  const int n = c[0], first_row = tg.x * ROWS, head = tg.y;
  const ulong at = ulong(head) * c[1];
  q += (at + first_row) * SPAN;
  k += at * SPAN;
  v += at * WIDE;
  Score score;
  Mix mix;
  auto weights = mix.template get_left_input_cooperative_tensor<half, half, float>();
  using W = decltype(weights);
  auto a = mix.template get_destination_cooperative_tensor<W, Values, float>();
  auto b = mix.template get_destination_cooperative_tensor<W, Values, float>();
#pragma clang loop unroll(full)
  for (ushort i = 0; i < 32; i++) a[i] = b[i] = 0;
  const int row = first_row + lane_row(lane), col = lane_col(lane);
  const bool2 used = row + int2(0, 8) < n;  // the others must not decide anything
  float2 ref = LOWEST, total = 0;
  for (int first = 0; first < n; first += KEYS) {
    auto s = score.template get_destination_cooperative_tensor<Heads, Keys, float>();
    Heads queries(q, extents<int, SPAN, ROWS>());
    Keys keys(k + ulong(first) * SPAN, extents<int, SPAN, KEYS>());
    score.run(queries, keys, s);
    float2 top = LOWEST;
#pragma clang loop unroll(full)
    for (int i = 0; i < 32; i++) {
      if (first + KEYS > n && first + col + i % 4 + i / 8 * 16 >= n) s[i] = LOWEST;
      top[i / 4 % 2] = max(top[i / 4 % 2], float(s[i]));
    }
    if (first == 0 || simd_any(any(used && top > ref + MARGIN))) {
      // Lanes whose numbers differ in bits 0 and 3 hold the same rows.
      top = max(top, simd_shuffle_xor(top, 1));
      top = max(max(top, simd_shuffle_xor(top, 8)), ref);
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
    device half* some = v + ulong(first) * WIDE;
    const array<int, 2> stride{1, WIDE};
    Values low(some, extents<int, 64, KEYS>(), stride);
    mix.run(weights, low, a);
    if (WIDE > 64) {
      Values high(some + 64, extents<int, 64, KEYS>(), stride);
      mix.run(weights, high, b);
    }
  }
  total += simd_shuffle_xor(total, 1);
  total += simd_shuffle_xor(total, 8);
#pragma clang loop unroll(full)
  for (ushort i = 0; i < 32; i++) {
    const int r = i / 4 % 2, e = col + i % 4 + i / 8 * 16;
    if (!used[r]) continue;
    device T* to = out + (ulong(row + r * 8) * HEADS + head) * HEAD;
    if (e < HEAD) to[e] = T(clip(a[i] / total[r], c + 2));
    if (e + 64 < HEAD) to[e + 64] = T(clip(b[i] / total[r], c + 2));
  }
}
#else
// The same for 16 patches of a head per threadgroup and 32 keys at a time, in threadgroup memory.
// Each row of scores belongs to one simdgroup, which keeps its softmax.
constant constexpr int ROWS = 16, KEYS = 32;

kernel void attention(device const half* q [[buffer(0)]],
                      device const half* k [[buffer(1)]],
                      device const half* v [[buffer(2)]],
                      device T* out [[buffer(3)]],
                      constant int* c [[buffer(4)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint sgs [[simdgroups_per_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      threadgroup float* qt [[threadgroup(0)]],     // [ROWS][HEAD]
                      threadgroup float* kt [[threadgroup(1)]],     // [KEYS][HEAD]
                      threadgroup float* vt [[threadgroup(2)]],     // [KEYS][HEAD]
                      threadgroup float* s [[threadgroup(3)]],      // [ROWS][KEYS]
                      threadgroup float* acc [[threadgroup(4)]]) {  // [ROWS][HEAD]
  constexpr int PARTS = HEAD / 8;
  const int threads = sgs * 32;
  const int n = c[0], first_row = tg.x * ROWS, head = tg.y;
  const ulong at = ulong(head) * c[1];
  q += (at + first_row) * SPAN;
  k += at * SPAN;
  v += at * WIDE;
  for (int i = tid; i < ROWS * HEAD; i += threads) {
    const int row = i / HEAD;
    qt[i] = first_row + row < n ? float(q[row * SPAN + i % HEAD]) : 0.0f;
    acc[i] = 0;
  }
  float ref[ROWS], total[ROWS];
  for (int r = 0; r < ROWS; r++) ref[r] = LOWEST, total[r] = 0;
  for (int first = 0; first < n; first += KEYS) {
    for (int i = tid; i < KEYS * HEAD; i += threads) {
      const int key = first + i / HEAD, e = i % HEAD;
      kt[i] = key < n ? float(k[ulong(key) * SPAN + e]) : 0.0f;
      vt[i] = key < n ? float(v[ulong(key) * WIDE + e]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = sg; i < ROWS / 8 * (KEYS / 8); i += sgs) {
      const int row = i / (KEYS / 8) * 8, key = i % (KEYS / 8) * 8;
      simdgroup_float8x8 sum(0), a, b;
      for (int p = 0; p < PARTS; p++) {
        simdgroup_load(a, qt + row * HEAD + p * 8, HEAD);
        simdgroup_load(b, kt + key * HEAD + p * 8, HEAD, ulong2(0), true);
        simdgroup_multiply_accumulate(sum, a, b, sum);
      }
      simdgroup_store(sum, s + row * KEYS + key, KEYS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = sg; r < ROWS; r += sgs) {
      const float score = first + int(lane) < n ? s[r * KEYS + lane] : LOWEST;
      const float top = max(ref[r], simd_max(score)), shrink = exp(ref[r] - top);
      const float weight = exp(score - top);
      ref[r] = top;
      total[r] = total[r] * shrink + simd_sum(weight);
      s[r * KEYS + lane] = weight;
      for (int e = lane; e < HEAD; e += 32) acc[r * HEAD + e] *= shrink;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = sg; i < ROWS / 8 * PARTS; i += sgs) {
      const int row = i / PARTS * 8, p = i % PARTS * 8;
      simdgroup_float8x8 sum, a, b;
      simdgroup_load(sum, acc + row * HEAD + p, HEAD);
      for (int key = 0; key < KEYS; key += 8) {
        simdgroup_load(a, s + row * KEYS + key, KEYS);
        simdgroup_load(b, vt + key * HEAD + p, HEAD);
        simdgroup_multiply_accumulate(sum, a, b, sum);
      }
      simdgroup_store(sum, acc + row * HEAD + p, HEAD);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (int r = sg; r < ROWS && first_row + r < n; r += sgs) {
    device T* to = out + (ulong(first_row + r) * HEADS + head) * HEAD;
    for (int e = lane; e < HEAD; e += 32) to[e] = T(clip(acc[r * HEAD + e] / total[r], c + 2));
  }
}
#endif
