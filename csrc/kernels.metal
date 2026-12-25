// Metal kernels for ulmium.
//
// This file is compiled at model load, after a prelude (ulm_create) that fixes the
// model's shapes and types, so the compiler sees every size below as a constant:
//   T        activation, KV and scale type (half or bfloat, as in the checkpoint)
//   BITS     weight bits (4 or 8)
//   GROUP    weights per quantization group
//   DIM, HEADS, KV_HEADS, HEAD_DIM, VOCAB, QK_NORM, EPS
//   SHARE    query heads per attention threadgroup, which read one KV head
//   BLOCK    tokens per KV block
//   MAX_BLOCKS  entries per sequence in the block table
//   TENSOR   whether to build the kernels that use the GPU's neural accelerators
//
// A step works on a flat list of N tokens. Each token knows its sequence and its
// position, so prompt and decode tokens from different requests share a step
// without padding.
#include <metal_stdlib>
using namespace metal;

// A finite stand-in for -infinity, which fast math does not promise to respect.
constant constexpr float LOWEST = -1e30f;

constant int IN [[function_constant(0)]];
constant int OUT [[function_constant(1)]];

// ---------------------------------------------------------------- embedding

inline uint unpack(device const uchar* row, uint i) {
#if BITS == 4
  uchar b = row[i >> 1];
  return (i & 1) ? (b >> 4) : (b & 15);
#else
  return row[i];
#endif
}

// A negative token id means "output -1-id of the previous step", which lets the
// CPU submit a step before it has seen the tokens the last one sampled.
kernel void embed(device const uchar* w [[buffer(0)]],
                  device const T* scales [[buffer(1)]],
                  device const T* biases [[buffer(2)]],
                  device const int* tokens [[buffer(3)]],
                  device const int* previous [[buffer(4)]],
                  device T* h [[buffer(5)]],
                  uint2 p [[thread_position_in_grid]]) {
  int id = tokens[p.y];
  if (id < 0) id = previous[-1 - id];
  ulong g = ulong(id) * (DIM / GROUP) + p.x / GROUP;
  device const uchar* row = w + ulong(id) * (DIM * BITS / 8);
  h[p.y * DIM + p.x] = T(float(scales[g]) * float(unpack(row, p.x)) + float(biases[g]));
}

// ---------------------------------------------------------------- linear

// Quantized matrix-vector product, one per token. Used for small N, where the
// cost is reading the weights. A threadgroup is 2 simdgroups of 4 output rows.
kernel void qmv(device const uchar* w [[buffer(0)]],
                device const T* scales [[buffer(1)]],
                device const T* biases [[buffer(2)]],
                device const T* x [[buffer(3)]],
                device T* y [[buffer(4)]],
                uint2 tg [[threadgroup_position_in_grid]],
                uint sg [[simdgroup_index_in_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]) {
  const int row0 = (tg.x * 2 + sg) * 4;
  const int row_bytes = IN * BITS / 8;
  const int row_groups = IN / GROUP;
  x += tg.y * IN;
  float4 acc = 0;
#if BITS == 4
  constexpr int PER = 16;
  // Masked nibbles are left in place and x is scaled down instead of shifting.
  const float4 place = float4(1.0f, 1.0f / 16, 1.0f / 256, 1.0f / 4096);
  for (int j = lane * PER; j < IN; j += 32 * PER) {
    float4 v[4];
    float sum = 0;
    for (int i = 0; i < 4; i++) {
      float4 e = float4(x[j + 4 * i], x[j + 4 * i + 1], x[j + 4 * i + 2], x[j + 4 * i + 3]);
      sum += e.x + e.y + e.z + e.w;
      v[i] = e * place;
    }
    for (int r = 0; r < 4; r++) {
      device const ushort* p = (device const ushort*)(w + ulong(row0 + r) * row_bytes + j / 2);
      float a = 0;
      for (int i = 0; i < 4; i++)
        a += dot(v[i], float4(uint4(p[i]) & uint4(0x000f, 0x00f0, 0x0f00, 0xf000)));
      ulong g = ulong(row0 + r) * row_groups + j / GROUP;
      acc[r] += float(scales[g]) * a + float(biases[g]) * sum;
    }
  }
#else
  constexpr int PER = 8;
  for (int j = lane * PER; j < IN; j += 32 * PER) {
    float4 lo = float4(x[j], x[j + 1], x[j + 2], x[j + 3]);
    float4 hi = float4(x[j + 4], x[j + 5], x[j + 6], x[j + 7]);
    float sum = dot(lo + hi, float4(1));
    for (int r = 0; r < 4; r++) {
      device const uchar* p = w + ulong(row0 + r) * row_bytes + j;
      float a = dot(lo, float4(p[0], p[1], p[2], p[3])) + dot(hi, float4(p[4], p[5], p[6], p[7]));
      ulong g = ulong(row0 + r) * row_groups + j / GROUP;
      acc[r] += float(scales[g]) * a + float(biases[g]) * sum;
    }
  }
#endif
  acc = simd_sum(acc);
  device T* o = y + tg.y * OUT + row0;
  for (int r = 0; r < 4; r++) o[r] = T(acc[r]);
}

// Quantized matrix-matrix product for prompt batches. A threadgroup of 4
// simdgroups makes a 32x32 output tile (tokens x outputs), dequantizing each
// 32x32 weight tile once for all 32 tokens.
kernel void qmm(device const uchar* w [[buffer(0)]],
                device const T* scales [[buffer(1)]],
                device const T* biases [[buffer(2)]],
                device const T* x [[buffer(3)]],
                device T* y [[buffer(4)]],
                constant int& n [[buffer(5)]],
                uint2 tg [[threadgroup_position_in_grid]],
                uint tid [[thread_index_in_threadgroup]],
                uint sg [[simdgroup_index_in_threadgroup]],
                threadgroup float* xt [[threadgroup(0)]],
                threadgroup float* wt [[threadgroup(1)]]) {
  const int out0 = tg.x * 32, tok0 = tg.y * 32;
  const int r = tid / 4, c = (tid % 4) * 8;
  const int si = (sg / 2) * 16, sj = (sg % 2) * 16;
  const bool live = tok0 + r < n;
  device const T* xr = x + (tok0 + r) * IN + c;
  device const uchar* wr = w + ulong(out0 + r) * (IN * BITS / 8) + c * BITS / 8;
  device const T* sr = scales + ulong(out0 + r) * (IN / GROUP);
  device const T* br = biases + ulong(out0 + r) * (IN / GROUP);
  threadgroup float* xd = xt + r * 32 + c;
  threadgroup float* wd = wt + r * 32 + c;

  simdgroup_float8x8 c00(0), c01(0), c10(0), c11(0);
  for (int k = 0; k < IN; k += 32) {
    for (int i = 0; i < 8; i++) xd[i] = live ? float(xr[k + i]) : 0.0f;
    const int g = (k + c) / GROUP;
    const float s = sr[g], b = br[g];
    device const uchar* p = wr + k * BITS / 8;
#if BITS == 4
    for (int i = 0; i < 4; i++) {
      wd[2 * i] = s * float(p[i] & 15) + b;
      wd[2 * i + 1] = s * float(p[i] >> 4) + b;
    }
#else
    for (int i = 0; i < 8; i++) wd[i] = s * float(p[i]) + b;
#endif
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
  if (live) {
    device T* o = y + (tok0 + r) * OUT + out0 + c;
    for (int i = 0; i < 8; i++) o[i] = T(xd[i]);
  }
}

#if TENSOR
// The same product on the neural accelerators (Apple10 and later). They multiply x
// by the packed weights q as stored, but cannot apply our scales, so each
// quantization group g is one product, scaled in registers:
//   y = sum over g of (x_g * q_g) * scale_g + sum(x_g) * bias_g
// The bias part is a small product of its own, with the sums from group_sums.
kernel void group_sums(device const T* x [[buffer(0)]],
                       device float* sums [[buffer(1)]],
                       uint2 p [[thread_position_in_grid]]) {
  x += p.y * IN + p.x * GROUP;
  float sum = 0;
  for (int i = 0; i < GROUP; i++) sum += float(x[i]);
  sums[p.y * (IN / GROUP) + p.x] = sum;
}

#if BITS == 4
typedef uint4b_format Packed;
#else
typedef uchar Packed;
#endif

// Large steps have enough tiles to fill the GPU: a threadgroup is SG_ROWS x SG_COLS
// simdgroups, each with a ROWS x 32 output tile. Small steps do not, so there PARTS
// simdgroups share one tile, each with some of the groups, and add up at the end.
// Buffers are padded to 32 rows, so tiles never need bounds checks.
constant int SG_ROWS [[function_constant(3)]];
constant int SG_COLS [[function_constant(4)]];
constant int PARTS [[function_constant(5)]];

// Large steps go through the tiles in strips of strip.x across the outputs and
// strip.y along the tokens, so that weights are still cached for the next tokens.
// Their grid has one dimension because the GPU walks others in an order of its own.
constant bool STRIPS = SG_ROWS > 1;
template <int ROWS>
kernel void qmm_tensor(device uchar* w [[buffer(0)]],
                       device const T* scales [[buffer(1)]],
                       device T* biases [[buffer(2)]],
                       device T* x [[buffer(3)]],
                       device T* y [[buffer(4)]],
                       device float* sums [[buffer(5)]],
                       constant uint2& strip [[buffer(6), function_constant(STRIPS)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint tid [[thread_index_in_threadgroup]],
                       threadgroup float* shared [[threadgroup(0)]]) {
  using namespace mpp::tensor_ops;
  constexpr int COLS = 32;
  if (STRIPS) {
    const uint before = tg.x / (strip.x * strip.y), i = tg.x % (strip.x * strip.y);
    tg = uint2(before * strip.x + i % strip.x, i / strip.x);
  }
  const int groups = IN / GROUP;
  const int part = sg / (SG_ROWS * SG_COLS), tile = sg % (SG_ROWS * SG_COLS);
  const int out0 = (tg.x * SG_COLS + tile % SG_COLS) * COLS;
  const int tok0 = (tg.y * SG_ROWS + tile / SG_COLS) * ROWS;
  w += ulong(out0) * (IN * BITS / 8);
  scales += ulong(out0) * groups;
  biases += ulong(out0) * groups;
  x += tok0 * IN;
  sums += tok0 * groups;
  threadgroup float* mine = shared + sg * ROWS * COLS;

  // A cooperative tensor's layout depends on its operation, so the bias product
  // reaches the other one through memory.
  tensor start(mine, extents<int, COLS, ROWS>(), array<int, 2>{1, COLS});
  if (part == 0) {
    constexpr auto bias_shape =
        matmul2d_descriptor(ROWS, COLS, static_cast<int>(dynamic_extent), false, true);
    matmul2d<bias_shape, execution_simdgroup> bias_product;
    tensor s(sums, dextents<int, 2>(groups, ROWS), array<int, 2>{1, groups});
    tensor b(biases, dextents<int, 2>(groups, COLS), array<int, 2>{1, groups});
    bias_product.run(s, b, start);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  using X = tensor<device T, extents<int, GROUP, ROWS>, tensor_inline>;
  using W = tensor<device Packed, extents<int, GROUP, COLS>, tensor_inline>;
  constexpr auto shape = matmul2d_descriptor(ROWS, COLS, GROUP, false, true);
  matmul2d<shape, execution_simdgroup> product;
  auto acc = product.template get_destination_cooperative_tensor<X, W, float>();
  if (part == 0) {
    acc.load(start);
  } else {
#pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); i++) acc[i] = 0;
  }
  for (int g = groups * part / PARTS; g < groups * (part + 1) / PARTS; g++) {
    X xg(x + g * GROUP, extents<int, GROUP, ROWS>(), array<int, 2>{1, IN});
    W wg(w + g * (GROUP * BITS / 8), extents<int, GROUP, COLS>(), array<int, 2>{1, IN});
    auto y_g = product.template get_destination_cooperative_tensor<X, W, float>();
    product.run(xg, wg, y_g);
#pragma clang loop unroll(full)
    for (ushort i = 0; i < y_g.get_capacity(); i++)
      acc[i] += y_g[i] * float(scales[y_g.get_multidimensional_index(i)[0] * groups + g]);
  }
  if (PARTS > 1) {
    acc.store(start);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = tid; e < ROWS * COLS; e += PARTS * 32) {
      float sum = 0;
      for (int i = 0; i < PARTS; i++) sum += shared[i * ROWS * COLS + e];
      y[(tok0 + e / COLS) * OUT + out0 + e % COLS] = T(sum);
    }
    return;
  }
  auto rounded = product.template get_destination_cooperative_tensor<X, W, T>();
#pragma clang loop unroll(full)
  for (ushort i = 0; i < rounded.get_capacity(); i++) rounded[i] = T(acc[i]);
  tensor out(y + tok0 * OUT + out0, extents<int, COLS, ROWS>(), array<int, 2>{1, OUT});
  rounded.store(out);
}
template [[host_name("qmm_tensor8")]] kernel decltype(qmm_tensor<8>) qmm_tensor<8>;
template [[host_name("qmm_tensor16")]] kernel decltype(qmm_tensor<16>) qmm_tensor<16>;
template [[host_name("qmm_tensor32")]] kernel decltype(qmm_tensor<32>) qmm_tensor<32>;
#endif

// ---------------------------------------------------------------- norms, MLP

// Optionally h += d, then out = rms_norm(h) * weight. ADD is function constant 2.
// One threadgroup per token. Every other stage waits for this one, so it is spread
// over several simdgroups.
constant bool ADD [[function_constant(2)]];
constant constexpr int NORM_SGS = 8;
kernel void add_norm(device T* h [[buffer(0)]],
                     device const T* d [[buffer(1)]],
                     device const T* weight [[buffer(2)]],
                     device T* out [[buffer(3)]],
                     uint tok [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     threadgroup float* sums [[threadgroup(0)]]) {
  h += tok * DIM;
  d += tok * DIM;
  out += tok * DIM;
  float ss = 0;
  for (int i = tid; i < DIM; i += NORM_SGS * 32) {
    float v = h[i];
    if (ADD) {
      v += float(d[i]);
      h[i] = T(v);
      v = float(T(v));
    }
    ss += v * v;
  }
  sums[sg] = simd_sum(ss);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ss = 0;
  for (int i = 0; i < NORM_SGS; i++) ss += sums[i];
  const float inv = rsqrt(ss / DIM + EPS);
  for (int i = tid; i < DIM; i += NORM_SGS * 32)
    out[i] = T(float(h[i]) * inv * float(weight[i]));
}

kernel void swiglu(device const T* gate [[buffer(0)]],
                   device T* up [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
  float g = gate[i];
  up[i] = T(g / (1.0f + exp(-g)) * float(up[i]));
}

// ---------------------------------------------------------------- attention

constant constexpr int PER = HEAD_DIM / 32;  // head elements per simd lane

// One lane's share of a head vector after optional RMS norm and rotary embedding.
inline void head_vector(device const T* v, device const T* norm, device const float* inv_freq,
                        float pos, uint lane, thread float* out) {
  float inv = 1.0f;
#if QK_NORM
  float ss = 0;
  for (int i = 0; i < PER; i++) ss += float(v[lane * PER + i]) * float(v[lane * PER + i]);
  inv = rsqrt(simd_sum(ss) / HEAD_DIM + EPS);
#endif
  for (int i = 0; i < PER; i++) {
    const int e = lane * PER + i, half_dim = HEAD_DIM / 2;
    const bool low = e < half_dim;
    const int o = low ? e + half_dim : e - half_dim;
    float a = float(v[e]) * inv, b = float(v[o]) * inv;
#if QK_NORM
    a *= float(norm[e]);
    b *= float(norm[o]);
#endif
    float cs, sn = sincos(pos * inv_freq[low ? e : o], cs);
    out[i] = low ? a * cs - b * sn : a * cs + b * sn;
  }
}

// KV storage is [block][kv_head][BLOCK][HEAD_DIM].
inline ulong kv_offset(device const int* table, int pos, int head) {
  return ((ulong(table[pos / BLOCK]) * KV_HEADS + head) * BLOCK + pos % BLOCK) * HEAD_DIM;
}

kernel void kv_write(device const T* k [[buffer(0)]],
                     device const T* v [[buffer(1)]],
                     device const T* norm [[buffer(2)]],
                     device const float* inv_freq [[buffer(3)]],
                     device const int* pos [[buffer(4)]],
                     device const int* seq [[buffer(5)]],
                     device const int* tables [[buffer(6)]],
                     device T* kc [[buffer(7)]],
                     device T* vc [[buffer(8)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
  const int src = (tg.y * KV_HEADS + tg.x) * HEAD_DIM;
  const int p = pos[tg.y];
  const ulong dst = kv_offset(tables + seq[tg.y] * MAX_BLOCKS, p, tg.x) + lane * PER;
  float r[PER];
  head_vector(k + src, norm, inv_freq, float(p), lane, r);
  for (int i = 0; i < PER; i++) {
    kc[dst + i] = T(r[i]);
    vc[dst + i] = v[src + lane * PER + i];
  }
}

// Normalizes, rotates and scales the queries once, for either kernel below.
kernel void rotate(device const T* q [[buffer(0)]],
                   device const T* norm [[buffer(1)]],
                   device const float* inv_freq [[buffer(2)]],
                   device const int* pos [[buffer(3)]],
                   device T* out [[buffer(4)]],
                   uint2 tg [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
  const int src = (tg.y * HEADS + tg.x) * HEAD_DIM;
  float r[PER];
  head_vector(q + src, norm, inv_freq, float(pos[tg.y]), lane, r);
  for (int i = 0; i < PER; i++) out[src + lane * PER + i] = T(r[i] * rsqrt(float(HEAD_DIM)));
}

// Attention for single tokens. SHARE query heads that read the same KV head make
// one threadgroup, so each key and value is read once for all of them. Simdgroup
// i of n takes every n-th key and keeps a running softmax per query, and the
// partial results are merged at the end. A token attends to positions 0..pos of
// its own sequence, so no mask is needed.
kernel void attention(device const T* q [[buffer(0)]],
                      device const int* tokens [[buffer(1)]],
                      device const int* pos [[buffer(2)]],
                      device const int* seq [[buffer(3)]],
                      device const int* tables [[buffer(4)]],
                      device const T* kc [[buffer(5)]],
                      device const T* vc [[buffer(6)]],
                      device T* out [[buffer(7)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint sgs [[simdgroups_per_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      threadgroup float* outs [[threadgroup(0)]],
                      threadgroup float2* stats [[threadgroup(1)]]) {
  const int tok = tokens[tg.y];
  const int src = (tok * HEADS + tg.x * SHARE) * HEAD_DIM;
  const int kv_head = tg.x * SHARE / (HEADS / KV_HEADS);
  const int p = pos[tok];
  device const int* table = tables + seq[tok] * MAX_BLOCKS;
  float qv[SHARE][PER], acc[SHARE][PER], best[SHARE], total[SHARE];
  for (int r = 0; r < SHARE; r++) {
    best[r] = LOWEST;
    total[r] = 0;
    for (int i = 0; i < PER; i++) {
      qv[r][i] = q[src + r * HEAD_DIM + lane * PER + i];
      acc[r][i] = 0;
    }
  }
  for (int j = sg; j <= p; j += sgs) {
    const ulong at = kv_offset(table, j, kv_head) + lane * PER;
    float k[PER], v[PER];
    for (int i = 0; i < PER; i++) {
      k[i] = kc[at + i];
      v[i] = vc[at + i];
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < SHARE; r++) {
      float s = 0;
      for (int i = 0; i < PER; i++) s += qv[r][i] * k[i];
      s = simd_sum(s);
      const float top = max(best[r], s);
      const float keep = exp(best[r] - top), add = exp(s - top);
      best[r] = top;
      total[r] = total[r] * keep + add;
      for (int i = 0; i < PER; i++) acc[r][i] = acc[r][i] * keep + add * v[i];
    }
  }
  for (int r = 0; r < SHARE; r++) {
    for (int i = 0; i < PER; i++) outs[(sg * SHARE + r) * HEAD_DIM + lane * PER + i] = acc[r][i];
    if (lane == 0) stats[sg * SHARE + r] = float2(best[r], total[r]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int e = tid; e < SHARE * HEAD_DIM; e += sgs * 32) {
    const int r = e / HEAD_DIM;
    float top = LOWEST;
    for (uint s = 0; s < sgs; s++) top = max(top, stats[s * SHARE + r].x);
    float sum = 0, v = 0;
    for (uint s = 0; s < sgs; s++) {
      const float f = exp(stats[s * SHARE + r].x - top);
      sum += f * stats[s * SHARE + r].y;
      v += f * outs[s * SHARE * HEAD_DIM + e];
    }
    out[src + e] = T(v / sum);
  }
}

#if TENSOR
// Attention for a run of up to 32 consecutive tokens of one sequence, on the neural
// accelerators. A threadgroup is one head and two simdgroups of 16 tokens. For each
// KV block, scores = Q x K^T, softmax weights in registers, then acc += weights x V.
//
// Weights are relative to a reference score per token, the largest of the first
// block. Rescaling what is already summed is slow, so the reference moves only when
// a later score passes it by MARGIN, which keeps exp() well within half's range.
constant constexpr float MARGIN = 8;
kernel void prompt_attention(device T* q [[buffer(0)]],
                             device const int2* runs [[buffer(1)]],  // first token, count
                             device const int* pos [[buffer(2)]],
                             device const int* seq [[buffer(3)]],
                             device const int* tables [[buffer(4)]],
                             device T* kc [[buffer(5)]],
                             device T* vc [[buffer(6)]],
                             device T* out [[buffer(7)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             threadgroup float* row_shared [[threadgroup(0)]],
                             threadgroup T* weight_shared [[threadgroup(1)]]) {
  using namespace mpp::tensor_ops;
  constexpr int ROWS = 16, STRIDE = HEADS * HEAD_DIM;
  const int tok = runs[tg.y].x + sg * ROWS;
  const int count = min(runs[tg.y].y - int(sg) * ROWS, ROWS);
  if (count <= 0) return;
  const int src = (tok * HEADS + tg.x) * HEAD_DIM;
  const int kv_head = tg.x / (HEADS / KV_HEADS);
  const int p0 = pos[tok];
  const int blocks = (p0 + count - 1) / BLOCK + 1;
  const int open = (p0 + 1) / BLOCK;  // blocks before this one are visible to every row
  device const int* table = tables + seq[tok] * MAX_BLOCKS;
  threadgroup float* rows = row_shared + sg * ROWS;
  threadgroup T* spill = weight_shared + sg * ROWS * BLOCK;

  using Q = tensor<device T, extents<int, HEAD_DIM, ROWS>, tensor_inline>;
  using KV = tensor<device T, extents<int, HEAD_DIM, BLOCK>, tensor_inline>;
  using W = tensor<threadgroup T, extents<int, BLOCK, ROWS>, tensor_inline>;
  constexpr auto score_shape = matmul2d_descriptor(ROWS, BLOCK, HEAD_DIM, false, true);
  constexpr auto value_shape =
      matmul2d_descriptor(ROWS, HEAD_DIM, BLOCK, false, false, false,
                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<score_shape, execution_simdgroup> score;
  matmul2d<value_shape, execution_simdgroup> mix;
  auto acc = mix.template get_destination_cooperative_tensor<W, KV, float>();
  auto s = score.template get_destination_cooperative_tensor<Q, KV, float>();
  auto total = s;
  auto weights = score.template get_destination_cooperative_tensor<Q, KV, T>();
  auto ref = score.template get_row_reduction_destination_cooperative_tensor<Q, KV, float>();
#pragma clang loop unroll(full)
  for (ushort i = 0; i < acc.get_capacity(); i++) acc[i] = 0;
#pragma clang loop unroll(full)
  for (ushort i = 0; i < total.get_capacity(); i++) total[i] = 0;
  // Whether the weights can go straight from one product to the next in registers.
  const bool direct = mix.template is_compatible_as_left_input<T, T, float>(weights);

  // Queries are padded, so rows past the run are safe to read. They are not stored.
  Q qs(q + src, extents<int, HEAD_DIM, ROWS>(), array<int, 2>{1, STRIDE});
  for (int b = 0; b < blocks; b++) {
    const ulong at = (ulong(table[b]) * KV_HEADS + kv_head) * BLOCK * HEAD_DIM;
    KV ks(kc + at, extents<int, HEAD_DIM, BLOCK>(), array<int, 2>{1, HEAD_DIM});
    KV vs(vc + at, extents<int, HEAD_DIM, BLOCK>(), array<int, 2>{1, HEAD_DIM});
    score.run(qs, ks, s);
    if (b >= open) {
#pragma clang loop unroll(full)
      for (ushort i = 0; i < s.get_capacity(); i++) {
        auto at = s.get_multidimensional_index(i);
        if (b * BLOCK + at[0] > p0 + at[1]) s[i] = LOWEST;
      }
    }
    if (b == 0) {
      reduce_rows(s, ref, reduction_operation::max, LOWEST);
    } else {
      float over = LOWEST;
#pragma clang loop unroll(full)
      for (auto it = s.begin(); it != s.end(); it++) over = max(over, *it - *ref.map_iterator(it));
      if (simd_any(over > MARGIN)) {
        auto top = ref;
        reduce_rows(s, top, reduction_operation::max, LOWEST);
#pragma clang loop unroll(full)
        for (ushort i = 0; i < top.get_capacity(); i++) {
          if (!top.is_valid_element(i)) continue;
          top[i] = max(top[i], ref[i]);
          rows[top.get_multidimensional_index(i)[0]] = exp(ref[i] - top[i]);
        }
        ref = top;
        simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (ushort i = 0; i < acc.get_capacity(); i++)
          acc[i] *= rows[acc.get_multidimensional_index(i)[1]];
#pragma clang loop unroll(full)
        for (ushort i = 0; i < total.get_capacity(); i++)
          total[i] *= rows[total.get_multidimensional_index(i)[1]];
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
#pragma clang loop unroll(full)
    for (auto it = s.begin(); it != s.end(); it++) *it = exp(*it - *ref.map_iterator(it));
#pragma clang loop unroll(full)
    for (ushort i = 0; i < s.get_capacity(); i++) {
      weights[i] = T(s[i]);
      total[i] += float(weights[i]);
    }
    if (direct) {
      auto left = mix.template get_left_input_cooperative_tensor<T, T, float>(weights);
      mix.run(left, vs, acc);
    } else {
      W left(spill, extents<int, BLOCK, ROWS>(), array<int, 2>{1, BLOCK});
      weights.store(left);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      mix.run(left, vs, acc);
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  auto sum = ref;
  reduce_rows(total, sum, reduction_operation::sum, 0.0f);
  for (ushort i = 0; i < sum.get_capacity(); i++)
    if (sum.is_valid_element(i)) rows[sum.get_multidimensional_index(i)[0]] = 1.0f / sum[i];
  simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
  for (ushort i = 0; i < acc.get_capacity(); i++) {
    auto at = acc.get_multidimensional_index(i);
    if (at[1] < count) out[src + at[1] * STRIDE + at[0]] = T(acc[i] * rows[at[1]]);
  }
}
#endif

// ---------------------------------------------------------------- output

kernel void gather(device const T* x [[buffer(0)]],
                   device const int* rows [[buffer(1)]],
                   device T* out [[buffer(2)]],
                   uint2 p [[thread_position_in_grid]]) {
  out[p.y * DIM + p.x] = x[rows[p.y] * DIM + p.x];
}

inline uint hash(uint x) {
  x ^= x >> 16; x *= 0x7feb352dU;
  x ^= x >> 15; x *= 0x846ca68bU;
  return x ^ (x >> 16);
}

struct Sample { float temperature; uint seed; };

// Greedy when temperature is 0. Otherwise the Gumbel-max trick: the argmax of
// logits / temperature + Gumbel noise is an exact draw from the softmax.
kernel void sample(device const T* logits [[buffer(0)]],
                   device const Sample* params [[buffer(1)]],
                   device int* out [[buffer(2)]],
                   uint row [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]],
                   uint threads [[threads_per_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]],
                   uint sgs [[simdgroups_per_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]],
                   threadgroup float* bv [[threadgroup(0)]],
                   threadgroup int* bi [[threadgroup(1)]]) {
  logits += ulong(row) * VOCAB;
  const Sample s = params[row];
  float best = LOWEST;
  int index = VOCAB;
  for (int i = tid; i < VOCAB; i += threads) {
    float v = logits[i];
    if (s.temperature > 0) {
      // 23 bits, so that adding a half is exact and u stays below 1. The fast log
      // is too coarse near 1, where the largest noise comes from.
      float u = (float(hash(hash(s.seed) + uint(i)) >> 9) + 0.5f) * 0x1p-23f;
      v = v / s.temperature - precise::log(-precise::log(u));
    }
    if (v > best) { best = v; index = i; }
  }
  const float top = simd_max(best);
  const int at = simd_min(best == top ? index : VOCAB);
  if (lane == 0) { bv[sg] = top; bi[sg] = at; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    for (uint i = 1; i < sgs; i++)
      if (bv[i] > bv[0] || (bv[i] == bv[0] && bi[i] < bi[0])) { bv[0] = bv[i]; bi[0] = bi[i]; }
    out[row] = bi[0] < VOCAB ? bi[0] : 0;
  }
}
