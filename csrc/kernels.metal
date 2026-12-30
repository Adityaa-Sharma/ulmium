// Metal kernels for ulmium.
//
// This file is compiled at model load, after a prelude (ulm_create) that fixes the
// model's shapes and types, so the compiler sees every size below as a constant:
//   T        activation, KV and scale type (half or bfloat, as in the checkpoint)
//   BITS     weight bits (4 or 8)
//   GROUP    weights per quantization group
//   DIM, HEADS, VOCAB, QK_NORM, EPS
//   KV_HEADS, HEAD_DIM  of the layers that this library is for
//   WINDOW   tokens that a token attends to, itself included, or 0 for all before it
//   ROTARY   head elements that are rotated by position, from the first one on
//   GATED    whether attention's results are multiplied by a gate, which comes with the query
//   DELTA_KEYS, DELTA_VALUES  heads of linear attention, or 0 for models without it
//   EXPERTS, CHOSEN  experts per layer and per token, or 0 for models without them
//   GEMMA    3 or 4 for these generations of Gemma, whose layers have more norms, or 0
//   SCORE_SCALE  what attention scores are multiplied by
//   SOFTCAP  limit of the logits, which come close to it but do not pass it, or 0
//   SHARE    query heads per attention threadgroup, which read one KV head
//   SPLIT    simdgroups that share the head elements of a query in prompt_attention
//   ATTENTION_ONLY  for the layers of a model whose attention differs from the others'
//   SOURCES  layers whose results a trained guesser reads, or 0 without one
//   STREAMS  vectors of DIM that a token has between the layers, 1 in most models
//   LOW, DOWN  what a mixer of streams squeezes them to, and that with its shares and padding
//   LOOK_TABLES, LOOK_WIDTH, LOOK_STEP  tables that a layer looks the last tokens up in, or 0,
//            the size of their rows, and how far apart the tokens of its convolution are
//   INDEX_HEADS, INDEX_MOST  query heads that choose what attention reads, or 0, and how many
//            groups of tokens they choose
//   LAYERS, LAYER_INPUT  the number of layers, and of the numbers that a token brings along for
//            each of them, or 0
//   GPT_OSS  whether it is gpt-oss: with biases everywhere, attention sinks and a clamped SwiGLU
//   MXFP4    whether this library is for its experts, whose weights are tiny floats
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

inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// Whether the code in the middle always stands for 0, so that a matrix has no biases.
constant bool SYMMETRIC [[function_constant(9)]];
// The bias of a group of weights.
constant constexpr float MIDDLE = 1 << (BITS - 1);
constant int PER_SCALE = SYMMETRIC ? 1 : 2;  // numbers for a group in int8_table
template <typename At>
inline float bias_at(device const T* scales, device const T* biases, At i) {
  return SYMMETRIC ? -MIDDLE * float(scales[i]) : float(biases[i]);
}

// What a norm multiplies by. Gemma 3 stores how far that is from 1.
inline float gain(T weight) { return GEMMA == 3 ? 1.0f + float(weight) : float(weight); }

#if TENSOR
constant constexpr auto ADD_UP = mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate;

// Some kernels fill the accelerators' registers themselves. A lane holds four neighbouring
// columns from every eighth row, and then the same from the next 16 columns. Apple does
// not document that order, so in_order compares it when a model loads.
inline uint lane_row(uint lane) { return ((lane >> 1) & 3) | ((lane >> 2) & 4); }
inline uint lane_col(uint lane) { return (lane & 1) | ((lane >> 2) & 2); }  // j / 4
template <typename Tensor>
inline bool in_order(thread const Tensor& t, uint rows, uint cols, uint lane) {
  bool ok = t.get_capacity() == rows * cols / 32;
  for (ushort i = 0; ok && i < t.get_capacity(); i++) {
    const auto at = t.get_multidimensional_index(i);
    ok = uint(at[0]) == lane_col(lane) * 4 + i % 4 + i / (rows / 2) * 16 &&
         uint(at[1]) == lane_row(lane) + i / 4 % (rows / 8) * 8;
  }
  return ok;
}
#endif

#if !ATTENTION_ONLY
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
  float v = float(scales[g]) * float(unpack(row, p.x)) + bias_at(scales, biases, g);
#if GEMMA
  v *= float(T(sqrt(float(DIM))));  // rounded like this in training too
#endif
#pragma clang loop unroll(full)
  for (int s = 0; s < STREAMS; s++) h[(p.y * STREAMS + s) * DIM + p.x] = T(v);
}

// The activation function of the MLPs' gates.
template <typename V>
inline V activate(V x) {
#if GEMMA
  // GELU with tanh, where (1 + tanh(y)) / 2 = 1 / (1 + exp(-2 * y)). exp must stay finite.
  return x / (1.0f + exp(min(-1.5957691f * (x + 0.044715f * x * x * x), V(80.0f))));
#else
  return x / (1.0f + exp(-x));
#endif
}

#if LAYER_INPUT
// In the smallest Gemma 4 models, a token brings along LAYER_INPUT numbers for every layer. They
// come from a table like the embedding, and from the embedding itself times a matrix, whose
// result is in `inputs` already and gets a norm per layer:
//   inputs = (table * sqrt(LAYER_INPUT) + rms_norm(inputs / sqrt(DIM)) * weight) / sqrt(2)
// A threadgroup is one simdgroup, and makes them for one token and layer.
kernel void make_layer_inputs(device const uchar* w [[buffer(0)]],
                              device const T* scales [[buffer(1)]],
                              device const T* biases [[buffer(2)]],
                              device const int* tokens [[buffer(3)]],
                              device const int* previous [[buffer(4)]],
                              device T* inputs [[buffer(5)]],
                              device const T* weight [[buffer(6)]],
                              uint2 at [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
  constexpr int ROW = LAYERS * LAYER_INPUT;
  int id = tokens[at.y];
  if (id < 0) id = previous[-1 - id];
  const ulong g = ulong(id) * (ROW / GROUP);
  device const uchar* row = w + ulong(id) * (ROW * BITS / 8);
  const int first = at.x * LAYER_INPUT;
  inputs += at.y * ROW + first;
  float ss = 0;
  for (int i = tid; i < LAYER_INPUT; i += 32) ss += float(inputs[i]) * float(inputs[i]);
  // The factor 1 / sqrt(DIM) only matters next to EPS.
  const float inv = rsqrt(simd_sum(ss) / LAYER_INPUT + EPS * DIM);
  for (int i = tid; i < LAYER_INPUT; i += 32) {
    const int k = first + i;
    const float own = float(scales[g + k / GROUP]) * float(unpack(row, k)) +
                      bias_at(scales, biases, g + k / GROUP);
    inputs[i] = T((own * sqrt(float(LAYER_INPUT)) + float(inputs[i]) * inv * float(weight[i])) *
                  M_SQRT1_2_F);
  }
}

// Multiplies a layer's inputs, which start at `inputs` for the first token, by their gates.
kernel void gate_layer_input(device T* gate [[buffer(0)]],
                             device const T* inputs [[buffer(1)]],
                             uint2 p [[thread_position_in_grid]]) {
  device T& v = gate[p.y * LAYER_INPUT + p.x];
  v = T(activate(float(v)) * float(inputs[p.y * LAYERS * LAYER_INPUT + p.x]));
}
#endif

// ---------------------------------------------------------------- linear

// Quantized products for a few tokens, where the cost is reading the weights. A simdgroup
// makes OUTS outputs for TOKENS tokens and reads every weight once. Few outputs keep its
// reads close together, and few values in registers.
struct InOrder {  // the tokens' inputs follow each other
  device const T* x;
  device const T* row(int t) const { return x + t * IN; }
};
struct Separate {  // scales and biases as in the checkpoint
  device const T *scales, *biases;
  float2 group(int o, int g) const {
    const int i = o * (IN / GROUP) + g;
    return float2(scales[i], bias_at(scales, biases, i));
  }
};
#if MXFP4
// Weights of 4 bits: a sign, two bits of exponent and one of mantissa, which make 0, 0.5, 1, 1.5,
// 2, 3, 4 and 6. At the top of a half, the same bits are 2^14 times smaller. Each group has a
// power of two as its scale, and no bias.
inline float4 tiny_floats(ushort4 codes) {
  return float4(as_type<half4>(ushort4((codes & 7) << 9 | (codes & 8) << 12)));
}
inline float tiny_scale(uchar exponent) { return as_type<float>((uint(exponent) + 14) << 23); }
#endif

// Adds one lane's share to acc. w starts at the first of the outputs. Without safe math, the
// compiler would add in another order for other numbers of tokens and outputs, and what a token
// gives would depend on the size of its step.
template <int TOKENS, int OUTS, typename Inputs, typename Scales>
inline void add_products(device const uchar* w, Scales scales, Inputs inputs, uint lane,
                         thread float (&acc)[TOKENS][OUTS]) {
#pragma METAL fp math_mode(safe)
  constexpr int QUADS = 16 / BITS;  // a lane reads 8 bytes of weights at a time
  constexpr int PER = QUADS * 4;
  const int row_bytes = IN * BITS / 8;
  for (int j = lane * PER; j < IN; j += 32 * PER) {
    ushort4 packed[OUTS];
#pragma clang loop unroll(full)
    for (int o = 0; o < OUTS; o++)
      packed[o] = *(device const packed_ushort4*)(w + o * row_bytes + j * BITS / 8);
    float part[TOKENS][OUTS] = {}, sum[TOKENS] = {};
#pragma clang loop unroll(full)
    for (int i = 0; i < QUADS; i++) {
      float4 v[TOKENS];
#pragma clang loop unroll(full)
      for (int t = 0; t < TOKENS; t++) {
        v[t] = float4(*(device const packed_vec<T, 4>*)(inputs.row(t) + j + i * 4));
        sum[t] += dot(v[t], 1.0f);
      }
#pragma clang loop unroll(full)
      for (int o = 0; o < OUTS; o++) {
#if MXFP4
        const float4 q = tiny_floats(ushort4(packed[o][i]) >> ushort4(0, 4, 8, 12));
#elif BITS == 4
        const float4 q = float4(half4((ushort4(packed[o][i]) >> ushort4(0, 4, 8, 12)) & 15));
#else
        const ushort2 two = i == 0 ? packed[o].xy : packed[o].zw;
        const float4 q = float4(half4(as_type<uchar4>(two)));
#endif
#pragma clang loop unroll(full)
        for (int t = 0; t < TOKENS; t++) part[t][o] += dot(v[t], q);
      }
    }
#pragma clang loop unroll(full)
    for (int o = 0; o < OUTS; o++) {
      const float2 scale = scales.group(o, j / GROUP);  // and the bias
#pragma clang loop unroll(full)
      for (int t = 0; t < TOKENS; t++)
#if MXFP4
        acc[t][o] += scale.x * part[t][o];
#else
        acc[t][o] += scale.x * part[t][o] + scale.y * sum[t];
#endif
    }
  }
}

#if BITS == 4 && GROUP == 64
// A step of up to 8 tokens must give each of them exactly what a step of its own does, or else
// guesses could change an answer. Sums of rounded numbers depend on their order, and that of the
// accelerators is not known. So these steps add up integers, which are always exact:
//   x = k * step,  with a power of two per token and group, so that |k| < 2^14
//   y = sum over g of ((k_g . (q_g - 8)) * scale_g + sum(k_g) * (bias_g + 8 * scale_g)) * step_g
// Numbers of x lose no bits if they are at least an eighth of the largest of their group. The
// sums of a group fit in the 24 bits of a float. Only the sum over the groups rounds, and all
// kernels make it in the same order: SUMS sums with every 24th group each, then each eight of them
// in pairs, and then the results one after the other.
constant constexpr int SUMS = 24;

struct Step {
  float up, step;
};
// largest has the bits of the group's largest |x|. NaN and infinity make every output NaN.
inline Step step_for(uint largest) {
  const uint exponent = max(largest >> 23, 27u);
  return {as_type<float>((267u - exponent) << 23),
          as_type<float>(exponent == 255 ? 0x7fc00000u : (exponent - 13) << 23)};
}

inline uint largest_of(float4 v) {
  const uint4 bits = as_type<uint4>(v) & 0x7fffffffu;
  return max(max(bits.x, bits.y), max(bits.z, bits.w));
}

// Adds a group to a sum. sum and step are those of the group's k.
template <typename V>
inline V add_group(V acc, V product, float sum, V scale, V bias, float step) {
#pragma METAL fp math_mode(safe)
  return acc + fma(scale, product, fma(V(8.0f), scale, bias) * sum) * step;
}

#endif

// Steps of a few tokens. A threadgroup is 2 simdgroups for the same TOKENS tokens.
template <int TOKENS, int OUTS>
kernel void qmv(device const uchar* w [[buffer(0)]],
                device const T* scales [[buffer(1)]],
                device const T* biases [[buffer(2)]],
                device const T* x [[buffer(3)]],
                device T* y [[buffer(4)]],
                uint2 tg [[threadgroup_position_in_grid]],
                uint sg [[simdgroup_index_in_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]) {
#pragma METAL fp math_mode(safe)
  const int out0 = (tg.x * 2 + sg) * OUTS;
  const ulong first = ulong(out0) * (IN / GROUP);
  float acc[TOKENS][OUTS] = {};
  add_products(w + ulong(out0) * (IN * BITS / 8), Separate{scales + first, biases + first},
               InOrder{x + tg.y * TOKENS * IN}, lane, acc);
  y += tg.y * TOKENS * OUT + out0;
#pragma clang loop unroll(full)
  for (int t = 0; t < TOKENS; t++)
#pragma clang loop unroll(full)
    for (int o = 0; o < OUTS; o++) y[t * OUT + o] = T(simd_sum(acc[t][o]));
}
template [[host_name("qmv1")]] kernel decltype(qmv<1, 1>) qmv<1, 1>;
template [[host_name("qmv2")]] kernel decltype(qmv<1, 4>) qmv<1, 4>;
template [[host_name("qmv3")]] kernel decltype(qmv<3, 2>) qmv<3, 2>;
template [[host_name("qmv4")]] kernel decltype(qmv<4, 2>) qmv<4, 2>;
template [[host_name("qmv5")]] kernel decltype(qmv<5, 4>) qmv<5, 4>;
template [[host_name("qmv6")]] kernel decltype(qmv<6, 4>) qmv<6, 4>;

#if BITS == 4 && GROUP == 64
// The same with integers. Four lanes share a group. They take turns at SUMS / 8 of the sums.
template <int TOKENS, int OUTS>
kernel void qmv_exact(device const uchar* w [[buffer(0)]],
                      device const T* scales [[buffer(1)]],
                      device const T* biases [[buffer(2)]],
                      device const T* x [[buffer(3)]],
                      device T* y [[buffer(4)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
#pragma METAL fp math_mode(safe)
  const int out0 = (tg.x * 2 + sg) * OUTS;
  w += ulong(out0) * (IN / 2);
  scales += ulong(out0) * (IN / GROUP);
  biases += ulong(out0) * (IN / GROUP);
  x += tg.y * TOKENS * IN;
  float acc[SUMS / 8][TOKENS][OUTS] = {};
  for (int first = lane * 16; first < IN; first += SUMS * GROUP) {
#pragma clang loop unroll(full)
    for (int s = 0; s < SUMS / 8; s++) {
      const int j = first + s * (8 * GROUP);
      if (j >= IN) continue;
      ushort4 packed[OUTS];
#pragma clang loop unroll(full)
      for (int o = 0; o < OUTS; o++)
        packed[o] = *(device const packed_ushort4*)(w + o * (IN / 2) + j / 2);
      float4 v[TOKENS][4];
      Step step[TOKENS];
#pragma clang loop unroll(full)
      for (int t = 0; t < TOKENS; t++) {
        uint largest = 0;
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; i++) {
          v[t][i] = float4(*(device const packed_vec<T, 4>*)(x + t * IN + j + i * 4));
          largest = max(largest, largest_of(v[t][i]));
        }
        step[t] = step_for(quad_max(largest));
      }
      float product[TOKENS][OUTS] = {}, sum[TOKENS] = {};
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; i++) {
#pragma clang loop unroll(full)
        for (int t = 0; t < TOKENS; t++) {
          v[t][i] = rint(v[t][i] * step[t].up);
          sum[t] += dot(v[t][i], 1.0f);
        }
#pragma clang loop unroll(full)
        for (int o = 0; o < OUTS; o++) {
          const float4 q =
              float4(half4((ushort4(packed[o][i]) >> ushort4(0, 4, 8, 12)) & 15) - 8.0h);
#pragma clang loop unroll(full)
          for (int t = 0; t < TOKENS; t++) product[t][o] += dot(v[t][i], q);
        }
      }
#pragma clang loop unroll(full)
      for (int t = 0; t < TOKENS; t++) {
        sum[t] = quad_sum(sum[t]);
#pragma clang loop unroll(full)
        for (int o = 0; o < OUTS; o++) {
          const int g = o * (IN / GROUP) + j / GROUP;
          const float scale = scales[g], bias = biases[g];
          acc[s][t][o] =
              add_group(acc[s][t][o], quad_sum(product[t][o]), sum[t], scale, bias, step[t].step);
        }
      }
    }
  }
  y += tg.y * TOKENS * OUT + out0;
#pragma clang loop unroll(full)
  for (int t = 0; t < TOKENS; t++)
#pragma clang loop unroll(full)
    for (int o = 0; o < OUTS; o++) {
      float total = 0;
#pragma clang loop unroll(full)
      for (int s = 0; s < SUMS / 8; s++) {
        float sum = acc[s][t][o];
#pragma clang loop unroll(full)
        for (ushort other = 4; other < 32; other *= 2) sum += simd_shuffle_xor(sum, other);
        total = s ? total + sum : sum;
      }
      y[t * OUT + o] = T(total);
    }
}
template [[host_name("qmv_exact1")]] kernel decltype(qmv_exact<1, 1>) qmv_exact<1, 1>;
template [[host_name("qmv_exact2")]] kernel decltype(qmv_exact<1, 4>) qmv_exact<1, 4>;
template [[host_name("qmv_exact3")]] kernel decltype(qmv_exact<3, 2>) qmv_exact<3, 2>;
template [[host_name("qmv_exact4")]] kernel decltype(qmv_exact<4, 2>) qmv_exact<4, 2>;
template [[host_name("qmv_exact5")]] kernel decltype(qmv_exact<5, 4>) qmv_exact<5, 4>;
template [[host_name("qmv_exact6")]] kernel decltype(qmv_exact<6, 4>) qmv_exact<6, 4>;
#endif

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
    const float s = sr[g], b = bias_at(sr, br, g);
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
                       device T* scales [[buffer(1)]],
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
    tensor b(SYMMETRIC ? scales : biases, dextents<int, 2>(groups, COLS),
             array<int, 2>{1, groups});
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
    if (SYMMETRIC)
#pragma clang loop unroll(full)
      for (ushort i = 0; i < acc.get_capacity(); i++) acc[i] *= -MIDDLE;
  } else {
#pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); i++) acc[i] = 0;
  }
  // Simdgroups take turns, so that together they read the weights in order.
  for (int g = part; g < groups; g += PARTS) {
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

#if BITS == 4 && GROUP == 64
// The tiles for steps of up to 16 tokens. Here the weights go into registers as
// q * scale + bias, so there are no sums to wait for and no scales to apply afterwards.
// PARTS simdgroups share one tile of ROWS tokens x 32 outputs, like in qmm_tensor.
using DirectProduct = mpp::tensor_ops::matmul2d<
    mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, true, false, ADD_UP),
    execution_simdgroup>;

kernel void direct_check(device uint* wrong [[buffer(0)]],
                         uint lane [[thread_index_in_simdgroup]]) {
  DirectProduct product;
  auto x = product.template get_left_input_cooperative_tensor<T, half, float>();
  auto w = product.template get_right_input_cooperative_tensor<T, half, float>();
  auto y = product.template get_destination_cooperative_tensor<decltype(x), decltype(w), float>();
  wrong[lane] = !(in_order(x, 16, 16, lane) && in_order(w, 32, 16, lane) &&
                  in_order(y, 16, 32, lane));
}

template <int ROWS>
kernel void qmm_direct(device const uchar* w [[buffer(0)]],
                       device const T* scales [[buffer(1)]],
                       device const T* biases [[buffer(2)]],
                       device const T* x [[buffer(3)]],
                       device T* y [[buffer(4)]],
                       uint tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],
                       threadgroup float4* shared [[threadgroup(0)]]) {
  const int groups = IN / GROUP, out0 = tg * 32;
  const int row = lane_row(lane), col = lane_col(lane);
  DirectProduct product;
  auto inputs = product.template get_left_input_cooperative_tensor<T, half, float>();
  auto weights = product.template get_right_input_cooperative_tensor<T, half, float>();
  auto acc = product.template get_destination_cooperative_tensor<decltype(inputs),
                                                                 decltype(weights), float>();
#pragma clang loop unroll(full)
  for (int i = 0; i < 8; i++) inputs[i] = 0;
#pragma clang loop unroll(full)
  for (int i = 0; i < 16; i++) acc[i] = 0;

  // A lane reads 16 neighbouring weights of every group, and uses four at a time. The
  // order inside a group is free, as long as x has the same.
  x += row * IN + col * 16;
  w += ulong(out0 + row) * (IN / 2) + col * 8;
  scales += ulong(out0 + row) * groups;
  biases += ulong(out0 + row) * groups;
  for (int g = sg; g < groups; g += PARTS) {
    uint2 packed[4];
    half scale[4], bias[4];
#pragma clang loop unroll(full)
    for (int o = 0; o < 4; o++) {
      packed[o] = *(device const packed_uint2*)(w + ulong(o * 8) * (IN / 2) + g * 32);
      scale[o] = half(scales[o * 8 * groups + g]);
      bias[o] = half(biases[o * 8 * groups + g]);
    }
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) {
#pragma clang loop unroll(full)
      for (int r = 0; r < ROWS / 8; r++) {
        const vec<T, 4> v = *(device const vec<T, 4>*)(x + r * 8 * IN + g * GROUP + i * 4);
#pragma clang loop unroll(full)
        for (int c = 0; c < 4; c++) inputs[r * 4 + c] = v[c];
      }
#pragma clang loop unroll(full)
      for (int o = 0; o < 4; o++) {
        const ushort bits = packed[o][i / 2] >> (i % 2 * 16);
        const half4 q = half4((ushort4(bits) >> ushort4(0, 4, 8, 12)) & 15);
        const half4 v = q * scale[o] + bias[o];
#pragma clang loop unroll(full)
        for (int c = 0; c < 4; c++) weights[o * 4 + c] = v[c];
      }
      product.run(inputs, weights, acc);
    }
  }

  threadgroup float4* mine = shared + sg * ROWS * 8;
#pragma clang loop unroll(full)
  for (int r = 0; r < ROWS / 8; r++)
#pragma clang loop unroll(full)
    for (int b = 0; b < 2; b++) {
      const int i = b * 8 + r * 4;
      mine[(row + r * 8) * 8 + b * 4 + col] = float4(acc[i], acc[i + 1], acc[i + 2], acc[i + 3]);
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int e = tid; e < ROWS * 8; e += PARTS * 32) {
    float4 sum = 0;
    for (int i = 0; i < PARTS; i++) sum += shared[i * ROWS * 8 + e];
    *(device vec<T, 4>*)(y + (e / 8) * OUT + out0 + e % 8 * 4) = vec<T, 4>(sum);
  }
}
template [[host_name("qmm_direct8")]] kernel decltype(qmm_direct<8>) qmm_direct<8>;
template [[host_name("qmm_direct16")]] kernel decltype(qmm_direct<16>) qmm_direct<16>;
#endif

#if BITS == 4 && (GROUP == 64 || GROUP == 32)
// The accelerators multiply two 8-bit integers about twice as fast as two 16-bit
// floats. So large steps round x to 8 bits, with one scale a per token and group:
//   x = a * c,  and with e = q - 8, which is a signed integer:
//   y = sum over g of (c_g . e_g) * a_g * scale_g + sum(x_g) * (bias_g + 8 * scale_g)
// The weights and the sums of x stay exact.
//
// A simdgroup multiplies 16 tokens by 64 outputs. Everything it reads is stored in the
// order its lanes hold it, so that each lane loads one piece of memory. In both x and y,
// a lane holds rows r and r + 8 of columns j, j + 16, j + 32 and j + 48, four each. With groups
// of 32 weights, x only has the first two of these.
inline uint lane_of(uint row, uint col) {
  return (col & 1) | ((row & 3) << 1) | ((col & 2) << 2) | ((row & 4) << 2);
}

using Int8X = tensor<device int8_t, extents<int, GROUP, 16>, tensor_inline>;
using Int8W = tensor<threadgroup int8_t, extents<int, GROUP, 64>, tensor_inline>;
using Int8Product = mpp::tensor_ops::matmul2d<
    mpp::tensor_ops::matmul2d_descriptor(16, 64, GROUP, false, true), execution_simdgroup>;

// Leaves a 1 in every lane whose registers hold something else than expected.
kernel void slot_check(device uint* wrong [[buffer(0)]],
                       uint lane [[thread_index_in_simdgroup]]) {
  Int8Product product;
  auto x = product.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
  auto y = product.template get_destination_cooperative_tensor<Int8X, Int8W, int>();
  wrong[lane] = !(in_order(x, 16, GROUP, lane) && in_order(y, 16, 64, lane));
}

// Of every 8 rounded values the even ones are stored first, as the low and high halves of
// the packed weights are split the same way. Returns the value stored at i.
inline uint even_first(uint i) { return (i & ~7u) | ((i & 3) << 1) | ((i >> 2) & 1); }

// Once at load: scale and shifted bias side by side, in the order the product reads them. The
// shifted bias of symmetric weights is 0, so there are only scales.
// The outputs of mlp_int8 are the next input, so they are made in the order above.
kernel void int8_table(device const T* scales [[buffer(0)]],
                       device const T* biases [[buffer(1)]],
                       device T* table [[buffer(2)]],
                       constant bool& mlp [[buffer(3)]],
                       uint2 p [[thread_position_in_grid]]) {
  const uint col = p.y % 64, out = p.y - col + (mlp ? even_first(col) : col);
  const ulong i = ulong(out) * (IN / GROUP) + p.x;
  table += (ulong(p.y / 64) * (IN / GROUP) + p.x) * 64 * PER_SCALE;
  table += ((col / 4 % 4) * 16 + (col / 16) * 4) * PER_SCALE + col % 4;
  table[0] = scales[i];
  if (!SYMMETRIC) table[4] = T(fma(8.0f, float(scales[i]), float(biases[i])));
}

// Rounds x, one thread per token and group. BY_TOKEN keeps the values of a token together,
// for experts, which each take other tokens.
template <bool BY_TOKEN>
kernel void round_input(device const T* x [[buffer(0)]],
                        device char* codes [[buffer(1)]],
                        device float* steps [[buffer(2)]],
                        uint2 p [[thread_position_in_grid]]) {
  x += p.y * IN + p.x * GROUP;
  // Fast math may ignore NaN and infinity, so they are found by their bits.
  const uint exponent = as_type<ushort>(T(INFINITY));
  float largest = 127 * FLT_MIN, sum = 0;
  bool finite = true;
  float4 values[GROUP / 4];
  for (int i = 0; i < GROUP / 4; i++) {
    const vec<T, 4> v(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]);
    const float4 f = values[i] = float4(v), m = abs(f);
    finite = finite && all((uint4(as_type<ushort4>(v)) & exponent) != exponent);
    largest = max(largest, max(max(m.x, m.y), max(m.z, m.w)));
    sum += f.x + f.y + f.z + f.w;
  }
  const uint row = p.y % 8, half_ = p.y / 8 % 2;
  const uint block = p.y / 16 * 16 * (IN / GROUP) + p.x * 16;  // 16 tokens of one group
  const uint group = p.y * (IN / GROUP) + p.x;
  steps += BY_TOKEN ? group * 2 : block * 2 + row * 4 + half_;
  steps[0] = finite ? precise::divide(largest, 127.0f) : as_type<float>(0x7fc00000u);
  steps[BY_TOKEN ? 1 : 2] = sum;
  codes += BY_TOKEN ? group * GROUP : block * GROUP + half_ * 4;
  const float up = precise::divide(127.0f, largest);
  for (uint i = 0; i < GROUP / 4; i++) {
    const float4 a = values[i & ~1u], b = values[i | 1];
    const float4 f = i & 1 ? float4(a.yw, b.yw) : float4(a.xz, b.xz);
    // Without the clamp, a product just above 127 could wrap around.
    *(device char4*)(codes + (BY_TOKEN ? i % 4 * (GROUP / 4) + i / 4 * 4
                                       : lane_of(row, i % 4) * (GROUP / 2) + i / 4 * 8)) =
        finite ? char4(clamp(rint(f * up), -127.0f, 127.0f)) : char4(1);
  }
}
template [[host_name("round_input")]] kernel decltype(round_input<false>) round_input<false>;
template [[host_name("round_tokens")]] kernel decltype(round_input<true>) round_input<true>;

// A threadgroup makes 64 tokens x 64 outputs: 4 simdgroups with 16 tokens each share
// the weights of one group, unpacked in threadgroup memory. Two such tiles take turns.
// While one is multiplied, the weights for the other are already on their way.
constant constexpr int TILE_STRIDE = 80;  // faster than rows without a gap

// Turns packed weights into signed bytes, half a group at a time.
using Packed32 = vec<uint, GROUP / 16>;
inline Packed32 half_group(device const uchar* w) {
  return *(device const packed_vec<uint, GROUP / 16>*)w;
}
inline void unpack(Packed32 packed, threadgroup int8_t* to) {
  // Subtracts 8 from every byte. The top bits keep the bytes from borrowing.
  constexpr uint top = 0x80808080u, low = 0x0f0f0f0fu;
  const Packed32 even = (((packed & low) | top) - 0x08080808u) ^ top;
  const Packed32 odd = ((((packed >> 4) & low) | top) - 0x08080808u) ^ top;
  threadgroup uint* o = (threadgroup uint*)to;
#pragma clang loop unroll(full)
  for (int k = 0; k < GROUP / 16; k++) {
    o[2 * k] = even[k];
    o[2 * k + 1] = odd[k];
  }
}

#if GROUP == 64
// The product of qmv for up to 8 tokens, on the accelerators. They multiply our packed weights
// only by unsigned bytes, so k + OFFSET = 256 * high + low, and the 16 rows of a tile are the high
// parts of 8 tokens and then the low ones. A lane holds the row of a token and that 8 further
// down, so it can put the products of k together again. A threadgroup makes 32 outputs, and each
// of its SUMS simdgroups one of the sums. Many simdgroups with few outputs read memory faster.
constant constexpr int OFFSET = 1 << 14;
using ExactX = tensor<device uint8_t, extents<int, GROUP, 16>, tensor_inline>;
using ExactW = tensor<device Packed, extents<int, GROUP, 32>, tensor_inline>;
using ExactProduct = mpp::tensor_ops::matmul2d<
    mpp::tensor_ops::matmul2d_descriptor(16, 32, GROUP, false, true), execution_simdgroup>;

// Leaves a 1 in every lane whose registers hold something else than expected.
kernel void exact_check(device uint* wrong [[buffer(0)]],
                        uint lane [[thread_index_in_simdgroup]]) {
  ExactProduct product;
  auto y = product.template get_destination_cooperative_tensor<ExactX, ExactW, int>();
  wrong[lane] = !in_order(y, 16, 32, lane);
}

// One thread per token and group.
kernel void round_exact(device const T* x [[buffer(0)]],
                        device uchar* codes [[buffer(1)]],
                        device float2* steps [[buffer(2)]],  // [token][group], step and sum
                        uint2 p [[thread_position_in_grid]]) {
  x += p.y * IN + p.x * GROUP;
  codes += p.y * IN + p.x * GROUP;
  float4 v[GROUP / 4];
  uint largest = 0;
  for (int i = 0; i < GROUP / 4; i++) {
    v[i] = float4(*(device const packed_vec<T, 4>*)(x + i * 4));
    largest = max(largest, largest_of(v[i]));
  }
  const Step step = step_for(largest);
  int sum = 0;
  for (int i = 0; i < GROUP / 4; i++) {
    const int4 k = int4(rint(v[i] * step.up));
    sum += k.x + k.y + k.z + k.w;
    *(device packed_uchar4*)(codes + i * 4) = uchar4((k + OFFSET) >> 8);
    *(device packed_uchar4*)(codes + 8 * IN + i * 4) = uchar4((k + OFFSET) & 255);
  }
  steps[p.y * (IN / GROUP) + p.x] = float2(step.step, sum);
}

// The sums of a group's weights for four neighbouring outputs. w points to those of the first.
// The 8 lanes that hold the same outputs each add up 8 weights of all of them.
inline int4 weight_sums(device const uchar* w, uint lane) {
  uint4 sums;
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; i++)
    sums[i] = *(device const uint*)(w + ulong(i) * (IN / 2) + lane_row(lane) * 4);
  sums = (sums & 0x0f0f0f0fu) + ((sums >> 4) & 0x0f0f0f0fu);
  sums = (sums * 0x01010101u) >> 24;
  sums += simd_shuffle_xor(sums, 2);  // these bits of a lane's number are its row
  sums += simd_shuffle_xor(sums, 4);
  sums += simd_shuffle_xor(sums, 16);
  return int4(sums);
}

kernel void qmm_exact(device uchar* w [[buffer(0)]],
                      device const T* scales [[buffer(1)]],
                      device const T* biases [[buffer(2)]],
                      device uint8_t* codes [[buffer(3)]],
                      device T* y [[buffer(4)]],
                      device const float2* steps [[buffer(5)]],
                      uint tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      threadgroup float4* shared [[threadgroup(0)]]) {
#pragma METAL fp math_mode(safe)
  const int groups = IN / GROUP;
  const ulong out0 = tg * 32;
  w += out0 * (IN / 2);
  scales += out0 * groups;
  biases += out0 * groups;
  steps += lane_row(lane) * groups;
  ExactProduct product;
  float4 acc[2] = {};
  for (int g = sg; g < groups; g += SUMS) {
    ExactX xg(codes + g * GROUP, extents<int, GROUP, 16>(), array<int, 2>{1, IN});
    ExactW wg(w + g * (GROUP / 2), extents<int, GROUP, 32>(), array<int, 2>{1, IN});
    auto part = product.template get_destination_cooperative_tensor<ExactX, ExactW, int>();
    product.run(xg, wg, part);
    const float2 step = steps[g];
#pragma clang loop unroll(full)
    for (int k = 0; k < 2; k++) {
      const uint col = lane_col(lane) * 4 + 16 * k;
      int4 sums = -OFFSET * weight_sums(w + ulong(col) * (IN / 2) + g * (GROUP / 2), lane);
      float4 scale, bias;
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; i++) {
        sums[i] += part[8 * k + i] * 256 + part[8 * k + 4 + i];
        scale[i] = scales[(col + i) * groups + g];
        bias[i] = biases[(col + i) * groups + g];
      }
      acc[k] = add_group(acc[k], float4(sums) - 8.0f * step.y, step.y, scale, bias, step.x);
    }
  }
#pragma clang loop unroll(full)
  for (int k = 0; k < 2; k++) shared[(sg * 32 + lane) * 2 + k] = acc[k];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid >= 64) return;
  float4 sums[SUMS];
#pragma clang loop unroll(full)
  for (int s = 0; s < SUMS; s++) sums[s] = shared[s * 64 + tid];
  float4 total = 0;
#pragma clang loop unroll(full)
  for (int s = 0; s < SUMS; s += 8) {
#pragma clang loop unroll(full)
    for (int n = 4; n > 0; n /= 2)
#pragma clang loop unroll(full)
      for (int i = 0; i < n; i++) sums[s + i] = sums[s + 2 * i] + sums[s + 2 * i + 1];
    total = s ? total + sums[s] : sums[s];
  }
  const uint from = tid / 2, col = lane_col(from) * 4 + tid % 2 * 16;
  *(device packed_vec<T, 4>*)(y + ulong(lane_row(from)) * OUT + out0 + col) =
      packed_vec<T, 4>(vec<T, 4>(total));
}

#endif

// Where a lane finds its two rows of rounded inputs, r and r + 8. load() gives GROUP / 4 bytes of
// each, four in turn, and step() their scales a, a and sums.
struct Neighbours {  // rows of the step, stored side by side
  device const char* codes;
  device const float* steps;
  void load(int g, thread uint4 (&c)[2]) const {
    device const packed_uint4* from = (device const packed_uint4*)(codes + g * 16 * GROUP);
    c[0] = from[0];
    if (GROUP == 64) c[1] = from[1];
  }
  float4 step(int g) const { return *(device const packed_float4*)(steps + g * 32); }
};
struct Picked {  // any two tokens, from round_tokens
  device const char* codes[2];
  device const float* steps[2];
  void load(int g, thread uint4 (&c)[2]) const {
#pragma clang loop unroll(full)
    for (int i = 0; i < GROUP / 32; i++) {
      const uint2 a = ((device const packed_uint2*)(codes[0] + g * GROUP))[i];
      const uint2 b = ((device const packed_uint2*)(codes[1] + g * GROUP))[i];
      c[i] = uint4(a.x, b.x, a.y, b.y);
    }
  }
  float4 step(int g) const {
    const float2 a = *(device const packed_float2*)(steps[0] + g * 2);
    const float2 b = *(device const packed_float2*)(steps[1] + g * 2);
    return float4(a.x, b.x, a.y, b.y);
  }
};

// Multiplies 16 tokens by 64 outputs and adds up the groups in acc, which holds the 32
// results of a lane. w points to the half this thread unpacks of every group. A
// simdgroup without tokens is not busy and only unpacks weights for the others.
template <typename Inputs>
inline void int8_product(device const uchar* w,
                         device const vec<T, 4>* table,
                         Inputs inputs,
                         bool busy,
                         threadgroup int8_t* tiles,
                         uint tid,
                         thread float4 (&acc)[8]) {
  const int groups = IN / GROUP;
  threadgroup int8_t* mine = tiles + tid / 2 * TILE_STRIDE + tid % 2 * (GROUP / 2);
  unpack(half_group(w), mine);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  Int8Product product;
  auto x = product.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
  for (int g = 0; g < groups; g++) {
    const bool more = g + 1 < groups;
    uint4 c[2];
    Packed32 packed;
    inputs.load(g, c);
    if (more) packed = half_group(w + (g + 1) * (GROUP / 2));
#pragma clang loop unroll(full)
    for (int k = 0; k < GROUP / 2; k++) x[k] = as_type<char4>(c[k / 16][k / 4 % 4])[k % 4];
    Int8W weights(tiles + (g & 1) * 64 * TILE_STRIDE, extents<int, GROUP, 64>(),
                  array<int, 2>{1, TILE_STRIDE});
    auto part = product.template get_destination_cooperative_tensor<Int8X, Int8W, int>();
    if (busy) product.run(x, weights, part);
    if (more) unpack(packed, mine + ((g + 1) & 1) * 64 * TILE_STRIDE);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!busy) continue;
    const float4 step = inputs.step(g);
#pragma clang loop unroll(full)
    for (int k = 0; k < 8; k++) {
      const float4 scale = float4(table[(g * 16 + k / 2) * PER_SCALE]);
      const float4 dot(part[4 * k], part[4 * k + 1], part[4 * k + 2], part[4 * k + 3]);
      acc[k] += dot * (scale * step[k % 2]);
      if (!SYMMETRIC) acc[k] += step[2 + k % 2] * float4(table[(g * 16 + k / 2) * PER_SCALE + 1]);
    }
  }
}

kernel void qmm_int8(device const uchar* w [[buffer(0)]],
                     device const vec<T, 4>* table [[buffer(1)]],
                     device const char* codes [[buffer(2)]],
                     device const float* steps [[buffer(3)]],
                     device T* y [[buffer(4)]],
                     constant uint2& strip [[buffer(5)]],
                     uint tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]],
                     threadgroup int8_t* tiles [[threadgroup(0)]]) {
  const int groups = IN / GROUP;
  const uint before = tg / (strip.x * strip.y), i = tg % (strip.x * strip.y);
  const ulong out0 = (before * strip.x + i % strip.x) * 64;
  const ulong tok0 = (i / strip.x) * 64 + sg * 16;
  float4 acc[8] = {};
  int8_product(w + (out0 + tid / 2) * (IN / 2) + tid % 2 * (GROUP / 4),
               table + (out0 / 64 * groups * 16 + lane_col(lane) * 4) * PER_SCALE,
               Neighbours{codes + tok0 * IN + lane * (GROUP / 2),
                          steps + tok0 * groups * 2 + lane_row(lane) * 4},
               true, tiles, tid, acc);
  y += tok0 * OUT + out0 + lane_row(lane) * OUT + lane_col(lane) * 4;
#pragma clang loop unroll(full)
  for (int k = 0; k < 8; k++)
    *(device vec<T, 4>*)(y + k % 2 * 8 * OUT + k / 2 * 16) = vec<T, 4>(acc[k]);
}

// The gate and up products, SwiGLU, and rounding for the down product, all at once. The
// values in between never reach memory. 64 outputs are NEXT groups of the next input, and a
// lane holds them where that product wants them. out0 counts the outputs of all experts.
constant constexpr int NEXT = 64 / GROUP;
template <typename Inputs>
inline void make_inner(device const uchar* gate,
                       device const vec<T, 4>* gate_table,
                       device const uchar* up,
                       device const vec<T, 4>* up_table,
                       ulong out0,
                       Inputs inputs,
                       bool busy,
                       device char* next_codes,
                       device float* next_steps,
                       threadgroup int8_t* tiles,
                       uint tid,
                       uint lane) {
  const ulong w = (out0 + even_first(tid / 2)) * (IN / 2) + tid % 2 * (GROUP / 4);
  const ulong t = (out0 / 64 * (IN / GROUP) * 16 + lane_col(lane) * 4) * PER_SCALE;
  // One after the other: both at once need more registers than there are.
  float4 g[8] = {}, u[8] = {};
  int8_product(gate + w, gate_table + t, inputs, busy, tiles, tid, g);
  int8_product(up + w, up_table + t, inputs, busy, tiles, tid, u);
  if (!busy) return;

  const uint exponent = as_type<ushort>(T(INFINITY));
  float2 largest[NEXT], sum[NEXT] = {};
  bool2 bad[NEXT] = {};
#pragma clang loop unroll(full)
  for (int i = 0; i < NEXT; i++) largest[i] = 127 * FLT_MIN;
#pragma clang loop unroll(full)
  for (int k = 0; k < 8; k++) {
    const vec<T, 4> v = vec<T, 4>(activate(g[k]) * u[k]);
    const float4 f = u[k] = float4(v), m = abs(f);
    const int i = k * NEXT / 8, r = k % 2;
    bad[i][r] = bad[i][r] || any((uint4(as_type<ushort4>(v)) & exponent) == exponent);
    largest[i][r] = max(largest[i][r], max(max(m.x, m.y), max(m.z, m.w)));
    sum[i][r] += f.x + f.y + f.z + f.w;
  }
#pragma clang loop unroll(full)
  for (int i = 0; i < NEXT; i++) {
    // Four lanes share a row: those whose numbers differ in bits 0 and 3.
    uint2 wrong = uint2(bad[i]);
#pragma clang loop unroll(full)
    for (ushort other = 1; other <= 8; other += 7) {
      wrong |= simd_shuffle_xor(wrong, other);
      largest[i] = max(largest[i], simd_shuffle_xor(largest[i], other));
      sum[i] += simd_shuffle_xor(sum[i], other);
    }
    if (lane_col(lane) == 0) {
      const float2 a = precise::divide(largest[i], 127.0f);
      *(device packed_float4*)(next_steps + i * 32 + lane_row(lane) * 4) =
          float4(select(a, float2(as_type<float>(0x7fc00000u)), wrong != 0), sum[i]);
    }
    const float2 scale = precise::divide(127.0f, largest[i]);
    constexpr int QUADS = 8 / NEXT;  // of a lane in this group
    device packed_uint4* to =
        (device packed_uint4*)(next_codes + i * 16 * GROUP + lane * (GROUP / 2));
#pragma clang loop unroll(full)
    for (int q = 0; q < QUADS; q += 4) {
      uint4 rounded;
#pragma clang loop unroll(full)
      for (int k = 0; k < 4; k++)
        rounded[k] = as_type<uint>(
            wrong[k % 2] ? char4(1)
                         : char4(clamp(rint(u[i * QUADS + q + k] * scale[k % 2]), -127.0f, 127.0f)));
      to[q / 4] = rounded;
    }
  }
}

kernel void mlp_int8(device const uchar* gate [[buffer(0)]],
                     device const vec<T, 4>* gate_table [[buffer(1)]],
                     device const char* codes [[buffer(2)]],
                     device const float* steps [[buffer(3)]],
                     device char* next_codes [[buffer(4)]],
                     constant uint2& strip [[buffer(5)]],
                     device float* next_steps [[buffer(6)]],
                     device const uchar* up [[buffer(7)]],
                     device const vec<T, 4>* up_table [[buffer(8)]],
                     uint tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]],
                     threadgroup int8_t* tiles [[threadgroup(0)]]) {
  const uint before = tg / (strip.x * strip.y), i = tg % (strip.x * strip.y);
  const ulong out0 = (before * strip.x + i % strip.x) * 64;
  const ulong tok0 = (i / strip.x) * 64 + sg * 16;
  const ulong block = tok0 * (OUT / GROUP) + out0 / GROUP * 16;  // 16 tokens of one group
  make_inner(gate, gate_table, up, up_table, out0,
             Neighbours{codes + tok0 * IN + lane * (GROUP / 2),
                        steps + tok0 * (IN / GROUP) * 2 + lane_row(lane) * 4},
             true, next_codes + block * GROUP, next_steps + block * 2, tiles, tid, lane);
}
#endif
#endif

// ---------------------------------------------------------------- norms, MLP

// The norms have one threadgroup per token. Every other stage waits for them, so they are
// spread over several simdgroups.
constant constexpr int NORM_SGS = 8;

// Adds up what every thread of a norm brings.
template <typename V>
inline V add_threads(V mine, uint sg, threadgroup V* sums) {
  sums[sg] = simd_sum(mine);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  V all = 0;
  for (int i = 0; i < NORM_SGS; i++) all += sums[i];
  return all;
}

// 1 / RMS of a token's DIM values. Every thread brings the squares of its own, added up.
template <typename V>
inline V inverse_rms(V squares, uint sg, threadgroup V* sums) {
  return rsqrt(add_threads(squares, sg, sums) / DIM + EPS);
}

// Optionally h += d, then out = rms_norm(h) * weight. ADD is function constant 2.
constant bool ADD [[function_constant(2)]];
kernel void add_norm(device T* h [[buffer(0)]],
                     device const T* d [[buffer(1)]],
                     device const T* weight [[buffer(2)]],
                     device T* out [[buffer(3)]],
#if GPT_OSS
                     device const T* bias [[buffer(4)]],  // of the product that made d
#endif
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
#if GPT_OSS
      v += float(bias[i]);
#endif
      h[i] = T(v);
      v = float(T(v));
    }
    ss += v * v;
  }
  const float inv = inverse_rms(ss, sg, sums);
  for (int i = tid; i < DIM; i += NORM_SGS * 32)
    out[i] = T(float(h[i]) * inv * gain(weight[i]));
}

#if GEMMA
// Gemma also normalizes what attention and the MLPs made before it adds them to h.

// Rounds a value of h. Those of Gemma 3 can be too large for half, which must not make them
// infinite.
inline T round_sum(float v) {
  constexpr float MOST = float(numeric_limits<T>::max());
  return T(clamp(v, -MOST, MOST));
}

// h += rms_norm(d) * after. The MLPs then read h through norms that differ in their
// weights only.
kernel void add_attention(device T* h [[buffer(0)]],
                          device const T* d [[buffer(1)]],
                          device const T* after [[buffer(2)]],
                          device const T* weight [[buffer(3)]],
                          device T* x [[buffer(4)]],
#if EXPERTS
                          device const T* expert_weight [[buffer(5)]],
                          device T* expert_x [[buffer(6)]],
                          device const T* router_weight [[buffer(7)]],
                          device T* router_x [[buffer(8)]],
#endif
                          uint tok [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          threadgroup float* sums [[threadgroup(0)]]) {
  const int start = tok * DIM + tid, stop = tok * DIM + DIM;
  float ss = 0;
  for (int i = start; i < stop; i += NORM_SGS * 32) ss += float(d[i]) * float(d[i]);
  const float inv_d = inverse_rms(ss, sg, sums);
  ss = 0;
  for (int i = start, w = tid; i < stop; i += NORM_SGS * 32, w += NORM_SGS * 32) {
    const T v = round_sum(float(h[i]) + float(d[i]) * inv_d * gain(after[w]));
    h[i] = v;
    ss += float(v) * float(v);
  }
  const float inv = inverse_rms(ss, sg, sums + NORM_SGS);
  for (int i = start, w = tid; i < stop; i += NORM_SGS * 32, w += NORM_SGS * 32) {
    const float v = float(h[i]) * inv;
    x[i] = T(v * gain(weight[w]));
#if EXPERTS
    expert_x[i] = T(v * float(expert_weight[w]));
    router_x[i] = T(v * float(router_weight[w]) * rsqrt(float(DIM)));
#endif
  }
}

// h = (h + rms_norm(d) * after) * scale, then x = rms_norm(h) * weight for the next layer.
// Only Gemma 4 has the scale. In its smallest models, d is what a layer made of its own inputs, and
// add_attention has added what the MLP made.
// With experts, d is first replaced by the sum of two norms: of what the plain MLP made and
// of what the experts made.
kernel void add_mlps(device T* h [[buffer(0)]],
                     device const T* d [[buffer(1)]],
                     device const T* after [[buffer(2)]],
                     device const T* weight [[buffer(3)]],
                     device T* x [[buffer(4)]],
#if GEMMA == 4
                     device const T* scale [[buffer(5)]],
#endif
#if EXPERTS
                     device const T* after_plain [[buffer(6)]],
                     device const T* mixed [[buffer(7)]],
                     device const T* after_experts [[buffer(8)]],
#endif
                     uint tok [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     threadgroup float* sums [[threadgroup(0)]]) {
  constexpr int MINE = (DIM - 1) / (NORM_SGS * 32) + 1;  // values per thread
  h += tok * DIM + tid;
  d += tok * DIM + tid;
  x += tok * DIM + tid;
  const int mine = (DIM - 1 - int(tid) + NORM_SGS * 32) / (NORM_SGS * 32);
  float made[MINE];
#if EXPERTS
  mixed += tok * DIM + tid;
  float2 both = 0;
  for (int k = 0, i = 0; k < mine; k++, i += NORM_SGS * 32) {
    const float2 v = float2(d[i], mixed[i]);
    both += v * v;
  }
  const float2 inv_both = inverse_rms(both, sg, (threadgroup float2*)sums);
  sums += 2 * NORM_SGS;
#endif
  float ss = 0;
  for (int k = 0, i = 0; k < mine; k++, i += NORM_SGS * 32) {
    made[k] = d[i];
#if EXPERTS
    made[k] = made[k] * inv_both.x * float(after_plain[tid + i]) +
              float(mixed[i]) * inv_both.y * float(after_experts[tid + i]);
#endif
    ss += made[k] * made[k];
  }
  const float inv_made = inverse_rms(ss, sg, sums);
  ss = 0;
  for (int k = 0, i = 0; k < mine; k++, i += NORM_SGS * 32) {
    float sum = float(h[i]) + made[k] * inv_made * gain(after[tid + i]);
#if GEMMA == 4
    sum *= float(*scale);
#endif
    const T v = round_sum(sum);
    h[i] = v;
    ss += float(v) * float(v);
  }
  const float inv = inverse_rms(ss, sg, sums + NORM_SGS);
  for (int k = 0, i = 0; k < mine; k++, i += NORM_SGS * 32)
    x[i] = T(float(h[i]) * inv * gain(weight[tid + i]));
}
#endif

#if STREAMS > 1
// ---------------------------------------------------------------- streams

// In models with hyper-connections, h has STREAMS vectors for every token. Attention and the
// MLPs read a mixture of them. How much of each element comes from which stream depends on the
// token, and so does how much of the result goes back into each of them:
//   wide = norm(h) * weight, with a norm per stream
//   x = mean over streams of sigmoid(up silu(down wide / STREAMS)) * wide
//   h += 2 sigmoid(shares wide / STREAMS) * d
// The matrix `down` has the rows of `shares` below its own LOW.
constant constexpr int WIDE = DIM * STREAMS;
using PerStream = vec<float, STREAMS>;

// First adds what a part of a layer made to h: nothing (MADE = 0), what attention made (1), or
// what the MLPs made (2), which is mixed + sigmoid(x . gate) * d. Then makes wide.
template <int MADE>
kernel void add_streams(device T* h [[buffer(0)]],
                        device const T* d [[buffer(1)]],
                        device const T* weight [[buffer(2)]],
                        device T* wide [[buffer(3)]],
                        device const float* shares [[buffer(4)]],
                        device const T* mixed [[buffer(5)]],
                        device const T* x [[buffer(6)]],
                        device const float* gate [[buffer(7)]],
                        uint tok [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        threadgroup PerStream* sums [[threadgroup(0)]]) {
  const int at = tok * DIM;
  h += tok * WIDE;
  wide += tok * WIDE;
  float share = 1;
  if (MADE == 2) {
    float part = 0;
    for (int i = tid; i < DIM; i += NORM_SGS * 32) part += float(x[at + i]) * gate[i];
    share = sigmoid(add_threads(part, sg, (threadgroup float*)(sums + NORM_SGS)));
  }
  PerStream ss = 0;
  for (int i = tid; i < DIM; i += NORM_SGS * 32) {
    float made = 0;
    if (MADE) made = share * float(d[at + i]);
    if (MADE == 2) made += float(mixed[at + i]);
#pragma clang loop unroll(full)
    for (int s = 0; s < STREAMS; s++) {
      float v = h[s * DIM + i];
      if (MADE) {
        const T sum = T(v + made * shares[tok * STREAMS + s]);
        h[s * DIM + i] = sum;
        v = sum;
      }
      ss[s] += v * v;
    }
  }
  const PerStream inv = inverse_rms(ss, sg, sums);
  for (int i = tid; i < DIM; i += NORM_SGS * 32)
#pragma clang loop unroll(full)
    for (int s = 0; s < STREAMS; s++)
      wide[s * DIM + i] = T(float(h[s * DIM + i]) * inv[s] * float(weight[s * DIM + i]));
}
template [[host_name("norm_streams")]] kernel decltype(add_streams<0>) add_streams<0>;
template [[host_name("add_attention_streams")]] kernel decltype(add_streams<1>) add_streams<1>;
template [[host_name("add_mlp_streams")]] kernel decltype(add_streams<2>) add_streams<2>;

// Takes apart what `down` made.
kernel void squeeze(device const T* down [[buffer(0)]],
                    device T* low [[buffer(1)]],
                    device float* shares [[buffer(2)]],
                    uint2 p [[thread_position_in_grid]]) {
  const float v = float(down[p.y * DOWN + p.x]) / STREAMS;
  if (p.x < LOW) low[p.y * LOW + p.x] = T(activate(v));
  else shares[p.y * STREAMS + p.x - LOW] = 2 * sigmoid(v);
}

kernel void mix_streams(device const T* wide [[buffer(0)]],
                        device const T* up [[buffer(1)]],
                        device T* x [[buffer(2)]],
                        uint2 p [[thread_position_in_grid]]) {
  float sum = 0;
#pragma clang loop unroll(full)
  for (int s = 0; s < STREAMS; s++) {
    const int at = (p.y * STREAMS + s) * DIM + p.x;
    sum += sigmoid(up[at]) * float(wide[at]);
  }
  x[p.y * DIM + p.x] = T(sum / STREAMS);
}
#endif

#if LOOK_TABLES
// ---------------------------------------------------------------- lookups

// Before one of its layers, Qwen4 adds what large tables say about the last tokens. The CPU
// picks the rows and copies them here, still quantized, so the tables stay on the disk:
//   value, key = matrices of the rows
//   gate = root(norm(key) . norm(h) / sqrt(DIM)) per stream, where root keeps the sign
//   made = sigmoid(gate) * value,  h += made + silu(convolution of norm(made))
// The convolution covers LOOK_TAPS tokens that are LOOK_STEP apart. A ring per sequence has
// what it needs of the tokens before a step, in the same way as for linear attention.
constant constexpr int LOOK_TAPS = 4, LOOK_BACK = (LOOK_TAPS - 1) * LOOK_STEP;
constant constexpr int LOOK_RING = LOOK_BACK + 8;  // FEW
struct LookUse { int state, notes, keep_at, keep_in; };

// A row has its weights, then its scales, then its biases.
kernel void look_up(device const uchar* rows [[buffer(0)]],  // [token][LOOK_TABLES]
                    device T* out [[buffer(1)]],
                    uint2 p [[thread_position_in_grid]]) {
  constexpr int WEIGHTS = LOOK_WIDTH * BITS / 8, GROUPS = LOOK_WIDTH / GROUP;
  const int table = p.x / LOOK_WIDTH, i = p.x % LOOK_WIDTH;
  rows += (ulong(p.y) * LOOK_TABLES + table) * (WEIGHTS + GROUPS * 4);
  device const T* scales = (device const T*)(rows + WEIGHTS);
  const float v = float(scales[i / GROUP]) * float(unpack(rows, i)) +
                  float(scales[GROUPS + i / GROUP]);
  out[p.y * (LOOK_TABLES * LOOK_WIDTH) + p.x] = T(v);
}

// Adds made to h, and leaves its norm in wide, which had the norm of h.
kernel void gate_lookups(device T* h [[buffer(0)]],
                         device const T* key [[buffer(1)]],
                         device const T* value [[buffer(2)]],
                         device T* wide [[buffer(3)]],
                         device const T* key_norm [[buffer(4)]],
                         device const T* made_norm [[buffer(5)]],
                         uint tok [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         threadgroup PerStream* sums [[threadgroup(0)]]) {
  h += tok * WIDE;
  key += tok * WIDE;
  wide += tok * WIDE;
  value += tok * DIM;
  PerStream squares = 0, dots = 0;
  float ss = 0;
  for (int i = tid; i < DIM; i += NORM_SGS * 32) {
    ss += float(value[i]) * float(value[i]);
#pragma clang loop unroll(full)
    for (int s = 0; s < STREAMS; s++) {
      const int at = s * DIM + i;
      const float k = key[at];
      squares[s] += k * k;
      dots[s] += k * float(key_norm[at]) * float(wide[at]);
    }
  }
  const PerStream inv = inverse_rms(squares, sg, sums);
  dots = add_threads(dots, sg, sums + NORM_SGS) * inv * rsqrt(float(DIM));
  ss = add_threads(ss, sg, (threadgroup float*)(sums + 2 * NORM_SGS)) / DIM;
  const PerStream gate = sign(dots) * sqrt(max(abs(dots), 1e-6f));
  const PerStream share = 1 / (1 + exp(-gate));
  const PerStream inv_made = rsqrt(share * share * ss + EPS);
  for (int i = tid; i < DIM; i += NORM_SGS * 32)
#pragma clang loop unroll(full)
    for (int s = 0; s < STREAMS; s++) {
      const int at = s * DIM + i;
      const float made = share[s] * float(value[i]);
      h[at] = T(float(h[at]) + made);
      wide[at] = T(made * inv_made[s] * float(made_norm[at]));
    }
}

kernel void convolve_lookups(device const T* made [[buffer(0)]],
                             device T* ring [[buffer(1)]],  // [state][LOOK_RING][WIDE]
                             device const T* conv [[buffer(2)]],
                             device T* h [[buffer(3)]],
                             device const int* pos [[buffer(4)]],
                             device const int* seq [[buffer(5)]],
                             device const LookUse* uses [[buffer(6)]],
                             uint2 p [[thread_position_in_grid]]) {
  const int tok = p.y, at = pos[tok];
  const LookUse use = uses[seq[tok]];
  float sum = 0;
#pragma clang loop unroll(full)
  for (int i = 0; i < LOOK_TAPS; i++) {
    const int back = (LOOK_TAPS - 1 - i) * LOOK_STEP;
    if (back > at) continue;  // before the start of the text
    // The tokens of a sequence follow each other in a step.
    const bool here = back <= tok && seq[tok - back] == seq[tok];
    const float v = here ? made[(tok - back) * WIDE + p.x]
                         : ring[(ulong(use.state) * LOOK_RING + (at - back) % LOOK_RING) * WIDE + p.x];
    sum += v * float(conv[p.x * LOOK_TAPS + i]);
  }
  h[tok * WIDE + p.x] = T(float(h[tok * WIDE + p.x]) + activate(sum));
  // Whoever goes on from a state that is kept needs what comes before this step too.
  if (!use.keep_at || (tok && seq[tok - 1] == seq[tok])) return;
  for (int q = max(0, use.keep_at - LOOK_BACK); q < at; q++)
    ring[(ulong(use.keep_in) * LOOK_RING + q % LOOK_RING) * WIDE + p.x] =
        ring[(ulong(use.state) * LOOK_RING + q % LOOK_RING) * WIDE + p.x];
}

// Then nobody reads the ring any more, so it can take the last tokens of every sequence.
kernel void keep_lookups(device const T* made [[buffer(0)]],
                         device T* ring [[buffer(1)]],
                         device const int* pos [[buffer(4)]],
                         device const int* seq [[buffer(5)]],
                         device const LookUse* uses [[buffer(6)]],
                         constant int& tokens [[buffer(7)]],
                         uint2 p [[thread_position_in_grid]]) {
  const int tok = p.y, at = pos[tok], later = tok + LOOK_RING;
  const LookUse use = uses[seq[tok]];
  const T v = made[tok * WIDE + p.x];
  if (later >= tokens || seq[later] != seq[tok])
    ring[(ulong(use.state) * LOOK_RING + at % LOOK_RING) * WIDE + p.x] = v;
  if (at < use.keep_at && at >= use.keep_at - LOOK_BACK)
    ring[(ulong(use.keep_in) * LOOK_RING + at % LOOK_RING) * WIDE + p.x] = v;
}
#endif

#if EXPERTS && !GEMMA
// For layers where every token also goes through one more expert, which made d. A gate vector
// decides from the MLPs' input x how much that counts:
//   h += mixed + sigmoid(x . gate) * d, then x = rms_norm(h) * weight for the next layer.
kernel void add_shared(device T* h [[buffer(0)]],
                       device const T* d [[buffer(1)]],
                       device const T* weight [[buffer(2)]],
                       device T* x [[buffer(3)]],
                       device const T* mixed [[buffer(4)]],
                       device const float* gate [[buffer(5)]],
                       uint tok [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       threadgroup float* sums [[threadgroup(0)]]) {
  const int start = tok * DIM + tid, stop = tok * DIM + DIM;
  float part = 0;
  for (int i = start, w = tid; i < stop; i += NORM_SGS * 32, w += NORM_SGS * 32)
    part += float(x[i]) * gate[w];
  const float share = sigmoid(add_threads(part, sg, sums));
  float ss = 0;
  for (int i = start; i < stop; i += NORM_SGS * 32) {
    const T v = T(float(h[i]) + float(mixed[i]) + share * float(d[i]));
    h[i] = v;
    ss += float(v) * float(v);
  }
  const float inv = inverse_rms(ss, sg, sums + NORM_SGS);
  for (int i = start, w = tid; i < stop; i += NORM_SGS * 32, w += NORM_SGS * 32)
    x[i] = T(float(h[i]) * inv * float(weight[w]));
}
#endif

kernel void swiglu(device const T* gate [[buffer(0)]],
                   device T* up [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
  up[i] = T(activate(float(gate[i])) * float(up[i]));
}

// ---------------------------------------------------------------- experts

#if EXPERTS
// A mixture of experts: every token goes through the CHOSEN experts that the router scores
// highest, and their outputs are added up by share. The experts of a layer are stacked in
// each matrix. A step has CHOSEN pairs of token and expert for each token. Pair p belongs to
// token p / CHOSEN. The products need tokens that read the same weights, so `route` sorts the
// pairs by expert into tiles of up to ROWS pairs. A tile has one expert, and an expert with
// more pairs has several tiles, one after the other.
struct Tile { uint expert, count; };

// The router's scores if its matrix is not quantized. Four experts for up to TOKENS tokens.
template <int TOKENS>
kernel void dense_router(device const vec<T, 4>* w [[buffer(0)]],
                         device const vec<T, 4>* x [[buffer(1)]],
                         device T* scores [[buffer(2)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
#pragma METAL fp math_mode(safe)
  float acc[TOKENS][4] = {};
  w += tg.x * DIM;  // 4 rows of DIM / 4
  x += tg.y * TOKENS * (DIM / 4);
  for (int j = lane; j < DIM / 4; j += 32) {
    float4 row[4];
#pragma clang loop unroll(full)
    for (int o = 0; o < 4; o++) row[o] = float4(w[o * (DIM / 4) + j]);
#pragma clang loop unroll(full)
    for (int t = 0; t < TOKENS; t++) {
      const float4 v = float4(x[t * (DIM / 4) + j]);
#pragma clang loop unroll(full)
      for (int o = 0; o < 4; o++) acc[t][o] += dot(row[o], v);
    }
  }
#pragma clang loop unroll(full)
  for (int t = 0; t < TOKENS; t++)
#pragma clang loop unroll(full)
    for (int o = 0; o < 4; o++) {
      const float sum = simd_sum(acc[t][o]);
      if (lane == 0) scores[(tg.y * TOKENS + t) * EXPERTS + tg.x * 4 + o] = T(sum);
    }
}
template [[host_name("dense_router1")]] kernel decltype(dense_router<1>) dense_router<1>;
template [[host_name("dense_router4")]] kernel decltype(dense_router<4>) dense_router<4>;

// Picks the experts, and fills pairs [tile][ROWS] and tiles. One threadgroup does the whole
// step, because the rest of the GPU has nothing to do until it is done.
kernel void route(device const T* scores [[buffer(0)]],
                  device float* shares [[buffer(1)]],
                  device uint* pairs [[buffer(2)]],
                  device Tile* tiles [[buffer(3)]],
                  device uint* grids [[buffer(4)]],     // of expert_in and expert_out
                  constant uint4& step [[buffer(5)]],  // tokens, ROWS, threadgroups per tile
#if GEMMA
                  device const T* expert_scales [[buffer(6)]],
#elif GPT_OSS
                  device const T* bias [[buffer(6)]],  // of the scores
#endif
                  uint tid [[thread_index_in_threadgroup]],
                  uint threads [[threads_per_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]],
                  uint sgs [[simdgroups_per_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]],
                  threadgroup atomic_uint* next [[threadgroup(0)]],  // [EXPERTS]
                  threadgroup uchar* best [[threadgroup(1)]]) {      // [pairs]
  const uint tokens = step.x, rows = step.y;
  for (uint e = tid; e < EXPERTS; e += threads)
    atomic_store_explicit(&next[e], 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr int PER = (EXPERTS + 31) / 32;  // scores per simd lane
  for (uint t = sg; t < tokens; t += sgs) {
    float left[PER];
    for (uint i = 0; i < PER; i++)
      left[i] = i * 32 + lane < EXPERTS ? float(scores[t * EXPERTS + i * 32 + lane]) : LOWEST;
#if GPT_OSS
    for (uint i = 0; i < PER; i++)
      if (i * 32 + lane < EXPERTS) left[i] += float(bias[i * 32 + lane]);
#endif
    // Lane k keeps the k-th best.
    float mine = LOWEST;
    uint expert = 0;
    for (uint k = 0; k < CHOSEN; k++) {
      float top = left[0];
      for (int i = 1; i < PER; i++) top = max(top, left[i]);
      top = simd_max(top);
      // The first of equal ones. NaN equals nothing, and then this is still a valid expert.
      uint at = EXPERTS - 1;
      for (uint i = 0; i < PER; i++)
        if (left[i] == top) at = min(at, i * 32 + lane);
      at = simd_min(at);
      if (at % 32 == lane) left[at / 32] = LOWEST;
      if (k == lane) { mine = top; expert = at; }
    }
    // The softmax over all experts, divided by its sum over the chosen ones.
    const float highest = simd_broadcast_first(mine);
    const float weight = lane < CHOSEN ? exp(mine - highest) : 0;
    const float total = simd_sum(weight);
    if (lane < CHOSEN) {
      float share = weight / total;
#if GEMMA
      share *= float(expert_scales[expert]);
#endif
      shares[t * CHOSEN + lane] = share;
      best[t * CHOSEN + lane] = expert;
      atomic_fetch_add_explicit(&next[expert], 1, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // From here on, next holds the first free place of every expert.
  if (sg == 0) {
    uint before = 0;
    for (uint i = 0; i < EXPERTS; i += 32) {
      const uint e = i + lane;
      const uint count = e < EXPERTS ? atomic_load_explicit(&next[e], memory_order_relaxed) : 0;
      const uint needed = (count + rows - 1) / rows;
      const uint first = before + simd_prefix_exclusive_sum(needed);
      before += simd_sum(needed);
      for (uint tile = 0; tile < needed; tile++)
        tiles[first + tile] = {e, min(count - tile * rows, rows)};
      if (e < EXPERTS) atomic_store_explicit(&next[e], first * rows, memory_order_relaxed);
    }
    if (lane == 0) {
      *(device packed_uint3*)grids = uint3(step.z, before, 1);
      *(device packed_uint3*)(grids + 3) = uint3(step.w, before, 1);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = tid; p < tokens * CHOSEN; p += threads)
    pairs[atomic_fetch_add_explicit(&next[best[p]], 1, memory_order_relaxed)] = p;
}

// With 8-bit products, the experts' scales and biases are only kept in their tables, which
// saves a tenth of the model's memory. The kernels below find them there too.
constant bool TABLES [[function_constant(6)]];
template <bool INNER>  // whether the outputs are in the order of int8_table's mlp
struct Stacked {
  device const T *scales, *biases;  // scales is the table, if there is one
  ulong out0;
  float2 group(int o, int g) const {
    const ulong out = out0 + o;
#if MXFP4
    return float2(tiny_scale(((device const uchar*)scales)[out * (IN / GROUP) + g]), 0);
#endif
    const ulong i = out * (IN / GROUP) + g;
    if (!TABLES) return float2(scales[i], bias_at(scales, biases, i));
    uint col = out % 64;
    if (INNER) col = (col & ~7u) | ((col >> 1) & 3) | ((col & 1) << 2);  // undoes even_first
    device const T* at = scales + (out / 64 * (IN / GROUP) + g) * 64 * PER_SCALE +
                         (col / 4 % 4 * 16 + col / 16 * 4) * PER_SCALE + col % 4;
    return float2(at[0], fma(-8.0f, float(at[0]), SYMMETRIC ? 0.0f : float(at[4])));
  }
};

template <int ROWS>
struct AnyTokens {
  device const T* x[ROWS];
  device const T* row(int t) const { return x[t]; }
};

#if MXFP4
// The gate and up products of gpt-oss have a bias per output, which comes where other models
// have a bias per group. Its SwiGLU is clamped.
inline float swiglu_clamped(float gate, float up) {
  constexpr float LIMIT = 7, ALPHA = 1.702;
  gate = min(gate, LIMIT);
  return (clamp(up, -LIMIT, LIMIT) + 1) * gate * sigmoid(gate * ALPHA);
}
#endif

// With several requests, most tiles are not full: few tokens choose the same expert. So the
// kernels only calculate the rows a tile has. Tiles have up to MOST rows, of which `rows.run`
// gets the number as a constant.
template <int MOST, typename Rows>
inline void run_rows(uint count, thread const Rows& rows) {
  if (MOST == 1 || count == 1) return rows.template run<1>();
  if (count == 2) return rows.template run<2>();
  if (count == 3) return rows.template run<3>();
  rows.template run<4>();
}

// The gate and up products and SwiGLU. inner is [tile][MOST][OUT]. A threadgroup is 2
// simdgroups with OUTS outputs each.
template <int OUTS>
struct InnerRows {
  device const uchar *gate, *up;
  Stacked<true> gate_scales, up_scales;
  device const T* x;
  device const uint* pairs;
  device T* inner;
  uint lane;
  template <int ROWS>
  void run() const {
    AnyTokens<ROWS> inputs;
#pragma clang loop unroll(full)
    for (int r = 0; r < ROWS; r++) inputs.x[r] = x + pairs[r] / CHOSEN * IN;
    float g[ROWS][OUTS] = {}, u[ROWS][OUTS] = {};
    add_products(gate, gate_scales, inputs, lane, g);
    add_products(up, up_scales, inputs, lane, u);
#pragma clang loop unroll(full)
    for (int r = 0; r < ROWS; r++)
#pragma clang loop unroll(full)
      for (int o = 0; o < OUTS; o++) {
        const float a = simd_sum(g[r][o]), b = simd_sum(u[r][o]);
#if MXFP4
        inner[r * OUT + o] = T(swiglu_clamped(a + float(gate_scales.biases[gate_scales.out0 + o]),
                                              b + float(up_scales.biases[up_scales.out0 + o])));
#else
        inner[r * OUT + o] = T(activate(a) * b);
#endif
      }
  }
};
template <int MOST, int OUTS>
kernel void expert_in(device const uchar* gate [[buffer(0)]],
                      device const T* gate_scales [[buffer(1)]],
                      device const T* gate_biases [[buffer(2)]],
                      device const uchar* up [[buffer(3)]],
                      device const T* up_scales [[buffer(4)]],
                      device const T* up_biases [[buffer(5)]],
                      device const T* x [[buffer(6)]],
                      device T* inner [[buffer(7)]],
                      device const uint* pairs [[buffer(8)]],
                      device const Tile* tiles [[buffer(9)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  const Tile tile = tiles[tg.y];
  const uint col = (tg.x * 2 + sg) * OUTS;
  const ulong out0 = ulong(tile.expert) * OUT + col, start = out0 * (IN * BITS / 8);
  run_rows<MOST>(tile.count, InnerRows<OUTS>{gate + start,
                                             up + start,
                                             {gate_scales, gate_biases, out0},
                                             {up_scales, up_biases, out0},
                                             x,
                                             pairs + tg.y * MOST,
                                             inner + tg.y * MOST * OUT + col,
                                             lane});
}
template [[host_name("expert_in1")]] kernel decltype(expert_in<1, 1>) expert_in<1, 1>;
template [[host_name("expert_in4")]] kernel decltype(expert_in<4, 4>) expert_in<4, 4>;

// The down product. y is [pair][OUT].
template <int OUTS>
struct OuterRows {
  device const uchar* w;
  Stacked<false> scales;
  device const T* inner;
  device const uint* pairs;
  device T* y;
  uint lane;
  template <int ROWS>
  void run() const {
    float acc[ROWS][OUTS] = {};
    add_products(w, scales, InOrder{inner}, lane, acc);
#pragma clang loop unroll(full)
    for (int r = 0; r < ROWS; r++)
#pragma clang loop unroll(full)
      for (int o = 0; o < OUTS; o++) {
        float v = simd_sum(acc[r][o]);
#if MXFP4
        v += float(scales.biases[scales.out0 + o]);
#endif
        y[pairs[r] * OUT + o] = T(v);
      }
  }
};
template <int MOST, int OUTS>
kernel void expert_out(device const uchar* w [[buffer(0)]],
                       device const T* scales [[buffer(1)]],
                       device const T* biases [[buffer(2)]],
                       device const T* inner [[buffer(3)]],
                       device T* y [[buffer(4)]],
                       device const uint* pairs [[buffer(5)]],
                       device const Tile* tiles [[buffer(6)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  const Tile tile = tiles[tg.y];
  const uint col = (tg.x * 2 + sg) * OUTS;
  const ulong out0 = ulong(tile.expert) * OUT + col;
  run_rows<MOST>(tile.count, OuterRows<OUTS>{w + out0 * (IN * BITS / 8),
                                             {scales, biases, out0},
                                             inner + tg.y * MOST * IN,
                                             pairs + tg.y * MOST,
                                             y + col,
                                             lane});
}
template [[host_name("expert_out1")]] kernel decltype(expert_out<1, 4>) expert_out<1, 4>;
template [[host_name("expert_out4")]] kernel decltype(expert_out<4, 4>) expert_out<4, 4>;

// Adds up what the experts of a token made, one thread for 4 values.
kernel void expert_sum(device const packed_vec<T, 4>* y [[buffer(0)]],
                       device const float* shares [[buffer(1)]],
                       device packed_vec<T, 4>* d [[buffer(2)]],
                       uint2 p [[thread_position_in_grid]]) {
  float4 sum = 0;
#pragma clang loop unroll(full)
  for (int k = 0; k < CHOSEN; k++) {
    const uint pair = p.y * CHOSEN + k;
    sum += shares[pair] * float4(y[pair * (DIM / 4) + p.x]);
  }
  d[p.y * (DIM / 4) + p.x] = packed_vec<T, 4>(vec<T, 4>(sum));
}

#if TENSOR && MXFP4
// The same on the neural accelerators, in tiles of 64 pairs. A simdgroup multiplies 16 or 32
// of them by 32 outputs. The weights go into registers with their scales, which 16-bit floats
// can hold exactly.
template <int ROWS>
using TinyProduct = mpp::tensor_ops::matmul2d<
    mpp::tensor_ops::matmul2d_descriptor(ROWS, 32, 16, false, true, false, ADD_UP),
    execution_simdgroup>;

// Where a lane has output i of a product. 32 rows are twice 16 rows.
inline uint tiny_row(uint lane, int i) { return lane_row(lane) + i / 4 % 2 * 8 + i / 16 * 16; }
inline uint tiny_column(uint lane, int i) { return lane_col(lane) * 4 + i % 4 + i / 8 % 2 * 16; }

template <int ROWS>
inline bool tiny_fits(uint lane) {
  TinyProduct<ROWS> product;
  auto x = product.template get_left_input_cooperative_tensor<T, T, float>();
  auto w = product.template get_right_input_cooperative_tensor<T, T, float>();
  auto y = product.template get_destination_cooperative_tensor<decltype(x), decltype(w), float>();
  bool ok = in_order(x, ROWS, 16, lane) && in_order(w, 32, 16, lane) && y.get_capacity() == ROWS;
  for (ushort i = 0; ok && i < ROWS; i++) {
    const auto at = y.get_multidimensional_index(i);
    ok = uint(at[0]) == tiny_column(lane, i) && uint(at[1]) == tiny_row(lane, i);
  }
  return ok;
}
kernel void tiny_check(device uint* wrong [[buffer(0)]],
                       uint lane [[thread_index_in_simdgroup]]) {
  wrong[lane] = !(tiny_fits<16>(lane) && tiny_fits<32>(lane));
}

// w and scales start at the first output. A lane adds up 8 outputs of every eighth row
// in sums, whose places are those of tiny_column and tiny_row.
template <int ROWS>
inline void tiny_product(device const uchar* w,
                         device const uchar* scales,
                         device const T* const (&x)[ROWS / 8],
                         uint lane,
                         thread float (&sums)[ROWS]) {
  const int groups = IN / GROUP, row = lane_row(lane), col = lane_col(lane);
  TinyProduct<ROWS> product;
  auto inputs = product.template get_left_input_cooperative_tensor<T, T, float>();
  auto weights = product.template get_right_input_cooperative_tensor<T, T, float>();
  auto acc = product.template get_destination_cooperative_tensor<decltype(inputs),
                                                                 decltype(weights), float>();
#pragma clang loop unroll(full)
  for (int i = 0; i < ROWS; i++) acc[i] = 0;
  // A lane reads 8 neighbouring weights of every group, and uses four at a time. The order
  // inside a group is free, as long as x has the same.
  w += ulong(row) * (IN / 2) + col * 4;
  scales += ulong(row) * groups;
  for (int g = 0; g < groups; g++) {
    uint packed[4];
    float scale[4];
#pragma clang loop unroll(full)
    for (int o = 0; o < 4; o++) {
      packed[o] = *(device const uint*)(w + ulong(o * 8) * (IN / 2) + g * (GROUP / 2));
      scale[o] = tiny_scale(scales[o * 8 * groups + g]);
    }
#pragma clang loop unroll(full)
    for (int i = 0; i < 2; i++) {
#pragma clang loop unroll(full)
      for (int r = 0; r < ROWS / 8; r++) {
        const vec<T, 4> v = *(device const vec<T, 4>*)(x[r] + g * GROUP + col * 8 + i * 4);
#pragma clang loop unroll(full)
        for (int c = 0; c < 4; c++) inputs[r * 4 + c] = v[c];
      }
#pragma clang loop unroll(full)
      for (int o = 0; o < 4; o++) {
        const ushort4 codes = ushort4(ushort(packed[o] >> (i * 16))) >> ushort4(0, 4, 8, 12);
        const float4 v = tiny_floats(codes) * scale[o];
#pragma clang loop unroll(full)
        for (int c = 0; c < 4; c++) weights[o * 4 + c] = T(v[c]);
      }
      product.run(inputs, weights, acc);
    }
  }
#pragma clang loop unroll(full)
  for (int i = 0; i < ROWS; i++) sums[i] = acc[i];
}
struct TinyInner {
  device const uchar *gate, *gate_scales;
  device const T* gate_bias;
  device const uchar *up, *up_scales;
  device const T *up_bias, *x;
  device T* inner;
  device const uint* pairs;
  uint count, lane;
  template <int ROWS>
  void run() const {
    device const T* inputs[ROWS / 8];
#pragma clang loop unroll(full)
    for (uint r = 0; r < ROWS / 8; r++) {
      const uint row = lane_row(lane) + r * 8;
      inputs[r] = x + pairs[row < count ? row : 0] / CHOSEN * IN;
    }
    float a[ROWS], b[ROWS];
    tiny_product<ROWS>(gate, gate_scales, inputs, lane, a);
    tiny_product<ROWS>(up, up_scales, inputs, lane, b);
#pragma clang loop unroll(full)
    for (int i = 0; i < ROWS; i++) {
      const uint col = tiny_column(lane, i);
      inner[tiny_row(lane, i) * OUT + col] =
          T(swiglu_clamped(a[i] + float(gate_bias[col]), b[i] + float(up_bias[col])));
    }
  }
};

struct TinyOuter {
  device const uchar *w, *scales;
  device const T *bias, *inner;
  device T* y;
  device const uint* pairs;
  uint count, lane;
  template <int ROWS>
  void run() const {
    device const T* inputs[ROWS / 8];
#pragma clang loop unroll(full)
    for (uint r = 0; r < ROWS / 8; r++) inputs[r] = inner + (lane_row(lane) + r * 8) * IN;
    float sums[ROWS];
    tiny_product<ROWS>(w, scales, inputs, lane, sums);
#pragma clang loop unroll(full)
    for (int i = 0; i < ROWS; i++) {
      const uint row = tiny_row(lane, i), col = tiny_column(lane, i);
      if (row < count) y[pairs[row] * OUT + col] = T(sums[i] + float(bias[col]));
    }
  }
};

// A threadgroup is 4 simdgroups: twice 32 pairs by twice 32 outputs.
kernel void expert_in_tiny(device const uchar* gate [[buffer(0)]],
                           device const uchar* gate_scales [[buffer(1)]],
                           device const T* gate_bias [[buffer(2)]],
                           device const uchar* up [[buffer(3)]],
                           device const uchar* up_scales [[buffer(4)]],
                           device const T* up_bias [[buffer(5)]],
                           device const T* x [[buffer(6)]],
                           device T* inner [[buffer(7)]],
                           device const uint* pairs [[buffer(8)]],
                           device const Tile* tiles [[buffer(9)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  const Tile tile = tiles[tg.y];
  const uint before = sg / 2 * 32, first = tg.y * 64 + before, col = tg.x * 64 + sg % 2 * 32;
  if (before >= tile.count) return;
  const ulong out0 = ulong(tile.expert) * OUT + col, w = out0 * (IN / 2), s = out0 * (IN / GROUP);
  const TinyInner rows{gate + w, gate_scales + s, gate_bias + out0, up + w,
                       up_scales + s, up_bias + out0, x, inner + first * OUT + col,
                       pairs + first, tile.count - before, lane};
  if (rows.count > 16) rows.run<32>();
  else rows.run<16>();
}

kernel void expert_out_tiny(device const uchar* w [[buffer(0)]],
                            device const uchar* scales [[buffer(1)]],
                            device const T* bias [[buffer(2)]],
                            device const T* inner [[buffer(3)]],
                            device T* y [[buffer(4)]],
                            device const uint* pairs [[buffer(5)]],
                            device const Tile* tiles [[buffer(6)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  const Tile tile = tiles[tg.y];
  const uint before = sg / 2 * 32, first = tg.y * 64 + before, col = tg.x * 64 + sg % 2 * 32;
  if (before >= tile.count) return;
  const ulong out0 = ulong(tile.expert) * OUT + col;
  const TinyOuter rows{w + out0 * (IN / 2), scales + out0 * (IN / GROUP), bias + out0,
                       inner + first * IN, y + col, pairs + first, tile.count - before, lane};
  if (rows.count > 16) rows.run<32>();
  else rows.run<16>();
}
#endif

#if TENSOR && BITS == 4 && (GROUP == 64 || GROUP == 32)
// The same with 8-bit products, in tiles of 64 pairs. The tokens of a tile come from
// anywhere in the step. Its rows of inner are complete tiles again.
kernel void expert_in_int8(device const uchar* gate [[buffer(0)]],
                           device const vec<T, 4>* gate_table [[buffer(1)]],
                           device const uchar* up [[buffer(3)]],
                           device const vec<T, 4>* up_table [[buffer(4)]],
                           device const char* codes [[buffer(6)]],
                           device char* next_codes [[buffer(7)]],
                           device const uint* pairs [[buffer(8)]],
                           device const Tile* tiles [[buffer(9)]],
                           device const float* steps [[buffer(10)]],
                           device float* next_steps [[buffer(11)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           threadgroup int8_t* weights [[threadgroup(0)]]) {
  const Tile tile = tiles[tg.y];
  const uint first = sg * 16, row = first + lane_row(lane);
  Picked inputs;
#pragma clang loop unroll(full)
  for (uint i = 0; i < 2; i++) {
    const uint r = row + i * 8;
    const uint token = pairs[tg.y * 64 + (r < tile.count ? r : 0)] / CHOSEN;
    inputs.codes[i] = codes + token * IN + lane_col(lane) * (GROUP / 4);
    inputs.steps[i] = steps + token * (IN / GROUP) * 2;
  }
  const uint block = (tg.y * 64 + first) * (OUT / GROUP) + tg.x * NEXT * 16;  // 16 rows of a group
  make_inner(gate, gate_table, up, up_table, ulong(tile.expert) * OUT + tg.x * 64, inputs,
             first < tile.count, next_codes + block * GROUP, next_steps + block * 2, weights,
             tid, lane);
}

kernel void expert_out_int8(device const uchar* w [[buffer(0)]],
                            device const vec<T, 4>* table [[buffer(1)]],
                            device const char* codes [[buffer(3)]],
                            device T* y [[buffer(4)]],
                            device const uint* pairs [[buffer(5)]],
                            device const Tile* tiles [[buffer(6)]],
                            device const float* steps [[buffer(7)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            threadgroup int8_t* weights [[threadgroup(0)]]) {
  const Tile tile = tiles[tg.y];
  const int groups = IN / GROUP;
  const ulong out0 = ulong(tile.expert) * OUT + tg.x * 64;
  const uint first = tg.y * 64 + sg * 16;
  float4 acc[8] = {};
  int8_product(w + (out0 + tid / 2) * (IN / 2) + tid % 2 * (GROUP / 4),
               table + (out0 / 64 * groups * 16 + lane_col(lane) * 4) * PER_SCALE,
               Neighbours{codes + first * IN + lane * (GROUP / 2),
                          steps + first * groups * 2 + lane_row(lane) * 4},
               sg * 16 < tile.count, weights, tid, acc);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 2; i++) {
    const uint r = sg * 16 + lane_row(lane) + i * 8;
    if (r >= tile.count) continue;
    device T* to = y + pairs[tg.y * 64 + r] * OUT + tg.x * 64 + lane_col(lane) * 4;
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; k++) *(device vec<T, 4>*)(to + k * 16) = vec<T, 4>(acc[k * 2 + i]);
  }
}
#endif
#endif

// ---------------------------------------------------------------- linear attention

#if DELTA_VALUES
// Gated delta attention. Instead of keys and values, a sequence keeps one matrix S of
// CELL x CELL numbers for each of DELTA_VALUES heads. A token lets S fade, corrects what S
// answers to its key k, and then asks S with its query q:
//   S = fade * S,  S += rate * (v - S k) k^T,  y = S q
// SHARED heads have the same query and key. All three come from the inputs of a token and of
// the TAPS - 1 tokens before it. Those of earlier steps are in a ring per sequence, which
// has token p at p % RING. A sequence starts from zero, whatever its memory holds. S for all
// heads and layers together with the rings is what we call a sequence's state.
constant constexpr int CELL = 128, TAPS = 4, SHARED = DELTA_VALUES / DELTA_KEYS;
constant constexpr int CHANNELS = (2 * DELTA_KEYS + DELTA_VALUES) * CELL;  // queries first
constant constexpr int QUADS = CELL / 4;  // a lane has one of them in most kernels
using Four = vec<T, 4>;

// S is large, and steps with a few tokens per sequence would read and write all of it. So they
// only write it every LATE tokens. Until then they leave it as it was and note, per token,
// its key and its corrections. With forget as the sum of -log(fade) so far, S is really
//   exp(-forget) S + sum over notes j of exp(forget_j - forget) correction_j key_j^T
// Every LATE notes, forget starts from 0 again. The note of token p is at p % NOTES. There is
// room for LATE - 1 notes, a step of FEW tokens after them, and another one after that. The
// ring keeps the last inputs before such a step.
constant constexpr int LATE = 8, FEW = 8, NOTES = LATE - 1 + 2 * FEW, RING = TAPS - 1 + FEW;

struct Notes {
  float4 key[NOTES][DELTA_KEYS][QUADS];
  float correction[NOTES][DELTA_VALUES][CELL];
  float forget[NOTES][DELTA_VALUES];
};

// What a step does with the state of a sequence, see ulm_state in engine.h. It starts with
// this many notes.
struct Use { int state, notes, keep_at, keep_in; };

// The inputs of a token and of those before it, oldest first.
struct Recent {
  device const T* from[TAPS];
  bool exists[TAPS];
  Recent(device const T* inputs, device const T* ring, int tok, int pos, device const int* seq) {
#pragma clang loop unroll(full)
    for (int i = 0; i < TAPS; i++) {
      const int back = TAPS - 1 - i;
      exists[i] = back <= pos;
      // The tokens of a sequence follow each other in a step.
      const bool here = !exists[i] || (back <= tok && seq[tok - min(back, tok)] == seq[tok]);
      from[i] = here ? inputs + (tok - min(back, tok)) * CHANNELS
                     : ring + (pos - back) % RING * CHANNELS;
    }
  }
  // Four neighbouring channels after the convolution and its activation function.
  float4 mix(device const T* conv, int channel) const {
    float4 x[TAPS], sum;
#pragma clang loop unroll(full)
    for (int i = 0; i < TAPS; i++)
      x[i] = exists[i] ? float4(((device const Four*)(from[i] + channel))[0]) : float4(0.0f);
#pragma clang loop unroll(full)
    for (int c = 0; c < 4; c++)
      sum[c] = dot(float4(x[0][c], x[1][c], x[2][c], x[3][c]),
                   float4(*(device const packed_vec<T, 4>*)(conv + (channel + c) * TAPS)));
    return activate(sum);
  }
};

struct Gate { float fade, rate, match; };  // match is q . k

// -log of how much of S a token keeps. decay is exp(A_log) and dt_bias.
inline float forget_more(float a, float2 decay) {
  const float x = a + decay.y, e = exp(-abs(x));
  // softplus(x), which often is so small that log would lose it
  const float soft = max(x, 0.0f) + (e < 1e-3f ? e - 0.5f * e * e : precise::log(1.0f + e));
  return decay.x * soft;
}

inline Gate make_gate(float a, float b, float2 decay, float match) {
  return {exp(-forget_more(a, decay)), sigmoid(b), match};
}

// A lane's quad of a head's query and key, which are scaled to a length of 1 / sqrt(CELL)
// and 1. Returns their product.
inline float query_key(thread const Recent& recent, device const T* conv, int head, uint lane,
                       thread float4& q, thread float4& k) {
  q = recent.mix(conv, head * CELL + lane * 4);
  k = recent.mix(conv, (DELTA_KEYS + head) * CELL + lane * 4);
  const float3 sums = simd_sum(float3(dot(q, q), dot(k, k), dot(q, k)));
  const float2 scale = rsqrt(sums.xy + 1e-6f) * float2(rsqrt(float(CELL)), 1.0f);
  q *= scale.x;
  k *= scale.y;
  return sums.z * scale.x * scale.y;
}

// Keeps a token's inputs for the next ones. Heads with the same query and key leave those to
// the first of them.
inline void remember(device const T* inputs, device T* ring, int head, uint lane) {
  device Four* to = (device Four*)ring + lane;
  device const Four* from = (device const Four*)inputs + lane;
  const int value = (2 * DELTA_KEYS + head) * QUADS, query = head / SHARED * QUADS;
  to[value] = from[value];
  if (head % SHARED) return;
  to[query] = from[query];
  to[query + DELTA_KEYS * QUADS] = from[query + DELTA_KEYS * QUADS];
}

// A lane's quad of a head's result: y after a norm, times a gate.
inline Four finish_head(float4 y, device const T* norm, device const T* gate, uint lane) {
  const float inv = rsqrt(simd_sum(dot(y, y)) / CELL + EPS);
  const float4 weight = float4(*(device const packed_vec<T, 4>*)(norm + lane * 4));
  const float4 x = float4(((device const Four*)gate)[lane]);
#if DELTA_SIGMOID
  return Four(y * inv * weight / (1 + exp(-x)));
#else
  return Four(y * inv * weight * activate(x));
#endif
}

// What a threadgroup of delta_few has of one token.
struct Few {
  float4 query[QUADS], key[QUADS], value[QUADS], y[QUADS];
  float product, rate, fade, forget;  // product is key times query
  // For every note before it since S was last whole: its key times ours and times the query,
  // both with its weight.
  float4 known[LATE];
};

// The keys of LATE notes, for fold. Metal has no lambda expressions.
struct NotedKeys {
  device const Notes* notes;
  int first, key_head, part;
  float4 operator()(int n, int j) const {
    return notes->key[(first + n) % NOTES][key_head][part + j];
  }
};

// The same if some of them are from this step.
struct RecentKeys {
  NotedKeys noted;
  threadgroup const Few* few;
  int first;  // counted from the start of the step
  float4 operator()(int n, int j) const {
    return first + n < 0 ? noted(n, j) : float4(few[first + n].key[noted.part + j]);
  }
};

// Works notes into a lane's numbers of a row. The last of them decides how much S fades.
template <typename Key>
inline void fold(thread float4 (&s)[8], thread const float (&corrections)[LATE],
                 thread const float (&weights)[LATE], float fade, Key key) {
#pragma clang loop unroll(full)
  for (int j = 0; j < 8; j++) s[j] = fade * s[j] + corrections[LATE - 1] * key(LATE - 1, j);
  for (int n = 0; n < LATE - 1; n++) {
    const float times = corrections[n] * weights[n];
#pragma clang loop unroll(full)
    for (int j = 0; j < 8; j++) s[j] += times * key(n, j);
  }
}

// For steps with up to FEW tokens per sequence. A threadgroup is one head of one sequence. Each
// of its simdgroups takes 8 rows of S at a time, and a lane 32 numbers of a row.
//
// The last tokens may be guesses that the next step takes back. So S in memory only ever
// gets notes of earlier steps, but always LATE at once, and a token that comes after LATE new
// notes sees them worked in as well. That way the results do not depend on how the tokens
// were split into steps.
kernel void delta_few(device const T* inputs [[buffer(0)]],     // [token][CHANNELS]
                      device T* ring [[buffer(1)]],             // [state][RING][CHANNELS]
                      device const T* conv [[buffer(2)]],       // [CHANNELS][TAPS]
                      device const T* a [[buffer(3)]],          // [token][head]
                      device const T* b [[buffer(4)]],          // [token][head]
                      device const float2* decay [[buffer(5)]], // [head]
                      device const int* pos [[buffer(6)]],
                      device const int* seq [[buffer(7)]],
                      device const Use* uses [[buffer(8)]],      // [sequence]
                      device float4* states [[buffer(9)]],       // [state][head][CELL][QUADS]
                      device const T* norm [[buffer(10)]],
                      device const T* gate [[buffer(11)]],       // [token][head][CELL]
                      device T* out [[buffer(12)]],              // the same
                      device Notes* notes [[buffer(13)]],        // [state]
                      device const int2* runs [[buffer(14)]],    // first token, count
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint sgs [[simdgroups_per_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      threadgroup Few* few [[threadgroup(0)]]) {
  const int head = tg.x, key_head = head / SHARED, first = runs[tg.y].x, tokens = runs[tg.y].y;
  const int start = pos[first], state = uses[seq[first]].state, noted = uses[seq[first]].notes;
  notes += state;
  ring += ulong(state) * RING * CHANNELS;

  for (int t = sg; t < tokens; t += sgs) {
    const int tok = first + t, p = start + t, whole = p - (noted + t) % LATE;
    threadgroup Few& mine = few[t];
    const Recent recent(inputs, ring, tok, p, seq);
    float4 q, k;
    const float product = query_key(recent, conv, key_head, lane, q, k);
    mine.query[lane] = q;
    mine.key[lane] = k;
    mine.value[lane] = recent.mix(conv, (2 * DELTA_KEYS + head) * CELL + lane * 4);
    float forget = whole < start ? notes->forget[(start - 1) % NOTES][head] : 0.0f;
    for (int i = max(whole, start) - start; i <= t; i++)
      forget += forget_more(a[(first + i) * DELTA_VALUES + head], decay[head]);
    if (lane == 0) {
      mine.product = product;
      mine.rate = sigmoid(b[tok * DELTA_VALUES + head]);
      mine.fade = exp(-forget);
      mine.forget = forget;
      notes->forget[p % NOTES][head] = forget;
    }
    for (int i = whole; i < start; i++) {
      const float4 old = notes->key[i % NOTES][key_head][lane];
      const float2 sums = simd_sum(float2(dot(old, k), dot(old, q)));
      const float weight = exp(notes->forget[i % NOTES][head] - forget);
      if (lane == 0) mine.known[i - whole] = float4(sums * weight, 0.0f, 0.0f);
    }
    if (head % SHARED == 0) notes->key[p % NOTES][key_head][lane] = k;
    remember(inputs + tok * CHANNELS, ring + p % RING * CHANNELS, head, lane);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tokens > 1) {  // the notes of this step
    for (int t = sg; t < tokens; t += sgs) {
      const int whole = t - (noted + t) % LATE;  // counted from the start of the step
      threadgroup Few& mine = few[t];
      const float4 q = mine.query[lane], k = mine.key[lane];
      for (int i = max(whole, 0); i < t; i++) {
        const float4 old = few[i].key[lane];
        const float2 sums = simd_sum(float2(dot(old, k), dot(old, q)));
        const float weight = exp(few[i].forget - mine.forget);
        if (lane == 0) mine.known[i - whole] = float4(sums * weight, 0.0f, 0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int part = lane % 4 * 8;
  // The notes that go into S in memory, and the token that has LATE others right before it.
  const bool full = noted >= LATE;
  const int base = start - noted, turn = LATE - noted % LATE;
  float old_weights[LATE], weights[LATE], old_fade = 0, fade = 0;
  if (full) {
    const float last = notes->forget[(base + LATE - 1) % NOTES][head];
    old_fade = exp(-last);
    for (int n = 0; n < LATE; n++)
      old_weights[n] = exp(notes->forget[(base + n) % NOTES][head] - last);
  }
  if (turn < tokens) {
    const float last = few[turn - 1].forget;
    fade = exp(-last);
    for (int n = 0; n < LATE; n++) {
      const int i = turn - LATE + n;
      weights[n] = exp((i < 0 ? notes->forget[(start + i) % NOTES][head] : few[i].forget) - last);
    }
  }
  for (uint r = sg * 8 + lane / 4; r < CELL; r += sgs * 8) {
    device float4* mine = states + ((ulong(state) * DELTA_VALUES + head) * CELL + r) * QUADS + part;
    float4 s[8];
    float corrections[LATE];
#pragma clang loop unroll(full)
    for (int j = 0; j < 8; j++) s[j] = mine[j];
    if (full) {
      for (int n = 0; n < LATE; n++)
        corrections[n] = notes->correction[(base + n) % NOTES][head][r];
      fold(s, corrections, old_weights, old_fade, NotedKeys{notes, base, key_head, part});
#pragma clang loop unroll(full)
      for (int j = 0; j < 8; j++) mine[j] = s[j];
    }
    for (int n = 0; n < noted % LATE; n++)
      corrections[n] = notes->correction[(start - noted % LATE + n) % NOTES][head][r];
    for (int t = 0; t < tokens; t++) {
      if (t == turn)
        fold(s, corrections, weights, fade,
             RecentKeys{{notes, start + turn - LATE, key_head, part}, few, turn - LATE});
      threadgroup Few& now = few[t];
      const int count = (noted + t) % LATE;
      float2 sums = 0;  // the products of a row with k and with q
#pragma clang loop unroll(full)
      for (int j = 0; j < 8; j++)
        sums += float2(dot(s[j], now.key[part + j]), dot(s[j], now.query[part + j]));
      sums += simd_shuffle_xor(sums, 1);
      sums += simd_shuffle_xor(sums, 2);
      sums *= now.fade;
      for (int n = 0; n < count; n++) sums += corrections[n] * float2(now.known[n].xy);
      const float d = now.rate * (((threadgroup float*)now.value)[r] - sums.x);
      corrections[count] = d;
      if (part == 0) {
        ((threadgroup float*)now.y)[r] = sums.y + d * now.product;
        notes->correction[(start + t) % NOTES][head][r] = d;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int t = sg; t < tokens; t += sgs) {
    const int at = ((first + t) * DELTA_VALUES + head) * CELL;
    ((device Four*)(out + at))[lane] = finish_head(few[t].y[lane], norm, gate + at, lane);
  }
}

// The other steps need three kernels. What they hand on has the tokens of a head next to each
// other, as delta_run reads it: [head][tokens of the step]. First, everything that a token
// can work out by itself. One simdgroup per token and query.
kernel void delta_inputs(device const T* inputs [[buffer(0)]],
                         device T* ring [[buffer(1)]],
                         device const T* conv [[buffer(2)]],
                         device const T* a [[buffer(3)]],
                         device const T* b [[buffer(4)]],
                         device const float2* decay [[buffer(5)]],
                         device const int* pos [[buffer(6)]],
                         device const int* seq [[buffer(7)]],
                         device const Use* uses [[buffer(8)]],
                         device half4* keys [[buffer(9)]],  // [..][2][QUADS], queries first
                         device Four* values [[buffer(10)]],  // [..][QUADS]
                         device Gate* gates [[buffer(11)]],
                         constant int& tokens [[buffer(12)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
  const int key_head = tg.x, tok = tg.y;
  const Use use = uses[seq[tok]];
  const Recent recent(inputs, ring + ulong(use.state) * RING * CHANNELS, tok, pos[tok], seq);
  float4 q, k;
  const float match = query_key(recent, conv, key_head, lane, q, k);
  keys += (key_head * tokens + tok) * 2 * QUADS + lane;
  keys[0] = half4(q);  // no larger than 1, so half is always enough
  keys[QUADS] = half4(k);
#pragma clang loop unroll(full)
  for (int i = 0; i < SHARED; i++) {
    const int head = key_head * SHARED + i, at = head * tokens + tok;
    values[at * QUADS + lane] = Four(recent.mix(conv, (2 * DELTA_KEYS + head) * CELL + lane * 4));
    const int from = tok * DELTA_VALUES + head;
    if (lane == 0) gates[at] = make_gate(a[from], b[from], decay[head], match);
  }
  if (pos[tok] + 1 != use.keep_at) return;
  // Whoever goes on from here needs the last inputs too.
  for (int i = 1; i < TAPS; i++) {
    if (!recent.exists[i]) continue;
    const int from = pos[tok] - (TAPS - 1 - i);
    device T* to = ring + (ulong(use.keep_in) * RING + from % RING) * CHANNELS;
    for (int j = 0; j < SHARED; j++) remember(recent.from[i], to, key_head * SHARED + j, lane);
  }
}

// Then the tokens of each sequence in a step, one after the other. A simdgroup has 8 rows of
// one head's S in its registers, like in delta_few. S is factor * s, so that a token
// changes only the factor when S fades.
kernel void delta_run(device float4* states [[buffer(0)]],
                      device const half4* keys [[buffer(1)]],
                      device const T* values [[buffer(2)]],
                      device const Gate* gates [[buffer(3)]],
                      device T* y [[buffer(4)]],         // like values
                      device const int2* runs [[buffer(5)]],  // first token, count
                      device const int* pos [[buffer(6)]],
                      device const int* seq [[buffer(7)]],
                      device const Use* uses [[buffer(8)]],
                      constant int& tokens [[buffer(12)]],
                      device const Notes* notes [[buffer(13)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
  const int head = tg.x / (CELL / 8), row = tg.x % (CELL / 8) * 8 + lane / 4, part = lane % 4 * 8;
  const int first = runs[tg.y].x, count = runs[tg.y].y;
  const Use use = uses[seq[first]];
  const int keep = use.keep_at - pos[first] - 1;  // the token after which S is also kept
  states += ((ulong(use.state) * DELTA_VALUES + head) * CELL + row) * QUADS + part;
  keys += (head / SHARED * tokens + first) * 2 * QUADS + part;
  gates += head * tokens + first;
  const int at = (head * tokens + first) * CELL + row;
  float4 s[8];
  float factor = 1;
#pragma clang loop unroll(full)
  for (int j = 0; j < 8; j++) s[j] = pos[first] ? float4(states[j]) : float4(0.0f);
  notes += use.state;
  for (int from = pos[first] - use.notes; from < pos[first]; from += LATE) {
    const int to = min(from + LATE, pos[first]);
    const float forget = notes->forget[(to - 1) % NOTES][head];
#pragma clang loop unroll(full)
    for (int j = 0; j < 8; j++) s[j] *= exp(-forget);
    for (int p = from; p < to; p++) {
      const int n = p % NOTES;
      const float times = notes->correction[n][head][row] * exp(notes->forget[n][head] - forget);
#pragma clang loop unroll(full)
      for (int j = 0; j < 8; j++) s[j] += times * notes->key[n][head / SHARED][part + j];
    }
  }
  for (int t = 0; t < count; t++) {
    const Gate g = gates[t];
    factor *= g.fade;
    if (factor < 0x1p-40f) {  // before it is too small for a float
#pragma clang loop unroll(full)
      for (int j = 0; j < 8; j++) s[j] *= factor;
      factor = 1;
    }
    float4 k[8];
    float2 sums = 0;
#pragma clang loop unroll(full)
    for (int j = 0; j < 8; j++) {
      k[j] = float4(keys[(t * 2 + 1) * QUADS + j]);
      sums += float2(dot(s[j], k[j]), dot(s[j], float4(keys[t * 2 * QUADS + j])));
    }
    sums += simd_shuffle_xor(sums, 1);
    sums += simd_shuffle_xor(sums, 2);
    const float d = g.rate * (float(values[at + t * CELL]) - factor * sums.x), step = d / factor;
#pragma clang loop unroll(full)
    for (int j = 0; j < 8; j++) s[j] += step * k[j];
    if (part == 0) y[at + t * CELL] = T(factor * sums.y + d * g.match);
    if (t == keep) {
      device float4* to = states + long(use.keep_in - use.state) * (DELTA_VALUES * CELL * QUADS);
#pragma clang loop unroll(full)
      for (int j = 0; j < 8; j++) to[j] = factor * s[j];
    }
  }
#pragma clang loop unroll(full)
  for (int j = 0; j < 8; j++) states[j] = factor * s[j];
}

// Last, the norm and the gate of what the heads answered, one simdgroup per token and head.
// Nobody reads the ring any more, so it can take the last inputs of every sequence.
kernel void delta_gate(device const Four* y [[buffer(0)]],
                       device const T* norm [[buffer(1)]],
                       device const T* gate [[buffer(2)]],  // [token][head][CELL]
                       device T* out [[buffer(3)]],         // the same
                       device const T* inputs [[buffer(4)]],
                       device T* ring [[buffer(5)]],
                       device const int* pos [[buffer(6)]],
                       device const int* seq [[buffer(7)]],
                       device const Use* uses [[buffer(8)]],
                       constant int& tokens [[buffer(12)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
  const int head = tg.x, tok = tg.y, at = (tok * DELTA_VALUES + head) * CELL;
  const float4 mine = float4(y[(head * tokens + tok) * QUADS + lane]);
  ((device Four*)(out + at))[lane] = finish_head(mine, norm, gate + at, lane);
  const int later = tok + TAPS - 1;
  if (later >= tokens || seq[later] != seq[tok]) {
    ring += (ulong(uses[seq[tok]].state) * RING + pos[tok] % RING) * CHANNELS;
    remember(inputs + tok * CHANNELS, ring, head, lane);
  }
}
#endif

#endif  // !ATTENTION_ONLY

// ---------------------------------------------------------------- attention

constant constexpr int PER = HEAD_DIM / 32;  // head elements per simd lane

// Tokens of the step have places in time, height and width that are not their positions.
constant bool PLACED [[function_constant(10)]];

// Where a token is for the rotary embedding. The frequencies take turns with the three places.
inline int3 place_of(int pos, device const packed_int3* places, int tok) {
  return PLACED ? int3(places[tok]) : int3(pos);
}

// One lane's share of a head vector after optional RMS norm and rotary embedding. Models with
// BIAS have a number to add to every element instead of a norm.
inline void head_vector(device const T* v, device const T* norm, device const float* inv_freq,
                        int3 place, uint lane, thread float* out) {
  float inv = 1.0f;
#if QK_NORM
  float ss = 0;
  for (int i = 0; i < PER; i++) ss += float(v[lane * PER + i]) * float(v[lane * PER + i]);
  inv = rsqrt(simd_sum(ss) / HEAD_DIM + EPS);
#endif
  for (int i = 0; i < PER; i++) {
    const int e = lane * PER + i, half_dim = ROTARY / 2;
    const bool low = e < half_dim;
    const int o = e >= ROTARY ? e : low ? e + half_dim : e - half_dim;
    float a = float(v[e]) * inv, b = float(v[o]) * inv;
#if QK_NORM
    a *= gain(norm[e]);
    b *= gain(norm[o]);
#elif BIAS
    a += float(norm[e]);
    b += float(norm[o]);
#endif
    if (e >= ROTARY) {
      out[i] = a;
      continue;
    }
    const int f = low ? e : o;
    float cs, sn = sincos(float(PLACED ? place[f % 3] : place.x) * inv_freq[f], cs);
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
#if BIAS
                     device const T* v_bias [[buffer(9)]],
#endif
                     device const packed_int3* places [[buffer(10), function_constant(PLACED)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
  const int src = (tg.y * KV_HEADS + tg.x) * HEAD_DIM;
  const int p = pos[tg.y];
  const ulong dst = kv_offset(tables + seq[tg.y] * MAX_BLOCKS, p, tg.x) + lane * PER;
  float r[PER];
  norm += BIAS ? tg.x * HEAD_DIM : 0;
  head_vector(k + src, norm, inv_freq, place_of(p, places, tg.y), lane, r);
  v += src + lane * PER;
#if GEMMA == 4  // values have a norm without weights
  float ss = 0;
  for (int i = 0; i < PER; i++) ss += float(v[i]) * float(v[i]);
  const float inv = rsqrt(simd_sum(ss) / HEAD_DIM + EPS);
  for (int i = 0; i < PER; i++) vc[dst + i] = T(float(v[i]) * inv);
#elif BIAS
  v_bias += tg.x * HEAD_DIM + lane * PER;
  for (int i = 0; i < PER; i++) vc[dst + i] = T(float(v[i]) + float(v_bias[i]));
#else
  for (int i = 0; i < PER; i++) vc[dst + i] = v[i];
#endif
  for (int i = 0; i < PER; i++) kc[dst + i] = T(r[i]);
}

// The gate of a token's head, which follows its query.
inline device const T* gate_of(device const T* q, int tok, int head) {
  return q + ((tok * HEADS + head) * 2 + 1) * HEAD_DIM;
}

// Normalizes, rotates and scales the queries once, for either kernel below.
kernel void rotate(device const T* q [[buffer(0)]],
                   device const T* norm [[buffer(1)]],
                   device const float* inv_freq [[buffer(2)]],
                   device const int* pos [[buffer(3)]],
                   device T* out [[buffer(4)]],
                   device const packed_int3* places [[buffer(10), function_constant(PLACED)]],
                   uint2 tg [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
  const int src = (tg.y * HEADS + tg.x) * HEAD_DIM;
  float r[PER];
  norm += BIAS ? tg.x * HEAD_DIM : 0;
  const int3 place = place_of(pos[tg.y], places, tg.y);
  head_vector(q + src * (GATED ? 2 : 1), norm, inv_freq, place, lane, r);
  for (int i = 0; i < PER; i++) out[src + lane * PER + i] = T(r[i] * SCORE_SCALE);
}

// Whether these kernels only read the tokens that choose_groups chose.
constant bool CHOOSE [[function_constant(7)]];
// Some tokens of the step also see tokens after them, up to the position in `ends`.
constant bool AHEAD [[function_constant(8)]];

#if INDEX_HEADS
// In long texts, the full attention of Qwen4 only reads the groups of POOL tokens that matter
// most to a token. A smaller attention decides that: each group has the mean of its tokens'
// keys, and its score is the sum over INDEX_HEADS queries of what is positive of query . key.
// A token reads the INDEX_MOST best of the groups that are complete, and the one that is not.
constant constexpr int INDEX_DIM = 128, POOL = 4;

// A lane's part of a vector after norm and rotation, like head_vector. Metal has no lambda
// expressions, so v(e) gives its elements.
template <typename Values>
inline float4 index_vector(Values v, device const T* norm, device const float* inv_freq,
                           int3 place, uint lane) {
  constexpr int HALF = ROTARY / 2;
  float4 a, b;
  int other[4];
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; i++) {
    const int e = lane * 4 + i;
    other[i] = e >= ROTARY ? e : e < HALF ? e + HALF : e - HALF;
    a[i] = v(e);
    b[i] = v(other[i]);
  }
  const float inv = rsqrt(simd_sum(dot(a, a)) / INDEX_DIM + EPS);
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; i++) {
    const int e = lane * 4 + i;
    a[i] *= inv * float(norm[e]);
    if (e >= ROTARY) continue;
    const int f = e % HALF;
    float cs, sn = sincos(float(PLACED ? place[f % 3] : place.x) * inv_freq[f], cs);
    const float turned = b[i] * inv * float(norm[other[i]]);
    a[i] = e < HALF ? a[i] * cs - turned * sn : a[i] * cs + turned * sn;
  }
  return a;
}

struct One {
  device const T* v;
  float operator()(int e) const { return v[e]; }
};
struct Pooled {
  device const T* v[POOL];
  float operator()(int e) const {
    float sum = 0;
#pragma clang loop unroll(full)
    for (int i = 0; i < POOL; i++) sum += float(v[i][e]);
    return T(sum / POOL);
  }
};

// Makes the queries, keeps the keys, and pools those of a group with its last token. The place
// of a group is that of its first token, which may be from an earlier step.
kernel void index_tokens(device const T* made [[buffer(0)]],  // [token][queries, then key]
                         device const T* q_norm [[buffer(1)]],
                         device const T* k_norm [[buffer(2)]],
                         device const float* inv_freq [[buffer(3)]],
                         device const int* pos [[buffer(4)]],
                         device const int* seq [[buffer(5)]],
                         device const int* tables [[buffer(6)]],
                         device T* keys [[buffer(7)]],     // [block][BLOCK][INDEX_DIM]
                         device T* pools [[buffer(8)]],    // [block][BLOCK / POOL][INDEX_DIM]
                         device T* queries [[buffer(9)]],  // [token][INDEX_HEADS][INDEX_DIM]
                         device const packed_int3* places [[buffer(10), function_constant(PLACED)]],
                         device const packed_int3* group_places
                         [[buffer(11), function_constant(PLACED)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
  constexpr int WIDTH = (INDEX_HEADS + 1) * INDEX_DIM;
  const int tok = tg.y, head = tg.x, p = pos[tok];
  using Part = vec<T, 4>;
  if (head < INDEX_HEADS) {
    const float4 q = index_vector(One{made + tok * WIDTH + head * INDEX_DIM}, q_norm, inv_freq,
                                  place_of(p, places, tok), lane);
    ((device Part*)(queries + (tok * INDEX_HEADS + head) * INDEX_DIM))[lane] = Part(q);
    return;
  }
  const ulong block = tables[seq[tok] * MAX_BLOCKS + p / BLOCK];
  made += tok * WIDTH + INDEX_HEADS * INDEX_DIM;
  keys += block * BLOCK * INDEX_DIM;
  ((device Part*)(keys + p % BLOCK * INDEX_DIM))[lane] = ((device const Part*)made)[lane];
  if (p % POOL < POOL - 1) return;
  Pooled group;
#pragma clang loop unroll(full)
  for (int i = 0; i < POOL; i++) {
    const int back = POOL - 1 - i;  // earlier tokens may be from earlier steps
    const bool here = back <= tok && seq[tok - min(back, tok)] == seq[tok];
    group.v[i] = here ? made - back * WIDTH : keys + (p - back) % BLOCK * INDEX_DIM;
  }
  const int3 place = place_of(p - POOL + 1, group_places, tok);
  const float4 k = index_vector(group, k_norm, inv_freq, place, lane);
  pools += (block * (BLOCK / POOL) + p % BLOCK / POOL) * INDEX_DIM;
  ((device Part*)pools)[lane] = Part(k);
}

// Fills chosen, which has a byte per block of a token's sequence and in it a bit per group. A
// threadgroup does one token.
kernel void choose_groups(device const T* queries [[buffer(0)]],
                          device const T* pools [[buffer(1)]],
                          device const int* pos [[buffer(2)]],
                          device const int* seq [[buffer(3)]],
                          device const int* tables [[buffer(4)]],
                          device uchar* chosen [[buffer(5)]],  // [token][MAX_BLOCKS]
                          device uint* scores [[buffer(6)]],   // [threadgroup][groups]
                          constant int& first [[buffer(7)]],
                          uint tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint threads [[threads_per_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint sgs [[simdgroups_per_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          threadgroup uint4* counts [[threadgroup(0)]]) {
  constexpr int PER_BLOCK = BLOCK / POOL;
  const int tok = first + tg, p = pos[tok], groups = (p + 1) / POOL, blocks = p / BLOCK + 1;
  chosen += ulong(tok) * MAX_BLOCKS;
  if (groups <= INDEX_MOST) {
    for (int b = tid; b < blocks; b += threads) chosen[b] = 0xff;
    return;
  }
  device const int* table = tables + seq[tok] * MAX_BLOCKS;
  scores += ulong(tg) * MAX_BLOCKS * PER_BLOCK;
  float4 q[INDEX_HEADS];
#pragma clang loop unroll(full)
  for (int h = 0; h < INDEX_HEADS; h++)
    q[h] = float4(((device const vec<T, 4>*)(queries + (tok * INDEX_HEADS + h) * INDEX_DIM))[lane]);
  for (int g = sg; g < groups; g += sgs) {
    const ulong at = ulong(table[g / PER_BLOCK]) * PER_BLOCK + g % PER_BLOCK;
    const float4 k = float4(((device const vec<T, 4>*)(pools + at * INDEX_DIM))[lane]);
    float sum = 0;
#pragma clang loop unroll(full)
    for (int h = 0; h < INDEX_HEADS; h++) sum += max(0.0f, simd_sum(dot(q[h], k)));
    if (lane == 0) scores[g] = as_type<uint>(sum);  // which has the same order
  }
  threadgroup_barrier(mem_flags::mem_device);

  // The largest number that INDEX_MOST scores reach, found two bits at a time.
  uint least = 0, above = 0;  // above is how many scores pass it
  for (int shift = 30; shift >= 0; shift -= 2) {
    const uint3 tries = least + (uint3(1, 2, 3) << shift);
    uint3 count = 0;
    for (int g = tid; g < groups; g += threads) count += uint3(scores[g] >= tries);
    counts[sg] = uint4(simd_sum(count), 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint3 all = 0;
    for (uint i = 0; i < sgs; i++) all += counts[i].xyz;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int step = all.z >= INDEX_MOST ? 3 : all.y >= INDEX_MOST ? 2 : all.x >= INDEX_MOST;
    if (step < 3) above = all[step];
    least += uint(step) << shift;
  }
  // Of the scores that equal it, the first ones come in.
  const int part = (blocks + 4 * int(sgs) - 1) / (4 * int(sgs)) * 32;  // groups per simdgroup
  const int start = sg * part, stop = min(start + part, groups);
  uint same = 0;
  for (int g = start + lane; g < stop; g += 32) same += scores[g] == least;
  counts[sg].x = simd_sum(same);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint before = above;
  for (uint i = 0; i < sg; i++) before += counts[i].x;
  for (int from = start; from < min(start + part, blocks * PER_BLOCK); from += 32) {
    const int g = from + lane;
    const uint score = g < groups ? scores[g] : 0;
    const uint equal = g < groups && score == least;
    const uint rank = before + simd_prefix_exclusive_sum(equal);
    const bool in = g >= groups || score > least || (equal && rank < INDEX_MOST);
    before += simd_sum(equal);
    const uint bits = simd_or(uint(in) << lane);
    const int b = from / PER_BLOCK + lane;
    if (lane < 32 / PER_BLOCK && b < blocks) chosen[b] = bits >> (lane * PER_BLOCK);
  }
}
#endif

// The first position that a token attends to.
inline int first_seen(int pos) { return WINDOW ? max(0, pos - WINDOW + 1) : 0; }

// A running softmax for each query of a threadgroup of single-token attention. Scores
// are relative to the best one so far.
struct Running {
  float best[SHARE], total[SHARE], acc[SHARE][PER];
};

// Takes N neighbouring keys of one KV block and their values, starting at element `at`.
template <int N>
inline void attend(device const T* keys, device const T* values, ulong at,
                   thread const float (&q)[SHARE][PER], thread Running& run) {
  float k[N][PER], v[N][PER];
#pragma clang loop unroll(full)
  for (int n = 0; n < N; n++) {
#pragma clang loop unroll(full)
    for (int i = 0; i < PER; i++) {
      k[n][i] = keys[at + n * HEAD_DIM + i];
      v[n][i] = values[at + n * HEAD_DIM + i];
    }
  }
#pragma clang loop unroll(full)
  for (int r = 0; r < SHARE; r++) {
    float s[N], top = run.best[r];
#pragma clang loop unroll(full)
    for (int n = 0; n < N; n++) {
      float part = 0;
#pragma clang loop unroll(full)
      for (int i = 0; i < PER; i++) part += q[r][i] * k[n][i];
      s[n] = simd_sum(part);
      top = max(top, s[n]);
    }
    const float keep = exp(run.best[r] - top);
    run.best[r] = top;
    run.total[r] *= keep;
#pragma clang loop unroll(full)
    for (int i = 0; i < PER; i++) run.acc[r][i] *= keep;
#pragma clang loop unroll(full)
    for (int n = 0; n < N; n++) {
      const float add = exp(s[n] - top);
      run.total[r] += add;
#pragma clang loop unroll(full)
      for (int i = 0; i < PER; i++) run.acc[r][i] += add * v[n][i];
    }
  }
}

// Attention for single tokens. SHARE query heads that read the same KV head make
// one threadgroup, so each key and value is read once for all of them. The simdgroups
// take turns through the keys and keep a running softmax per query, and the partial
// results are merged at the end. A token attends to its own sequence up to
// itself, so no mask is needed.
kernel void attention(device const T* q [[buffer(0)]],
                      device const int* tokens [[buffer(1)]],
                      device const int* pos [[buffer(2)]],
                      device const int* seq [[buffer(3)]],
                      device const int* tables [[buffer(4)]],
                      device const T* kc [[buffer(5)]],
                      device const T* vc [[buffer(6)]],
                      device T* out [[buffer(7)]],
#if GATED
                      device const T* gated [[buffer(8)]],
#endif
                      device const uchar* chosen [[buffer(9), function_constant(CHOOSE)]],
#if GPT_OSS
                      device const T* sinks [[buffer(10)]],
#endif
                      device const int* ends [[buffer(11), function_constant(AHEAD)]],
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
  const int p = pos[tok], end = AHEAD ? ends[tok] : p;
  device const int* table = tables + seq[tok] * MAX_BLOCKS;
  float qv[SHARE][PER];
  Running run;
  for (int r = 0; r < SHARE; r++) {
    run.best[r] = LOWEST;
    run.total[r] = 0;
    for (int i = 0; i < PER; i++) {
      qv[r][i] = q[src + r * HEAD_DIM + lane * PER + i];
      run.acc[r][i] = 0;
    }
#if GPT_OSS
    // Every head has a sink: a score that takes its share of the softmax, for a value of zero.
    if (sg == 0) {
      run.best[r] = sinks[tg.x * SHARE + r];
      run.total[r] = 1;
    }
#endif
  }
  // With many query heads per KV head, a simdgroup waits less for memory if it reads two
  // keys at a time. With few, that costs more than it saves.
  constexpr int TURN = SHARE > 2 ? 2 : 1;
  const int first = first_seen(p);
  // Two keys must be in the same KV block, so they start at an even one.
  for (int j = first / TURN * TURN + sg * TURN; j <= end; j += sgs * TURN) {
#if INDEX_HEADS
    if (CHOOSE && !(chosen[tok * MAX_BLOCKS + j / BLOCK] >> (j % BLOCK / POOL) & 1)) continue;
#endif
    const ulong at = kv_offset(table, j, kv_head) + lane * PER;
    if (j >= first && j + TURN - 1 <= end) attend<TURN>(kc, vc, at, qv, run);
    else attend<1>(kc, vc, at + (j < first ? HEAD_DIM : 0), qv, run);
  }
  for (int r = 0; r < SHARE; r++) {
    const int at = (sg * SHARE + r) * HEAD_DIM + lane * PER;
    for (int i = 0; i < PER; i++) outs[at + i] = run.acc[r][i];
    if (lane == 0) stats[sg * SHARE + r] = float2(run.best[r], run.total[r]);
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
    v /= sum;
#if GATED
    v *= sigmoid(gate_of(gated, tok, tg.x * SHARE + r)[e % HEAD_DIM]);
#endif
    out[src + e] = T(v);
  }
}

#if TENSOR
// Attention for a run of up to 32 consecutive tokens of one sequence, on the neural
// accelerators. A threadgroup is the SHARE heads that read the same keys and values, with
// two simdgroups of 16 tokens per head. For each KV block, scores = Q x K^T, softmax
// weights in registers, then acc += weights x V.
//
// Registers are what limits this kernel. Both products are done in pieces of 16 head
// elements, so that a lane holds only 16 elements of a block at a time.
//
// Heads wider than 128 do not fit all the same. SPLIT simdgroups then take 128 elements
// each and add up their scores in threadgroup memory. Every one needs all the scores, and
// makes its elements of the result. A threadgroup is then one head with 16 tokens.
//
// Weights are relative to a reference score per token, the largest of the first
// block. Rescaling what is already summed is slow, so the reference moves only when
// a later score passes it by MARGIN, which keeps exp() well within half's range.
constant constexpr float MARGIN = 8;
constant constexpr int PIECE = 16;
constant constexpr int PART = HEAD_DIM / SPLIT;  // head elements per simdgroup
using Score = mpp::tensor_ops::matmul2d<
    mpp::tensor_ops::matmul2d_descriptor(16, BLOCK, PIECE, false, true, false, ADD_UP),
    execution_simdgroup>;
using Mix = mpp::tensor_ops::matmul2d<
    mpp::tensor_ops::matmul2d_descriptor(16, PIECE, BLOCK, false, false, false, ADD_UP),
    execution_simdgroup>;

kernel void attention_check(device uint* wrong [[buffer(0)]],
                            uint lane [[thread_index_in_simdgroup]]) {
  Score score;
  Mix mix;
  auto q = score.template get_left_input_cooperative_tensor<T, T, float>();
  auto k = score.template get_right_input_cooperative_tensor<T, T, float>();
  auto s = score.template get_destination_cooperative_tensor<decltype(q), decltype(k), float>();
  auto w = mix.template get_left_input_cooperative_tensor<T, T, float>();
  auto v = mix.template get_right_input_cooperative_tensor<T, T, float>();
  auto a = mix.template get_destination_cooperative_tensor<decltype(w), decltype(v), float>();
  wrong[lane] = !(in_order(q, 16, PIECE, lane) && in_order(k, BLOCK, PIECE, lane) &&
                  in_order(s, 16, BLOCK, lane) && in_order(w, 16, BLOCK, lane) &&
                  in_order(v, BLOCK, PIECE, lane) && in_order(a, 16, PIECE, lane));
}

// A lane's part of 16 columns: four elements from every eighth row.
template <int ROWS, typename Tensor>
inline void load_rows(device const T* from, int stride, thread Tensor& to) {
#pragma clang loop unroll(full)
  for (int r = 0; r < ROWS / 8; r++) {
    const vec<T, 4> v = *(device const vec<T, 4>*)(from + r * 8 * stride);
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) to[r * 4 + i] = v[i];
  }
}

kernel void prompt_attention(device const T* q [[buffer(0)]],
                             device const int2* runs [[buffer(1)]],  // first token, count
                             device const int* pos [[buffer(2)]],
                             device const int* seq [[buffer(3)]],
                             device const int* tables [[buffer(4)]],
                             device const T* kc [[buffer(5)]],
                             device const T* vc [[buffer(6)]],
                             device T* out [[buffer(7)]],
#if GATED
                             device const T* gated [[buffer(8)]],
#endif
                             device const uchar* chosen [[buffer(9), function_constant(CHOOSE)]],
#if GPT_OSS
                             device const T* sinks [[buffer(10)]],
#endif
                             device const int* ends [[buffer(11), function_constant(AHEAD)]],
#if SPLIT > 1
                             threadgroup float* sums [[threadgroup(0)]],
#endif
                             uint tg [[threadgroup_position_in_grid]],
                             uint tgs [[threadgroups_per_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  constexpr int STRIDE = HEADS * HEAD_DIM;
  // Threadgroups that start one after the other have the same head and different runs, so
  // they read the same keys and values at about the same time. With the heads of a run next to
  // each other, late steps of long prompts took up to a quarter longer. A grid with one
  // dimension for the runs and one for the heads did not help.
#if SPLIT > 1
  const uint n_runs = tgs / (HEADS * 2), of_run = tg / n_runs;
  const int head = of_run / 2, half_run = of_run % 2, part_at = sg * PART;
#else
  const uint n_runs = tgs / (HEADS / SHARE), of_run = tg / n_runs;
  const int head = of_run * SHARE + sg / 2, half_run = sg % 2, part_at = 0;
#endif
  const int2 run = runs[tg % n_runs];
  const int tok = run.x + half_run * 16, count = run.y - half_run * 16;
  if (count <= 0) return;
  const int kv_head = head / (HEADS / KV_HEADS);
  const int p0 = pos[tok];
  const int last = min(count, 16) - 1;  // no row sees more than this one
  const int blocks = (AHEAD ? ends[tok + last] : p0 + last) / BLOCK + 1;
  const int first = first_seen(p0) / BLOCK;
  // Every row sees all of the blocks from `whole` up to `open`.
  const int whole = (first_seen(p0 + 15) + BLOCK - 1) / BLOCK, open = ((AHEAD ? ends[tok] : p0) + 1) / BLOCK;
  device const int* table = tables + seq[tok] * MAX_BLOCKS;
  const int row = lane_row(lane), col = lane_col(lane) * 4;
  // Rows past the run hold what an earlier step left, which must not decide anything.
  const bool2 used = row + int2(0, 8) < count;

  Score score;
  Mix mix;
  auto queries = score.template get_left_input_cooperative_tensor<T, T, float>();
  auto keys = score.template get_right_input_cooperative_tensor<T, T, float>();
  auto s = score.template get_destination_cooperative_tensor<decltype(queries), decltype(keys),
                                                             float>();
  auto weights = mix.template get_left_input_cooperative_tensor<T, T, float>();
  auto values = mix.template get_right_input_cooperative_tensor<T, T, float>();
  auto part = mix.template get_destination_cooperative_tensor<decltype(weights),
                                                              decltype(values), float>();
  // The two rows of a lane, r and r + 8, take turns every four elements.
  float acc[PART / PIECE][PIECE / 2];
#pragma clang loop unroll(full)
  for (int d = 0; d < PART / 2; d++) acc[d / 8][d % 8] = 0;
  // A row may see nothing of the first block. What it then adds up is wiped by the next
  // block, whose scores are all far above LOWEST.
  float2 ref = LOWEST, total = 0;
#if GPT_OSS
  ref = float(sinks[head]);  // see attention
  total = 0.25f;  // four lanes have the same rows, and their totals are added up
#endif

  // Queries are padded, so rows past the run are safe to read. They are not stored.
  q += (tok + row) * STRIDE + head * HEAD_DIM + part_at + col;
  out += (tok + row) * STRIDE + head * HEAD_DIM + part_at + col;
  kc += part_at + col;
  vc += part_at + col;
  int turns = 0;
  for (int b = first; b < blocks; b++) {
#if INDEX_HEADS
    uint2 seen = 0;  // the groups that each row reads
    if (CHOOSE) {
      seen.x = chosen[(tok + row) * MAX_BLOCKS + b];
      seen.y = chosen[(tok + row + 8) * MAX_BLOCKS + b];
      if (!simd_any(any(used && seen != 0))) continue;
    }
#endif
    const ulong at = ((ulong(table[b]) * KV_HEADS + kv_head) * BLOCK + row) * HEAD_DIM;
#pragma clang loop unroll(full)
    for (int i = 0; i < BLOCK / 2; i++) s[i] = 0;
#pragma clang loop unroll(full)
    for (int d = 0; d < PART; d += PIECE) {
      load_rows<16>(q + d, STRIDE, queries);
      load_rows<BLOCK>(kc + at + d, HEAD_DIM, keys);
      score.run(queries, keys, s);
    }
#if SPLIT > 1
    // Two buffers in turns, so that nobody waits for the others to finish reading.
    threadgroup float* turn = sums + turns++ % 2 * SPLIT * 32 * (BLOCK / 2);
#pragma clang loop unroll(full)
    for (int i = 0; i < BLOCK / 2; i++) turn[(sg * 32 + lane) * (BLOCK / 2) + i] = s[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (int i = 0; i < BLOCK / 2; i++) {
      float sum = 0;  // in the same order everywhere, so all get the same score
#pragma clang loop unroll(full)
      for (int p = 0; p < SPLIT; p++) sum += turn[(p * 32 + lane) * (BLOCK / 2) + i];
      s[i] = sum;
    }
#endif
    if (b >= open || (WINDOW && b < whole)) {
#pragma clang loop unroll(full)
      for (int i = 0; i < BLOCK / 2; i++) {
        const int key = b * BLOCK + i / 8 * 16 + col + i % 4;
        const int p = p0 + row + i / 4 % 2 * 8;
        const int end = AHEAD ? ends[tok + row + i / 4 % 2 * 8] : p;
        if (key > end || (WINDOW && key < first_seen(p))) s[i] = LOWEST;
      }
    }
#if INDEX_HEADS
    if (CHOOSE) {
#pragma clang loop unroll(full)
      for (int i = 0; i < BLOCK / 2; i++) {
        const int key = i / 8 * 16 + col + i % 4;
        if (!(seen[i / 4 % 2] >> (key / POOL) & 1)) s[i] = LOWEST;
      }
    }
#endif
    float2 top = LOWEST;
#pragma clang loop unroll(full)
    for (int i = 0; i < BLOCK / 2; i++) top[i / 4 % 2] = max(top[i / 4 % 2], float(s[i]));
    if (b == first || simd_any(any(used && top > ref + MARGIN))) {
      // Lanes whose numbers differ in bits 0 and 3 hold the same rows.
      top = max(top, simd_shuffle_xor(top, 1));
      top = max(top, simd_shuffle_xor(top, 8));
      top = max(top, ref);
      const float2 shrink = exp(ref - top);
      ref = top;
      total *= shrink;
#pragma clang loop unroll(full)
      for (int d = 0; d < PART / 2; d++) acc[d / 8][d % 8] *= shrink[d / 4 % 2];
    }
#pragma clang loop unroll(full)
    for (int i = 0; i < BLOCK / 2; i++) {
      weights[i] = T(exp(s[i] - ref[i / 4 % 2]));
      total[i / 4 % 2] += float(weights[i]);
    }
#pragma clang loop unroll(full)
    for (int d = 0; d < PART; d += PIECE) {
      load_rows<BLOCK>(vc + at + d, HEAD_DIM, values);
#pragma clang loop unroll(full)
      for (int i = 0; i < 8; i++) part[i] = acc[d / PIECE][i];
      mix.run(weights, values, part);
#pragma clang loop unroll(full)
      for (int i = 0; i < 8; i++) acc[d / PIECE][i] = part[i];
    }
  }
  total += simd_shuffle_xor(total, 1);
  total += simd_shuffle_xor(total, 8);
#pragma clang loop unroll(full)
  for (int r = 0; r < 2; r++) {
    if (row + r * 8 >= count) continue;
#pragma clang loop unroll(full)
    for (int d = 0; d < PART / PIECE; d++) {
      vec<T, 4> v;
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; i++) {
        float x = acc[d][r * 4 + i] / total[r];
#if GATED
        x *= sigmoid(gate_of(gated, tok + row + r * 8, head)[part_at + col + d * PIECE + i]);
#endif
        v[i] = T(x);
      }
      *(device vec<T, 4>*)(out + r * 8 * STRIDE + d * PIECE) = v;
    }
  }
}
#endif

#if !ATTENTION_ONLY
// ---------------------------------------------------------------- output

// Copies rows of IN numbers.
kernel void gather(device const T* x [[buffer(0)]],
                   device const int* rows [[buffer(1)]],
                   device T* out [[buffer(2)]],
                   uint2 p [[thread_position_in_grid]]) {
  out[p.y * IN + p.x] = x[rows[p.y] * IN + p.x];
}

// Copies h for those who want the hidden states between the layers.
kernel void keep(device const T* h [[buffer(0)]],
                 device T* out [[buffer(1)]],
                 uint2 p [[thread_position_in_grid]]) {
  out[p.y * DIM * STREAMS + p.x] = h[p.y * DIM * STREAMS + p.x];
}

// Puts given vectors where the embeddings of some tokens would be.
kernel void place(device const T* given [[buffer(0)]],
                  device const int* rows [[buffer(1)]],
                  device T* h [[buffer(2)]],
                  uint2 p [[thread_position_in_grid]]) {
  const T v = given[p.y * DIM + p.x];
#pragma clang loop unroll(full)
  for (int s = 0; s < STREAMS; s++) h[(rows[p.y] * STREAMS + s) * DIM + p.x] = v;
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
      // Not in the logits themselves, as it keeps their order. tanh must stay finite.
      if (SOFTCAP > 0) v = SOFTCAP * tanh(clamp(v / SOFTCAP, -10.0f, 10.0f));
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

// ---------------------------------------------------------------- trained guesser

#if SOURCES
// Copies h beside what the other layers of the same tokens left. out starts at the first
// token's place for this layer.
kernel void keep_beside(device const T* h [[buffer(0)]],
                        device T* out [[buffer(1)]],
                        uint2 p [[thread_position_in_grid]]) {
  out[p.y * SOURCES * DIM + p.x] = h[p.y * DIM + p.x];
}

// Rounds a matrix to BITS bits, in the same format as the model's. A thread does one group.
kernel void quantize(device const bfloat* from [[buffer(0)]],
                     device uchar* w [[buffer(1)]],
                     device T* scales [[buffer(2)]],
                     device T* biases [[buffer(3)]],
                     uint2 p [[thread_position_in_grid]]) {
  const ulong group = ulong(p.y) * (IN / GROUP) + p.x;
  from += group * GROUP;
  w += group * (GROUP * BITS / 8);
  float least = from[0], most = least;
  for (int i = 1; i < GROUP; i++) {
    least = min(least, float(from[i]));
    most = max(most, float(from[i]));
  }
  constexpr int LEVELS = (1 << BITS) - 1;
  // Rounded first, so that the weights make up for it.
  const T bias = T(least), scale = T(max((most - least) / LEVELS, 1e-7f));
  scales[group] = scale;
  biases[group] = bias;
  for (int i = 0; i < GROUP; i += 8 / BITS) {
    uint packed = 0;
    for (int j = 0; j < 8 / BITS; j++) {
      const float q = rint(precise::divide(float(from[i + j]) - float(bias), float(scale)));
      packed |= uint(clamp(q, 0.0f, float(LEVELS))) << (j * BITS);
    }
    w[i * BITS / 8] = uchar(packed);
  }
}

// Mixes every token with the one before it, in place. How much of each depends on the
// element (base) and on the token (factors, one per MIXED elements). Both have a part for
// what goes into attention or the MLP, and one for what comes out of it.
constant constexpr int MIXED = 16;
struct Mixing { int part, tokens; };
kernel void mix_tokens(device T* x [[buffer(0)]],
                       device const T* factors [[buffer(1)]],  // [token][part][2][DIM / MIXED]
                       device const T* base [[buffer(2)]],     // [part][2][DIM]
                       constant Mixing& use [[buffer(3)]],
                       uint d [[thread_position_in_grid]]) {
  constexpr int GROUPS = DIM / MIXED;
  base += use.part * 2 * DIM + d;
  factors += use.part * 2 * GROUPS + d / MIXED;
  for (int t = use.tokens - 1; t >= 0; t--) {  // the last one first, as it reads the others
    device const T* f = factors + t * 4 * GROUPS;
    float mixed = (float(base[0]) + float(f[0])) * float(x[t * DIM + d]);
    if (t) mixed += (float(base[DIM]) + float(f[GROUPS])) * float(x[(t - 1) * DIM + d]);
    x[t * DIM + d] = T(mixed);
  }
}

// The BEST tokens with the largest logits of a row, from the best one on. The largest of what
// each thread sees has at least BEST others like it, so nothing below the last of those counts.
constant constexpr int BEST = 16, LISTED = 1024;
kernel void best_tokens(device const T* logits [[buffer(0)]],
                        device int* tokens [[buffer(1)]],    // [row][BEST]
                        device float* scores [[buffer(2)]],  // [row][BEST]
                        uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint threads [[threads_per_threadgroup]],
                        threadgroup float* tops [[threadgroup(0)]],     // [threads]
                        threadgroup float2* list [[threadgroup(1)]],    // [LISTED]
                        threadgroup atomic_uint* shared [[threadgroup(2)]]) {
  logits += ulong(row) * VOCAB;
  float top = LOWEST;
  for (int i = tid; i < VOCAB; i += threads) top = max(top, float(logits[i]));
  tops[tid] = top;
  if (tid == 0) {
    atomic_store_explicit(&shared[0], 0, memory_order_relaxed);
    atomic_store_explicit(&shared[1], as_type<uint>(LOWEST), memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int before = 0;
  for (uint i = 0; i < threads; i++) before += tops[i] > top || (tops[i] == top && i < tid);
  if (before == BEST - 1)
    atomic_store_explicit(&shared[1], as_type<uint>(top), memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float least = as_type<float>(atomic_load_explicit(&shared[1], memory_order_relaxed));
  if (top >= least)
    for (int i = tid; i < VOCAB; i += threads) {
      if (float(logits[i]) < least) continue;
      const uint at = atomic_fetch_add_explicit(&shared[0], 1, memory_order_relaxed);
      if (at < LISTED) list[at] = float2(logits[i], i);  // a token fits into a float
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint count = min(atomic_load_explicit(&shared[0], memory_order_relaxed), uint(LISTED));
  for (uint i = tid; i < count; i += threads) {
    const float2 mine = list[i];
    int rank = 0;
    for (uint j = 0; j < count && rank < BEST; j++)
      rank += list[j].x > mine.x || (list[j].x == mine.x && list[j].y < mine.y);
    if (rank >= BEST) continue;
    tokens[row * BEST + rank] = int(mine.y);
    scores[row * BEST + rank] = mine.x;
  }
}
#endif
#endif
