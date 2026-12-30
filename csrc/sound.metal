// Metal kernels for the part of Gemma 4 E2B and E4B that hears sound: a conformer, in which every
// token sees itself and the WINDOW - 1 before it.
//
// Python puts this behind vision.metal, whose definitions and products it shares, and defines
// before both:
//   WINDOW   tokens that a token sees
//   TAPS     tokens that the convolution of a layer reads
//
// How things lie in memory:
//   stream   [tokens][DIM], in 32 bits
//   made     [tokens][outputs], what products make

constant int ENDS [[function_constant(4)]];  // it is the end of a layer

// Adds what a part of a layer made to the stream, and prepares what the next one reads:
//   stream += norm(made) * after * factor, or only made if ADDS is 2
//   stream = norm(stream) * last, if ENDS
//   x = norm(stream) * before
// A threadgroup is a token.
kernel void step(device float4* stream [[buffer(0)]],
                 device const vec<T, 4>* made [[buffer(1)]],  // only read if ADDS
                 device const float4* after [[buffer(2)]],
                 device const float4* last [[buffer(3)]],
                 device const float4* before [[buffer(4)]],
                 device vec<T, 4>* x [[buffer(5)]],
                 constant int* c [[buffer(6)]],  // the ranges of made and x, and the factor
                 uint tok [[threadgroup_position_in_grid]],
                 uint tid [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]],
                 uint sgs [[simdgroups_per_threadgroup]],
                 threadgroup float* shared [[threadgroup(0)]]) {
  const ulong at = ulong(tok) * (DIM / 4) + tid;
  float4 h = stream[at];
  if (ADDS) {
    float4 v = clip(float4(made[at]), c);
    if (ADDS == 1)
      v *= rsqrt(together(dot(v, v), sg, sgs, shared) / DIM + EPS) * after[tid] *
           as_type<float>(c[4]);
    h += v;
  }
  if (ENDS) h *= rsqrt(together(dot(h, h), sg, sgs, shared) / DIM + EPS) * last[tid];
  if (ADDS || ENDS) stream[at] = h;
  h *= rsqrt(together(dot(h, h), sg, sgs, shared) / DIM + EPS) * before[tid];
  x[at] = vec<T, 4>(clip(h, c + 2));
}

inline float4 swish(float4 x) { return x / (1.0f + exp(-x)); }

kernel void bend(device vec<T, 4>* x [[buffer(0)]],
                 constant int* c [[buffer(1)]],  // count, and the ranges before and after
                 uint i [[thread_position_in_grid]]) {
  if (int(i) < c[0]) x[i] = vec<T, 4>(clip(swish(clip(float4(x[i]), c + 1)), c + 3));
}

// The first half of what a product made, gated by the second. Then every element is mixed with
// those of the tokens before it, and x = swish(norm(mixed) * scale). A threadgroup is a token.
kernel void convolve(device const vec<T, 4>* made [[buffer(0)]],  // [tokens][2 * DIM]
                     device const float4* taps [[buffer(1)]],     // [TAPS][DIM], the last is now
                     device const float4* scale [[buffer(2)]],
                     device vec<T, 4>* x [[buffer(3)]],
                     constant int* c [[buffer(4)]],  // the ranges of made and x
                     uint tok [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint sgs [[simdgroups_per_threadgroup]],
                     threadgroup float* shared [[threadgroup(0)]]) {
  constexpr int WIDTH = DIM / 4;
  float4 h = 0;
  for (int i = max(0, TAPS - 1 - int(tok)); i < TAPS; i++) {
    device const vec<T, 4>* row = made + (ulong(tok) + i - (TAPS - 1)) * 2 * WIDTH + tid;
    const float4 gate = clip(float4(row[WIDTH]), c);
    h += clip(float4(row[0]), c) / (1.0f + exp(-gate)) * taps[i * WIDTH + tid];
  }
  h *= rsqrt(together(dot(h, h), sg, sgs, shared) / DIM + EPS) * scale[tid];
  x[ulong(tok) * WIDTH + tid] = vec<T, 4>(clip(swish(h), c + 2));
}

// One head of a token looks at WINDOW tokens. Keys get a vector for how far away they are, and
// scores stay between -CAP and CAP. A threadgroup is one simdgroup.
constant constexpr float CAP = 50;

kernel void listen(device const vec<T, 4>* q [[buffer(0)]],  // [tokens][HEADS][HEAD]
                   device const vec<T, 4>* k [[buffer(1)]],
                   device const vec<T, 4>* v [[buffer(2)]],
                   device const float4* scale [[buffer(3)]],  // of queries
                   device const float4* far [[buffer(4)]],    // [WINDOW][HEADS][HEAD]
                   device vec<T, 4>* out [[buffer(5)]],
                   constant int* c [[buffer(6)]],  // the ranges of q, k, v and out, and k's scale
                   uint2 tg [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
  constexpr int SIZE = HEAD / 4, ROW = HEADS * SIZE;
  const int tok = tg.x, first = tg.y * SIZE + lane;
  if (int(lane) >= SIZE) return;
  const float4 query = clip(float4(q[ulong(tok) * ROW + first]), c) * scale[lane];
  const int count = min(WINDOW, tok + 1);
  float scores[WINDOW], top = LOWEST;
  for (int d = 0; d < count; d++) {
    const float4 key = clip(float4(k[ulong(tok - d) * ROW + first]), c + 2);
    const float s = simd_sum(dot(query, key * as_type<float>(c[8]) + far[d * ROW + first]));
    scores[d] = CAP * tanh(s / CAP);
    top = max(top, scores[d]);
  }
  float4 sum = 0;
  float total = 0;
  for (int d = 0; d < count; d++) {
    const float weight = exp(scores[d] - top);
    total += weight;
    sum += weight * clip(float4(v[ulong(tok - d) * ROW + first]), c + 4);
  }
  out[ulong(tok) * ROW + first] = vec<T, 4>(clip(sum / total, c + 6));
}
