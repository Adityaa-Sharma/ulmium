#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "engine.h"
#include "ggml.h"

namespace {

thread_local std::string g_error;

int fail(const std::string& message) {
  g_error = message;
  return -1;
}

std::string describe(NSError* error) {
  return error ? std::string(error.localizedDescription.UTF8String) : "unknown error";
}

struct Span {
  id<MTLBuffer> buffer = nil;
  uint64_t offset = 0;
};

struct File {
  std::string path;
  uint64_t size = 0, data_start = 0;
  void* map = nullptr;  // null when tensors must be copied into their buffers
  size_t map_size = 0;
  int fd = -1;  // if it has tables
};

struct Tensor {
  int file = 0;
  uint64_t offset = 0, size = 0;  // in the file
  Span span;
};

// What the kernels of a matrix depend on besides its size, in any combination.
enum Variant { kOtherBits = 1, kSymmetric = 2 };

struct Linear {
  Span weight, scales, biases;
  int in = 0, out = 0;
  int bits = 0, variant = 0;
  int count = 1;  // matrices of this size in the tensors, one per expert
  bool direct = false;  // its small tiles need no group sums
  bool exact = false;  // qmv and qmm_exact add up integers
  id<MTLComputePipelineState> round_exact = nil, qmm_exact = nil;  // for 3 to 8 tokens
  id<MTLComputePipelineState> qmv[6] = {}, qmm = nil;  // qmv for 1 to 6 tokens
  // Neural accelerator kernels: tiles of 8, 16 and 32 tokens, and 2x2 tiles of 32.
  id<MTLComputePipelineState> group_sums = nil, tile[3] = {}, block = nil;
  int parts[3] = {};  // simdgroups per tile
  // The same product with 8-bit activations, and the scales and biases it reads.
  id<MTLComputePipelineState> round_input = nil, int8 = nil;
  id<MTLBuffer> int8_table = nil;
};

// How the 8-bit products use a matrix: not at all, by itself, or in mlp_int8.
enum Int8 { kNever, kAlone, kMlp };

// Mixes the streams of a token for a part of a layer, see add_streams in kernels.metal.
struct Streams {
  Span norm;
  Linear down, up;
};

// What a layer looks the last tokens up with.
struct Lookup {
  Linear key, value;
  Span query_norm, key_norm, made_norm, conv;
  id<MTLBuffer> ring = nil;  // per state
};

struct Layer {
  Linear q, k, v, o;
  Linear gate, up, down;                               // the plain MLP, if there is one
  Linear router, expert_gate, expert_up, expert_down;  // the experts, if there are any
  Span attention_norm, mlp_norm, q_norm, k_norm;
  Span o_bias, sinks, router_bias;  // in gpt-oss
  Span q_bias, k_bias, v_bias;  // instead of the norms of queries and keys, in some models
  // Only in Gemma: norms for what each part of the layer made and for what the router and
  // the experts read, and scales for the experts' shares and for the layer.
  Span after_attention, after_plain, after_experts, after_mlps, router_norm, expert_norm;
  Span expert_scales, scale;
  id<MTLBuffer> keys = nil, values = nil;
  int source = -1;  // the layer whose keys and values this one reads, if not its own
  // Only in the smallest Gemma 4 models: what the layer does with inputs of its own.
  Linear input_gate, input_up;
  Span after_input;
  // Linear attention has these instead of q, k, v and the KV cache: what goes into its
  // convolution, the gate for what its heads make, and how much they forget and learn.
  Linear inputs, head_gate, fade, rate;
  Span conv, head_norm;
  id<MTLBuffer> decay = nil, states = nil, ring = nil, notes = nil;
  id<MTLBuffer> share = nil;  // a vector that weighs the plain MLP beside the experts, if any
  Streams before_attention, before_mlps;  // instead of norms, with several streams
  // The small attention that picks what the full one reads: its queries and keys in one
  // matrix, and next to the KV cache its keys and their means.
  Linear index;
  Span index_q_norm, index_k_norm;
  id<MTLBuffer> index_keys = nil, index_pools = nil;
  int kind = 0;               // of attention, or -1 for linear attention

  // Everything that may have an 8-bit table.
  std::vector<Linear*> matrices() {
    return {&q,    &k,  &v,    &o,           &inputs,    &head_gate, &index,
            &gate, &up, &down, &expert_gate, &expert_up, &expert_down};
  }
};

// A kind of attention, with kernels compiled for its sizes.
struct Attention {
  ulm_attention c;
  id<MTLLibrary> library;
  id<MTLBuffer> inv_freq;
  id<MTLComputePipelineState> kv_write, rotate, single, prompt = nil;
  id<MTLComputePipelineState> single_chosen = nil, prompt_chosen = nil;  // after choose_groups
  id<MTLComputePipelineState> single_ahead = nil, prompt_ahead = nil;  // see ulm_submit's ends
  id<MTLComputePipelineState> write_placed = nil, rotate_placed = nil;  // and its places
  int share = 1;  // query heads per threadgroup
  int split = 1;  // simdgroups per query in the prompt kernel
  int sgs = 16;   // simdgroups per threadgroup of the single-token kernel
  int sgs_ahead = 16;  // and of single_ahead
  int heads = 0;
  bool gated = false;
};

// What a layer of the guesser has besides attention and an MLP, see mix_tokens.
struct Mixer {
  Linear factors;
  Span base;
};

// Everything the CPU writes for a step or reads back from it.
struct Slot {
  id<MTLBuffer> tokens, pos, seq, tables, out_rows, samples, out, logits;
  id<MTLCommandBuffer> commands = nil;
  id<MTLBuffer> hidden_rows, hidden;
  id<MTLBuffer> singles, runs;  // how attention splits the step
  id<MTLBuffer> states, stretches;  // of each sequence, for linear attention
  int n_out = 0, n_hidden = 0, n_singles = 0, n_runs = 0, n_stretches = 0;
  int few = 0;  // the most tokens of a sequence, if that is few and no state has to be kept
  bool long_singles = false;  // whether they have many tokens before them
  bool several = false;       // whether a sequence has several tokens
  bool chooses = false;       // whether a token has more before it than full attention reads
  // Made when first needed.
  id<MTLBuffer> given = nil, given_rows = nil, ahead_ends = nil, places = nil, group_places = nil;
  int n_given = 0;
  bool ahead = false;  // whether a token sees others after it
  bool placed = false;  // whether places is in use
  id<MTLBuffer> looked = nil;  // the rows of its tokens
  uint64_t looked_up = 0;      // the event has this value once they are there
  std::atomic<bool> lost{false};  // could not read them
  // The tokens that something is read of, if layers with a KV cache of their own see more, or -1.
  int n_kept = -1;
  id<MTLBuffer> kept;  // their rows
};

// From this many tokens, tiles beat matrix-vector products: kTensorThreshold for
// qmm_tensor, kDirectThreshold for qmm_direct, kMatrixThreshold without accelerators.
constexpr int kTensorThreshold = 5, kDirectThreshold = 4, kMatrixThreshold = 21;
constexpr int kExactThreshold = 3;  // for qmm_exact
// Steps of up to this many tokens round like single ones, if a sequence has several of them:
// kExactTokens where qmv adds up integers, and kSafeTokens otherwise.
constexpr int kExactTokens = 8, kSafeTokens = 6;
constexpr int kSums = 24;  // simdgroups of qmm_exact
// Narrower models than this use qmm_direct for steps of up to kDirectTokens tokens. On an
// M6 it is 3 to 4% faster per step at a width of 1024, but up to 4% slower at 2560.
constexpr int kDirectWidth = 2048, kDirectTokens = 16;
// Attention takes this many consecutive tokens of a sequence as one tile.
constexpr int kRun = 32, kMinRun = 8;
// Elements that share a factor in mix_tokens.
constexpr int kMixed = 16;

// Single tokens that attend at the same time, if they have this many before them on average.
// With more, the GPU's caches probably lose keys and values before every head has read them.
constexpr int kOpen = 4, kOpenLong = 512;

// The size of a head in linear attention, and the tokens its convolution covers.
constexpr int kCell = 128, kTaps = 4;
// Steps with at most kFew tokens per sequence write a state only every kLate tokens, see
// kernels.metal. Until then they need the notes of so many tokens.
constexpr int kLate = 8, kFew = 8, kNotes = kLate - 1 + 2 * kFew, kRing = kTaps - 1 + kFew;
// Tokens that the convolution of lookups needs from before a step, per step of its own, and the
// tokens before it whose ids a state remembers.
constexpr int kLongestRow = 4096;  // bytes of a row that is looked up in a GGUF file
constexpr int kLookTaps = 4, kSaid = 16;
// Groups of tokens that selective attention picks, the size of its heads, and how many tokens
// pick at the same time, as each needs a score for every group.
constexpr int kPool = 4, kIndexDim = 128, kChoosers = 64;
constexpr int kFewBytes = 4 * kCell * 4 + 16 + kLate * 16;  // struct Few

// Steps with at least this many tokens round their activations to 8 bits. With fewer, the
// 16-bit kernels are as fast.
constexpr int kInt8Threshold = 33;

// A tile of an expert has up to this many tokens: 1 when the step has a single token, 4 in
// other steps, and 64 in large ones that go to the neural accelerators.
constexpr int kPairs[3] = {1, 4, 64};
// Outputs of a threadgroup of expert_in and expert_out for such a tile.
constexpr int kInnerOuts[3] = {2, 8, 64}, kOuterOuts[3] = {8, 8, 64};

// Simdgroups that share one tile of 8, 16 or 32 tokens. More of them read the weights
// faster, until their sums no longer fit in the 32 KB of threadgroup memory.
constexpr int kParts[3] = {24, 16, 4};
// Steps with at least this many tokens read the MXFP4 weights of experts on the accelerators.
constexpr int kTinyThreshold = 33;
constexpr int kTinyGroup = 32;  // weights with the same scale in MXFP4

// Large products go through their outputs in strips of this many threadgroups.
constexpr int kStrip = 8;

// macOS lets go of idle memory within seconds, and the next step then waits about
// 50 ms for it. So the request for it is repeated until this long after the last step.
constexpr uint64_t kRefresh = NSEC_PER_SEC / 2, kKeepWarm = 180 * NSEC_PER_SEC;

// Tiles may touch rows past the last token, so per-token buffers are padded.
constexpr uint64_t padded(uint64_t rows) { return (rows + 63) / 64 * 64; }

int max_threads(id<MTLComputePipelineState> p) { return (int)p.maxTotalThreadsPerThreadgroup; }

// The compiler may allow a kernel fewer threads than it was written for, and running it with
// more is undefined. Says so if there are too few, and returns whether there are enough.
// Whether a kernel reads the weights of experts, which can have a library of their own.
bool is_expert_kernel(const char* name) {
  return (!strncmp(name, "expert_", 7) && strcmp(name, "expert_sum")) || !strcmp(name, "tiny_check");
}

bool report_threads(bool enough, const char* what, const char* instead) {
  if (!enough)
    fprintf(stderr, "ulmium: this GPU runs too few threads for the %s kernels, using the %s\n",
            what, instead);
  return enough;
}

}  // namespace

// The trained guesser. The keys and values that it makes of the text are in the model's KV
// blocks, as if these were more of its layers. So it knows as much as the model does.
struct Guesser {
  std::vector<Layer> layers;
  std::vector<Mixer> attention, mlp;
  Linear fuse, choose;  // makes one vector of what the sources left, and for its tokens
  Span fused_norm, final_norm;
  id<MTLComputePipelineState> keep, mix, best;
  id<MTLBuffer> seen, fused, context;  // of the step's tokens
  id<MTLBuffer> factors, last, logits, tokens, scores, vectors, rows;
  id<MTLBuffer> ends;  // up to where its tokens see: all of them see each other
  Slot slot;
};

struct ulm_engine {
  ulm_config c;
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  id<MTLLibrary> library;
  id<MTLLibrary> other_library = nil;   // for matrices with other_bits, if there are any
  id<MTLLibrary> expert_library = nil;  // if those of the experts have another format
  bool tiny = false;                    // whether large steps read those on the accelerators
  id<MTLBuffer> no_bias = nil;          // zeros for what an MLP made, which has its bias already
  id residency = nil;
  dispatch_queue_t refresh_queue = nil;
  dispatch_source_t refresh = nil;
  std::atomic<uint64_t> last_step{0};
  std::atomic<bool> resting{false};  // the refresh timer has stopped
  std::vector<id<MTLBuffer>> resident;
  std::vector<id<MTLBuffer>> loading;  // only needed until the 8-bit tables exist
  std::vector<id<MTLBuffer>> unrounded;  // the guesser's matrices, until they are quantized
  std::vector<File> files;
  std::map<std::string, Tensor> tensors;
  std::set<std::string> symmetric;  // matrices without biases
  std::map<std::string, id<MTLComputePipelineState>> pipelines;
  id<MTLComputePipelineState> place = nil;
  id<MTLComputePipelineState> embed, norm, add_norm, swiglu, gather, sample;
  id<MTLComputePipelineState> add_attention = nil, add_mlps = nil;  // Gemma's norms
  id<MTLComputePipelineState> add_shared = nil;  // the norm after experts and a plain MLP
  // Linear attention for steps with one token per sequence, and its three parts for others.
  id<MTLComputePipelineState> delta_few = nil, delta_inputs = nil, delta_run = nil,
                              delta_gate = nil;
  int delta_sgs = 16;  // simdgroups per threadgroup of delta_few
  Attention attention[ULM_KINDS + 1];  // the last one is the guesser's
  Guesser guesser;
  bool prompt_attention = false;  // every kind has its prompt kernel
  std::vector<Layer> layers;
  // Tokens that each state of linear attention holds without notes, and with them.
  std::vector<int> whole, ends;
  id<MTLComputePipelineState> mlp_int8[2][2] = {};  // for layers with a source, symmetric weights
  // For models with experts, with kernels for each tile size in kPairs.
  id<MTLComputePipelineState> route = nil, expert_sum = nil;
  id<MTLComputePipelineState> expert_in[4][3] = {}, expert_out[4][3] = {};  // by Variant
  Linear embedding, head;
  // What makes the inputs that every layer has of its own, and those of the step.
  Linear input_table, project_inputs;
  Span inputs_norm;
  id<MTLComputePipelineState> make_inputs = nil, gate_input = nil, gather_inputs = nil;
  id<MTLBuffer> layer_inputs;
  // The step as the layers without a KV cache see it: only the tokens that something is read of.
  // These buffers trade places with h, x and layer_inputs then.
  Slot late[ULM_SLOTS];
  id<MTLBuffer> late_h, late_x, late_inputs;
  id<MTLComputePipelineState> keep = nil;
  id<MTLBuffer> trace = nil;  // h before every layer and after the last, if asked for
  Span final_norm;
  Streams mixer;  // instead of it
  id<MTLComputePipelineState> add_streams[3] = {}, squeeze = nil, mix_streams = nil;
  id<MTLBuffer> wide, squeezed, low, opened, stream_shares;
  id<MTLComputePipelineState> dense_router[2] = {};  // for 1 and 4 tokens
  id<MTLComputePipelineState> index_tokens = nil, index_placed = nil, choose_groups = nil;
  id<MTLBuffer> index_made, index_queries, chosen, group_scores;
  // Lookups run one after the other in the order of the steps. The GPU waits for the event.
  Lookup lookup;
  id<MTLComputePipelineState> look_up = nil, gate_lookups = nil, convolve_lookups = nil,
                              keep_lookups = nil;
  id<MTLBuffer> found;
  dispatch_queue_t lookups = nil;
  id<MTLSharedEvent> looked = nil;
  uint64_t last_lookup = 0;
  struct Table {
    int fd[3] = {};          // the files with its weights, scales and biases
    uint64_t parts[3] = {};  // and where they are
    int ggml = -1;           // or else the type of its rows in a GGUF file, which has all in one
  };
  std::vector<Table> tables;
  struct GgmlTable {
    int file, type, in;
    uint64_t offset, rows;
  };
  std::map<std::string, GgmlTable> ggml_tables;  // the same by name, until they are found
  std::vector<std::array<int32_t, kSaid>> said;  // the last tokens of each state, by position
  // up becomes the input of the down product, in 16 bits or rounded to 8.
  id<MTLBuffer> h, x, q, rotated, k, v, a, d, gate, up, last, sums;
  bool exact = false;  // small steps add up integers
  id<MTLBuffer> exact_codes, exact_steps;  // what qmm_exact reads, or nil without it
  // For linear attention: what decides how much each head forgets and learns, the values,
  // and the resulting factors. The rest of it uses the memory of ordinary attention.
  id<MTLBuffer> fades, rates, cells, gates;
  // Activations rounded to 8 bits, and a scale and a sum per group of them and of up.
  id<MTLBuffer> rounded, steps, mlp_steps;
  // The router's scores, and each pair of token and expert: its share of the result, its
  // place in a tile, the input of its down product, and what the expert made. The GPU writes
  // the size of its own work.
  id<MTLBuffer> scores, shares, pairs, tiles, grids, inner, inner_steps, made;
  // What the router and the experts read and make. These are x, sums, rounded, steps and d,
  // unless a plain MLP runs at the same time.
  id<MTLBuffer> router_x, router_sums, expert_x, expert_rounded, expert_steps, mixed;
  bool tensor = false, has_accelerators = false;
  bool direct = false;  // small tiles of 4-bit weights need no group sums
  bool several = false;  // a sequence has several tokens in the step that is encoded now
  Slot slots[ULM_SLOTS];
  int next_slot = 0;
  int previous_slot = 0;
  std::string device_name;

  // Those of the model and then those of its guesser.
  std::vector<Layer*> all_layers() {
    std::vector<Layer*> all;
    for (Layer& l : layers) all.push_back(&l);
    for (Layer& l : guesser.layers) all.push_back(&l);
    return all;
  }

  id<MTLBuffer> allocate(uint64_t bytes) {
    id<MTLBuffer> b = [device newBufferWithLength:MAX(bytes, 16ull)
                                          options:MTLResourceStorageModeShared];
    if (b) resident.push_back(b);
    return b;
  }

  id<MTLComputePipelineState> build(id<MTLLibrary> from, const char* name,
                                    MTLFunctionConstantValues* values, bool choose = false,
                                    bool ahead = false, bool placed = false) {
    [values setConstantValue:&choose type:MTLDataTypeBool atIndex:7];
    [values setConstantValue:&ahead type:MTLDataTypeBool atIndex:8];
    [values setConstantValue:&placed type:MTLDataTypeBool atIndex:10];
    NSError* error = nil;
    id<MTLFunction> f = [from newFunctionWithName:@(name) constantValues:values error:&error];
    id<MTLComputePipelineState> p =
        f ? [device newComputePipelineStateWithFunction:f error:&error] : nil;
    if (!p) fail(std::string("cannot build kernel ") + name + ": " + describe(error));
    return p;
  }

  // The arguments up to tables become function constants 0 to 6.
  id<MTLComputePipelineState> pipeline(const char* name, int in = 0, int out = 0, bool add = false,
                                       int sg_rows = 1, int sg_cols = 1, int parts = 1,
                                       bool tables = false, int variant = 0) {
    const bool symmetric = variant & kSymmetric;
    std::string key = std::string(name) + ":" + std::to_string(in) + ":" + std::to_string(out) +
                      ":" + std::to_string(add) + ":" + std::to_string(tables) + ":" +
                      std::to_string((sg_rows * 8 + sg_cols) * 32 + parts) + ":" +
                      std::to_string(variant);
    auto it = pipelines.find(key);
    if (it != pipelines.end()) return it->second;
    MTLFunctionConstantValues* values = [MTLFunctionConstantValues new];
    [values setConstantValue:&in type:MTLDataTypeInt atIndex:0];
    [values setConstantValue:&out type:MTLDataTypeInt atIndex:1];
    [values setConstantValue:&add type:MTLDataTypeBool atIndex:2];
    [values setConstantValue:&sg_rows type:MTLDataTypeInt atIndex:3];
    [values setConstantValue:&sg_cols type:MTLDataTypeInt atIndex:4];
    [values setConstantValue:&parts type:MTLDataTypeInt atIndex:5];
    [values setConstantValue:&tables type:MTLDataTypeBool atIndex:6];
    [values setConstantValue:&symmetric type:MTLDataTypeBool atIndex:9];
    id<MTLComputePipelineState> p =
        build(variant & kOtherBits                       ? other_library
              : expert_library && is_expert_kernel(name) ? expert_library
                                                         : library,
              name, values);
    if (p) pipelines[key] = p;
    return p;
  }

  // The GPU does not check bounds, so a tensor of the wrong size must be caught here.
  bool find(const std::string& name, uint64_t bytes, Span& span) {
    auto it = tensors.find(name);
    if (it == tensors.end() || it->second.size != bytes) {
      fail((it == tensors.end() ? "missing tensor " : "wrong size of tensor ") + name);
      return false;
    }
    span = it->second.span;
    return true;
  }

  // The bits of a matrix with so many weights, which its size tells.
  int bits_of(const std::string& name, uint64_t weights) {
    auto it = tensors.find(name + ".weight");
    const bool other = it != tensors.end() && it->second.size == weights * c.other_bits / 8;
    return other ? c.other_bits : c.bits;
  }

  bool find(const std::string& name, int in, int out, Linear& l) {
    const uint64_t rows = (uint64_t)l.count * out, scales = rows * (in / c.group) * 2;
    l.in = in;
    l.out = out;
    l.bits = bits_of(name, rows * in);
    l.variant = (l.bits != c.bits ? kOtherBits : 0) | (symmetric.count(name) ? kSymmetric : 0);
    return find(name + ".weight", rows * in * l.bits / 8, l.weight) &&
           find(name + ".scales", scales, l.scales) &&
           (l.variant & kSymmetric || find(name + ".biases", scales, l.biases));
  }

  // Reads numbers of the checkpoint on the CPU: 32-bit ones, or 16-bit ones of its own type.
  bool read(const std::string& name, int count, std::vector<float>& to) {
    auto it = tensors.find(name);
    const bool wide = it != tensors.end() && it->second.size == (uint64_t)count * 4;
    Span span;
    if (!find(name, (uint64_t)count * (wide ? 4 : 2), span)) return false;
    const char* from = (const char*)span.buffer.contents + span.offset;
    to.resize(count);
    for (int i = 0; i < count; i++) {
      uint32_t bits = 0;
      _Float16 half;
      if (wide) memcpy(&to[i], from + i * 4, 4);
      else if (c.bfloat) memcpy((char*)&bits + 2, from + i * 2, 2), memcpy(&to[i], &bits, 4);
      else memcpy(&half, from + i * 2, 2), to[i] = half;
    }
    return true;
  }

  // Unpacks a quantized matrix with a single row.
  id<MTLBuffer> read_row(const std::string& name, int in) {
    const int bits = bits_of(name, in);
    Span weight;
    std::vector<float> scales, biases;
    if (!find(name + ".weight", (uint64_t)in * bits / 8, weight) ||
        !read(name + ".scales", in / c.group, scales) ||
        !(symmetric.count(name) || read(name + ".biases", in / c.group, biases)))
      return nil;
    if (symmetric.count(name))
      for (float scale : scales) biases.push_back(-(1 << (bits - 1)) * scale);
    id<MTLBuffer> row = allocate(in * sizeof(float));
    const uint8_t* from = (const uint8_t*)weight.buffer.contents + weight.offset;
    for (int i = 0; i < in; i++) {
      const int q = bits == 8 ? from[i] : from[i / 2] >> i % 2 * 4 & 15;
      ((float*)row.contents)[i] = scales[i / c.group] * q + biases[i / c.group];
    }
    return row;
  }

  id<MTLComputePipelineState> table_kernel(const Linear& l) {
    return pipeline("int8_table", l.in, l.out, false, 1, 1, 1, false, l.variant);
  }

  bool allocate_table(Linear& l) {
    l.int8_table = allocate((uint64_t)l.count * l.out * (l.in / c.group) * (l.variant & kSymmetric ? 2 : 4));
    if (!l.int8_table) fail("not enough memory for the 8-bit tables, load the model with int8 off");
    return l.int8_table && table_kernel(l);
  }

  // The same matrix of every expert in a layer.
  bool find_experts(const std::string& name, int in, int out, Linear& l) {
    l.count = c.experts;
    if (c.gpt_oss) {  // MXFP4: a byte is the scale of a group, and every output has a bias
      const uint64_t rows = (uint64_t)l.count * out;
      l.in = in, l.out = out, l.bits = c.bits;
      return find(name + ".weight", rows * in / 2, l.weight) &&
             find(name + ".scales", rows * (in / kTinyGroup), l.scales) &&
             find(name + ".bias", rows * 2, l.biases);
    }
    if (!find(name, in, out, l)) return false;
    return !rounded || ((l.round_input = pipeline("round_tokens", in, out)) && allocate_table(l));
  }

  bool find(const std::string& name, int in, int out, Linear& l, Int8 int8) {
    if (!find(name, in, out, l)) return false;
    const bool other = l.bits != c.bits;
    if (out % 8) return true;  // the kernels cannot make it, so it only embeds tokens
    const auto build = [&](const char* kernel, int sgs = 1, int parts = 1) {
      return pipeline(kernel, in, out, false, sgs, sgs, parts, false, l.variant);
    };
    l.exact = exact && !other;
    for (int i = 0; i < 6; i++) {
      l.qmv[i] = build(((l.exact ? "qmv_exact" : "qmv") + std::to_string(i + 1)).c_str());
      if (!l.qmv[i]) return false;
      if (max_threads(l.qmv[i]) < 64) {
        if (i >= 4) {  // then smaller ones do it
          l.qmv[i] = nil;
          continue;
        }
        fail("this GPU runs too few threads per threadgroup");
        return false;
      }
    }
    // Tiles on the accelerators need sums of x first, which a few outputs are not worth.
    if (out % 32 == 0 && out > 32 && tensor) {
      l.group_sums = build("group_sums");
      if (!l.group_sums) return false;
      l.direct = direct && !other;
      const char* names[] = {l.direct ? "qmm_direct8" : "qmm_tensor8",
                             l.direct ? "qmm_direct16" : "qmm_tensor16", "qmm_tensor32"};
      for (int i = 0; i < 3; i++) {
        // With fewer threads or less memory than that, fewer simdgroups share a tile.
        for (int parts = MIN(kParts[i], in / c.group);; parts /= 2) {
          l.tile[i] = build(names[i], 1, parts);
          l.parts[i] = parts;
          if (!l.tile[i]) return false;
          const NSUInteger sums = (8 << i) * 32 * 4 * parts;
          if (parts == 1 ||
              (max_threads(l.tile[i]) >= 32 * parts &&
               l.tile[i].staticThreadgroupMemoryLength + sums <= device.maxThreadgroupMemoryLength))
            break;
        }
      }
      if (l.exact && exact_codes && out % 64 == 0) {
        l.round_exact = build("round_exact");
        l.qmm_exact = build("qmm_exact");
        if (!l.round_exact || !l.qmm_exact) return false;
        if (max_threads(l.qmm_exact) < kSums * 32) l.qmm_exact = nil;  // then qmv does it
      }
      if (out % 64 == 0) {
        if (!(l.block = build("qmm_tensor32", 2))) return false;
        if (max_threads(l.block) < 128) l.block = nil;
      }
      if (rounded && int8 != kNever && !other) {
        l.round_input = build("round_input");
        if (int8 == kAlone && !(l.int8 = build("qmm_int8"))) return false;
        if (!l.round_input || !allocate_table(l)) return false;
      }
    } else if (out % 32 == 0) {
      l.qmm = build("qmm");
      if (!l.qmm) return false;
      if (max_threads(l.qmm) < 128) l.qmm = nil;  // then qmv does it
    }
    return true;
  }
};

namespace {

using Encoder = id<MTLComputeCommandEncoder>;

void bind(Encoder e, int index, const Span& s) {
  [e setBuffer:s.buffer offset:s.offset atIndex:index];
}

void bind(Encoder e, int index, id<MTLBuffer> b) { [e setBuffer:b offset:0 atIndex:index]; }

uint64_t now() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

void set_refresh(ulm_engine* m) {
  dispatch_source_set_timer(m->refresh, DISPATCH_TIME_NOW, kRefresh, kRefresh / 5);
}

void start_refresh(ulm_engine* m) API_AVAILABLE(macos(15.0)) {
  m->last_step = now();
  m->refresh_queue = dispatch_queue_create("ulmium.refresh", DISPATCH_QUEUE_SERIAL);
  m->refresh = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, m->refresh_queue);
  dispatch_source_set_event_handler(m->refresh, ^{
    if (now() - m->last_step < kKeepWarm) {
      [(id<MTLResidencySet>)m->residency requestResidency];
    } else {
      dispatch_source_set_timer(m->refresh, DISPATCH_TIME_FOREVER, 0, 0);
      m->resting = true;
    }
  });
  set_refresh(m);
  dispatch_resume(m->refresh);
}

// The encoder is concurrent, so this is where one stage waits for the last.
void barrier(Encoder e) { [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; }

// The tiles round differently from the products for a few tokens. So a sequence with several
// tokens only uses them for more than that, or else guesses could change an answer.
bool uses_tensor(ulm_engine* m, const Linear& l, int n) {
  if (!l.group_sums) return false;
  if (m->several) return n > (l.exact ? kExactTokens : kSafeTokens);
  return n >= (l.direct ? kDirectThreshold : l.qmm_exact ? kExactTokens + 1 : kTensorThreshold);
}

bool uses_exact(ulm_engine* m, const Linear& l, int n) {
  return l.qmm_exact && n >= kExactThreshold && n <= kExactTokens && !uses_tensor(m, l, n);
}

// Whether something has to be worked out about a product's input first.
bool needs_sums(ulm_engine* m, const Linear& l, int n) {
  return uses_exact(m, l, n) || (uses_tensor(m, l, n) && !(l.direct && n <= kDirectTokens));
}

// A step uses the 8-bit products for all of its tokens or for none.
bool uses_int8(ulm_engine* m, int n) { return m->rounded && n >= kInt8Threshold; }
bool uses_tiny(ulm_engine* m, int n) { return m->tiny && n >= kTinyThreshold; }

void encode_round(ulm_engine* m, Encoder e, const Linear& l, id<MTLBuffer> in,
                  id<MTLBuffer> rounded, id<MTLBuffer> steps, int n) {
  [e setComputePipelineState:l.round_input];
  bind(e, 0, in);
  bind(e, 1, rounded);
  bind(e, 2, steps);
  [e dispatchThreads:MTLSizeMake(l.in / m->c.group, n, 1)
      threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

// Prepares the input of the linear layers that read it next. Returns whether they
// must wait for it.
bool encode_sums(ulm_engine* m, Encoder e, const Linear& l, id<MTLBuffer> in, int n,
                 id<MTLBuffer> sums = nil) {
  if (!needs_sums(m, l, n)) return false;
  if (uses_exact(m, l, n)) {
    [e setComputePipelineState:l.round_exact];
    bind(e, 0, in);
    bind(e, 1, m->exact_codes);
    bind(e, 2, m->exact_steps);
    [e dispatchThreads:MTLSizeMake(l.in / m->c.group, n, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    return true;
  }
  if (l.int8 && uses_int8(m, n)) {
    encode_round(m, e, l, in, m->rounded, m->steps, n);
    return true;
  }
  [e setComputePipelineState:l.group_sums];
  bind(e, 0, in);
  bind(e, 1, sums ? sums : m->sums);
  [e dispatchThreads:MTLSizeMake(l.in / m->c.group, n, 1)
      threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  return true;
}

// The same for several matrices with one input. Those with other bits need the sums when the
// others need the rounded input.
bool encode_sums(ulm_engine* m, Encoder e, std::initializer_list<const Linear*> all,
                 id<MTLBuffer> in, int n) {
  const Linear *first[2] = {};
  for (const Linear* l : all) {
    const Linear*& same = first[l->int8 && uses_int8(m, n)];
    if (!same && l->weight.buffer) same = l;
  }
  bool any = false;
  for (const Linear* l : first) any = (l && encode_sums(m, e, *l, in, n)) || any;
  return any;
}

// Dispatches tiles of 64 tokens x 64 outputs, for qmm_int8 and mlp_int8. The last tiles
// may go past the last token. What they read there is old, but no token depends on it.
void dispatch_int8(Encoder e, int outputs, int n) {
  const int cols = outputs / 64, rows = (n + 63) / 64;
  const int strip[2] = {cols % kStrip ? cols : kStrip, rows};
  [e setBytes:strip length:sizeof strip atIndex:5];
  [e setThreadgroupMemoryLength:2 * 64 * 80 atIndex:0];
  [e dispatchThreadgroups:MTLSizeMake(cols * rows, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void encode_int8(Encoder e, const Linear& l, id<MTLBuffer> rounded, id<MTLBuffer> steps,
                 id<MTLBuffer> out, int n) {
  [e setComputePipelineState:l.int8];
  bind(e, 0, l.weight);
  bind(e, 1, l.int8_table);
  bind(e, 2, rounded);
  bind(e, 3, steps);
  bind(e, 4, out);
  dispatch_int8(e, l.out, n);
}

void encode_tiles(ulm_engine* m, Encoder e, const Linear& l, id<MTLBuffer> in, id<MTLBuffer> out,
                  int n, id<MTLBuffer> sums) {
  for (int done = 0; done < n;) {
    const int left = n - done;
    const bool block = l.block && left > 32;
    const int size = left <= 8 ? 0 : left <= 16 ? 1 : 2;
    const int rows = block ? 64 : 8 << size;
    // Whole blocks first, then the smallest tile that covers the rest.
    const int count = block ? MAX(1, left / 64) : size == 2 ? MAX(1, left / 32) : 1;
    [e setComputePipelineState:block ? l.block : l.tile[size]];
    [e setBuffer:in offset:(uint64_t)done * l.in * 2 atIndex:3];
    [e setBuffer:out offset:(uint64_t)done * l.out * 2 atIndex:4];
    [e setBuffer:sums offset:(uint64_t)done * (l.in / m->c.group) * 4 atIndex:5];
    const int sgs = block ? 4 : l.parts[size];
    [e setThreadgroupMemoryLength:(block ? 32 : rows) * 32 * 4 * sgs atIndex:0];
    const int cols = l.out / (block ? 64 : 32);
    if (block) {
      const int strip[2] = {cols % kStrip ? cols : kStrip, count};
      [e setBytes:strip length:sizeof strip atIndex:6];
    }
    [e dispatchThreadgroups:block ? MTLSizeMake(cols * count, 1, 1) : MTLSizeMake(cols, count, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * sgs, 1, 1)];
    done += rows * count;
  }
}

void encode_linear(ulm_engine* m, Encoder e, const Linear& l, id<MTLBuffer> in, id<MTLBuffer> out,
                   int n, id<MTLBuffer> sums = nil) {
  if (l.int8 && uses_int8(m, n)) return encode_int8(e, l, m->rounded, m->steps, out, n);
  const bool matrix = l.qmm && n >= kMatrixThreshold;
  bind(e, 0, l.weight);
  bind(e, 1, l.scales);
  bind(e, 2, l.biases);
  if (uses_exact(m, l, n)) {
    [e setComputePipelineState:l.qmm_exact];
    bind(e, 3, m->exact_codes);
    bind(e, 4, out);
    bind(e, 5, m->exact_steps);
    [e setThreadgroupMemoryLength:kSums * 64 * 16 atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake(l.out / 32, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(kSums * 32, 1, 1)];
    return;
  }
  if (uses_tensor(m, l, n)) return encode_tiles(m, e, l, in, out, n, sums ? sums : m->sums);
  if (matrix) {
    [e setComputePipelineState:l.qmm];
    bind(e, 3, in);
    bind(e, 4, out);
    [e setBytes:&n length:sizeof n atIndex:5];
    [e setThreadgroupMemoryLength:32 * 32 * 4 atIndex:0];
    [e setThreadgroupMemoryLength:32 * 32 * 4 atIndex:1];
    [e dispatchThreadgroups:MTLSizeMake(l.out / 32, (n + 31) / 32, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  } else {
    // 5 or 6 at once, else fours first. Two tokens are faster with a product each.
    const int outs[6] = {1, 4, 2, 2, 4, 4}, tokens[6] = {1, 1, 3, 4, 5, 6};
    const bool whole = (n == 5 || n == 6) && l.qmv[n - 1];
    for (int done = 0; done < n;) {
      const int i = whole ? n - 1 : MIN(n - done, 4) - 1;
      const int count = i == 3 ? (n - done) / 4 : i == 1 ? 2 : 1;
      [e setComputePipelineState:l.qmv[i]];
      [e setBuffer:in offset:(uint64_t)done * l.in * 2 atIndex:3];
      [e setBuffer:out offset:(uint64_t)done * l.out * 2 atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(l.out / (2 * outs[i]), count, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      done += tokens[i] * count;
    }
  }
}

void encode_norm(ulm_engine* m, Encoder e, const Span& weight, bool add, int n,
                 id<MTLBuffer> from = nil, id<MTLBuffer> to = nil, const Span& bias = {}) {
  [e setComputePipelineState:add ? m->add_norm : m->norm];
  bind(e, 0, from ? from : m->h);
  bind(e, 1, m->d);
  bind(e, 2, weight);
  bind(e, 3, to ? to : m->x);
  if (bias.buffer) bind(e, 4, bias);
  else if (m->no_bias) bind(e, 4, m->no_bias);
  [e setThreadgroupMemoryLength:8 * 4 atIndex:0];
  [e dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(8 * 32, 1, 1)];
}

// Adds what attention made to h, and normalizes h for the MLP.
void encode_after_attention(ulm_engine* m, Encoder e, const Layer& l, int n) {
  if (!m->c.gemma) return encode_norm(m, e, l.mlp_norm, true, n, nil, nil, l.o_bias);
  [e setComputePipelineState:m->add_attention];
  bind(e, 0, m->h);
  bind(e, 1, m->d);
  bind(e, 2, l.after_attention);
  bind(e, 3, l.mlp_norm);
  bind(e, 4, m->x);
  if (m->c.experts) {
    bind(e, 5, l.expert_norm);
    bind(e, 6, m->expert_x);
    bind(e, 7, l.router_norm);
    bind(e, 8, m->router_x);
  }
  [e setThreadgroupMemoryLength:2 * 8 * 4 atIndex:0];
  [e dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(8 * 32, 1, 1)];
}

// Adds what the MLPs of a layer made to h, and normalizes h for what comes next.
void encode_after_mlps(ulm_engine* m, Encoder e, const Layer& l, const Span& next, int n) {
  const MTLSize group = MTLSizeMake(8 * 32, 1, 1);
  if (l.share) {
    [e setComputePipelineState:m->add_shared];
    bind(e, 0, m->h);
    bind(e, 1, m->d);
    bind(e, 2, next);
    bind(e, 3, m->x);
    bind(e, 4, m->mixed);
    bind(e, 5, l.share);
    [e setThreadgroupMemoryLength:2 * 8 * 4 atIndex:0];
    return [e dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:group];
  }
  if (!m->c.gemma) return encode_norm(m, e, next, true, n);
  [e setComputePipelineState:m->add_mlps];
  bind(e, 0, m->h);
  bind(e, 1, m->d);
  bind(e, 2, l.after_input.buffer ? l.after_input : l.after_mlps);
  bind(e, 3, next);
  bind(e, 4, m->x);
  if (l.scale.buffer) bind(e, 5, l.scale);
  if (m->c.experts) {
    bind(e, 6, l.after_plain);
    bind(e, 7, m->mixed);
    bind(e, 8, l.after_experts);
  }
  [e setThreadgroupMemoryLength:4 * 8 * 4 atIndex:0];
  [e dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:group];
}

// Adds what a part of a layer made to the streams (0 for nothing, 1 for attention, 2 for the
// MLPs), and leaves their norms in wide.
void encode_add_streams(ulm_engine* m, Encoder e, int made, const Layer* l, const Span& norm,
                        int n) {
  [e setComputePipelineState:m->add_streams[made]];
  bind(e, 0, m->h);
  bind(e, 1, m->d);
  bind(e, 2, norm);
  bind(e, 3, m->wide);
  bind(e, 4, m->stream_shares);
  bind(e, 5, m->mixed);
  bind(e, 6, m->x);
  if (made == 2) bind(e, 7, l->share);
  [e setThreadgroupMemoryLength:2 * 8 * 4 * m->c.streams atIndex:0];
  [e dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(8 * 32, 1, 1)];
  barrier(e);
}

// Mixes the streams from wide to x, and decides what each of them gets back.
void encode_mix_streams(ulm_engine* m, Encoder e, const Streams& s, int n) {
  if (encode_sums(m, e, s.down, m->wide, n)) barrier(e);
  encode_linear(m, e, s.down, m->wide, m->squeezed, n);
  barrier(e);
  [e setComputePipelineState:m->squeeze];
  bind(e, 0, m->squeezed);
  bind(e, 1, m->low);
  bind(e, 2, m->stream_shares);
  [e dispatchThreads:MTLSizeMake(m->c.squeezed + m->c.streams, n, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  barrier(e);
  if (encode_sums(m, e, s.up, m->low, n)) barrier(e);
  encode_linear(m, e, s.up, m->low, m->opened, n);
  barrier(e);
  [e setComputePipelineState:m->mix_streams];
  bind(e, 0, m->wide);
  bind(e, 1, m->opened);
  bind(e, 2, m->x);
  [e dispatchThreads:MTLSizeMake(m->c.dim, n, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// Adds what the tables say to the streams, whose norms are in wide.
void encode_lookup(ulm_engine* m, Encoder e, const Slot& s, int n) {
  const Lookup& l = m->lookup;
  const int width = m->c.dim * m->c.streams;
  const MTLSize group = MTLSizeMake(256, 1, 1);
  [e setComputePipelineState:m->look_up];
  bind(e, 0, s.looked);
  bind(e, 1, m->found);
  [e dispatchThreads:MTLSizeMake(l.key.in, n, 1) threadsPerThreadgroup:group];
  barrier(e);
  if (encode_sums(m, e, l.key, m->found, n)) barrier(e);
  encode_linear(m, e, l.key, m->found, m->opened, n);
  encode_linear(m, e, l.value, m->found, m->d, n);
  barrier(e);
  [e setComputePipelineState:m->gate_lookups];
  bind(e, 0, m->h);
  bind(e, 1, m->opened);
  bind(e, 2, m->d);
  bind(e, 3, m->wide);
  bind(e, 4, l.key_norm);
  bind(e, 5, l.made_norm);
  [e setThreadgroupMemoryLength:3 * 8 * 4 * m->c.streams atIndex:0];
  [e dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:group];
  barrier(e);
  [e setComputePipelineState:m->convolve_lookups];
  bind(e, 0, m->wide);
  bind(e, 1, l.ring);
  bind(e, 2, l.conv);
  bind(e, 3, m->h);
  bind(e, 4, s.pos);
  bind(e, 5, s.seq);
  bind(e, 6, s.states);
  [e dispatchThreads:MTLSizeMake(width, n, 1) threadsPerThreadgroup:group];
  barrier(e);
  [e setComputePipelineState:m->keep_lookups];
  [e setBytes:&n length:sizeof n atIndex:7];
  [e dispatchThreads:MTLSizeMake(width, n, 1) threadsPerThreadgroup:group];
  barrier(e);
}

// Copies rows of x, or of another buffer that is as wide.
void encode_gather(ulm_engine* m, Encoder e, id<MTLBuffer> rows, id<MTLBuffer> out, int n,
                   id<MTLBuffer> from = nil) {
  [e setComputePipelineState:m->gather];
  bind(e, 0, from ? from : m->x);
  bind(e, 1, rows);
  bind(e, 2, out);
  [e dispatchThreads:MTLSizeMake(m->c.dim, n, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void swap_late(ulm_engine* m) {
  std::swap(m->h, m->late_h);
  std::swap(m->x, m->late_x);
  std::swap(m->layer_inputs, m->late_inputs);
}

// Leaves only the tokens that something is read of, in the buffers that take the place of the
// others until the step is encoded.
void encode_cut(ulm_engine* m, Encoder e, const Slot& s) {
  encode_gather(m, e, s.kept, m->late_h, s.n_kept, m->h);
  encode_gather(m, e, s.kept, m->late_x, s.n_kept);
  if (m->c.layer_input) {
    [e setComputePipelineState:m->gather_inputs];
    bind(e, 0, m->layer_inputs);
    bind(e, 1, s.kept);
    bind(e, 2, m->late_inputs);
    [e dispatchThreads:MTLSizeMake(m->project_inputs.out, s.n_kept, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  barrier(e);
  swap_late(m);
}

// Whether the tokens of an image see those after them. In Gemma 4, only layers with a window do that.
bool sees_ahead(const ulm_engine* m, const Attention& a) { return a.c.window || m->c.gemma == 3; }

// The queries' part of attention: all tokens before them, from rotated to a.
void encode_queries(ulm_engine* m, Encoder e, const Layer& l, const Slot& s, id<MTLBuffer> ends) {
  const Attention& a = m->attention[l.kind];
  const Layer& kv = l.source < 0 ? l : m->layers[l.source];
  const int heads = a.heads;
  bind(e, 0, m->rotated);
  bind(e, 2, ends);
  bind(e, 3, s.seq);
  bind(e, 4, s.tables);
  bind(e, 5, kv.keys);
  bind(e, 6, kv.values);
  bind(e, 7, m->a);
  if (a.gated) bind(e, 8, m->q);
  if (s.chooses) bind(e, 9, m->chosen);
  if (l.sinks.buffer) bind(e, 10, l.sinks);
  const bool ahead = s.ahead && sees_ahead(m, a);
  if (ahead) bind(e, 11, s.ahead_ends);
  if (s.n_runs) {
    [e setComputePipelineState:ahead       ? a.prompt_ahead
                               : s.chooses ? a.prompt_chosen
                                           : a.prompt];
    bind(e, 1, s.runs);
    if (a.split > 1) {  // a threadgroup is one head with 16 tokens
      [e setThreadgroupMemoryLength:a.split * 2 * 32 * m->c.block_tokens / 2 * 4 atIndex:0];
      [e dispatchThreadgroups:MTLSizeMake(heads * 2 * s.n_runs, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(32 * a.split, 1, 1)];
    } else {
      [e dispatchThreadgroups:MTLSizeMake(heads / a.share * s.n_runs, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(kRun * 2 * a.share, 1, 1)];
    }
  }
  if (s.n_singles) {
    const int sgs = ahead ? a.sgs_ahead : a.sgs;
    [e setComputePipelineState:ahead       ? a.single_ahead
                               : s.chooses ? a.single_chosen
                                           : a.single];
    [e setThreadgroupMemoryLength:sgs * a.share * a.c.head_dim * 4 atIndex:0];
    [e setThreadgroupMemoryLength:(sgs * a.share * 8 + 15) / 16 * 16 atIndex:1];
    // At most four parts, as each of them waits for the one before. If one threadgroup reads
    // for all heads of a KV head, nothing is read twice.
    const bool split = s.long_singles && a.share * a.c.kv_heads < heads;
    const int part = split ? MAX(kOpen, (s.n_singles + 3) / 4) : s.n_singles;
    for (int i = 0; i < s.n_singles; i += part) {
      if (i) barrier(e);
      bind(e, 1, Span{s.singles, (uint64_t)i * 4});
      [e dispatchThreadgroups:MTLSizeMake(heads / a.share, MIN(part, s.n_singles - i), 1)
          threadsPerThreadgroup:MTLSizeMake(sgs * 32, 1, 1)];
    }
  }
}

// Writes keys and values, from k and v to the KV cache.
void encode_kv(ulm_engine* m, Encoder e, const Layer& l, const Slot& s, int n) {
  const Attention& a = m->attention[l.kind];
  [e setComputePipelineState:s.placed ? a.write_placed : a.kv_write];
  if (s.placed) bind(e, 10, s.places);
  bind(e, 0, m->k);
  bind(e, 1, a.c.shared_values ? m->k : m->v);
  bind(e, 2, l.k_norm.buffer ? l.k_norm : l.k_bias.buffer ? l.k_bias : l.attention_norm);
  bind(e, 3, a.inv_freq);
  bind(e, 4, s.pos);
  bind(e, 5, s.seq);
  bind(e, 6, s.tables);
  bind(e, 7, l.keys);
  bind(e, 8, l.values);
  if (l.v_bias.buffer) bind(e, 9, l.v_bias);
  [e dispatchThreadgroups:MTLSizeMake(a.c.kv_heads, n, 1)
      threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

// Keeps what selective attention needs to know about the tokens, and lets each pick its groups.
void encode_index(ulm_engine* m, Encoder e, const Layer& l, const Slot& s, int n) {
  [e setComputePipelineState:s.placed ? m->index_placed : m->index_tokens];
  if (s.placed) bind(e, 10, s.places), bind(e, 11, s.group_places);
  bind(e, 0, m->index_made);
  bind(e, 1, l.index_q_norm);
  bind(e, 2, l.index_k_norm);
  bind(e, 3, m->attention[l.kind].inv_freq);
  bind(e, 4, s.pos);
  bind(e, 5, s.seq);
  bind(e, 6, s.tables);
  bind(e, 7, l.index_keys);
  bind(e, 8, l.index_pools);
  bind(e, 9, m->index_queries);
  [e dispatchThreadgroups:MTLSizeMake(m->c.index_heads + 1, n, 1)
      threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  if (!s.chooses) return;
  const int threads = MIN(512, max_threads(m->choose_groups) / 32 * 32);
  for (int first = 0; first < n; first += kChoosers) {
    barrier(e);
    [e setComputePipelineState:m->choose_groups];
    bind(e, 0, m->index_queries);
    bind(e, 1, l.index_pools);
    bind(e, 2, s.pos);
    bind(e, 3, s.seq);
    bind(e, 4, s.tables);
    bind(e, 5, m->chosen);
    bind(e, 6, m->group_scores);
    [e setBytes:&first length:sizeof first atIndex:7];
    [e setThreadgroupMemoryLength:threads / 32 * 16 atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake(MIN(kChoosers, n - first), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
  }
}

// The parts of attention, which can see different tokens: writing the KV cache and reading it.
enum Part { kWrite = 1, kRead = 2, kWhole = 3 };

// Attention, from x to a. Tokens see the text up to ends, or up to themselves.
void encode_attention(ulm_engine* m, Encoder e, const Layer& l, const Slot& s, int n,
                      id<MTLBuffer> ends = nil, Part part = kWhole) {
  const Attention& a = m->attention[l.kind];
  const bool writes = part & kWrite && l.source < 0, reads = part & kRead;
  if (encode_sums(m, e, {&l.q, &l.k, &l.v}, m->x, n)) barrier(e);
  if (reads) encode_linear(m, e, l.q, m->x, m->q, n);
  if (writes) {
    encode_linear(m, e, l.k, m->x, m->k, n);
    if (!a.c.shared_values) encode_linear(m, e, l.v, m->x, m->v, n);
  }
  if (l.index.in) encode_linear(m, e, l.index, m->x, m->index_made, n);
  barrier(e);

  if (writes) encode_kv(m, e, l, s, n);
  if (!reads) return;
  [e setComputePipelineState:s.placed ? a.rotate_placed : a.rotate];
  if (s.placed) bind(e, 10, s.places);
  bind(e, 0, m->q);
  bind(e, 1, l.q_norm.buffer ? l.q_norm : l.q_bias.buffer ? l.q_bias : l.attention_norm);
  bind(e, 2, a.inv_freq);
  bind(e, 3, s.pos);
  bind(e, 4, m->rotated);
  [e dispatchThreadgroups:MTLSizeMake(a.heads, n, 1)
      threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  if (l.index.in) encode_index(m, e, l, s, n);
  barrier(e);
  encode_queries(m, e, l, s, ends ? ends : s.pos);
}

// Copies states of linear attention to where sequences go on from them.
void encode_copies(ulm_engine* m, id<MTLBlitCommandEncoder> e,
                   const std::vector<ulm_state>& copies) {
  const uint64_t cells = m->c.delta_values * kCell, keys = 2 * m->c.delta_keys * kCell;
  const uint64_t state = cells * kCell * sizeof(float), ring = kRing * (keys + cells) * 2;
  if (m->lookup.ring) {
    const uint64_t size = m->lookup.ring.length / m->c.states;
    for (const ulm_state& s : copies)
      [e copyFromBuffer:m->lookup.ring sourceOffset:s.from * size
               toBuffer:m->lookup.ring destinationOffset:s.state * size size:size];
  }
  for (const Layer& l : m->layers) {
    if (l.kind >= 0) continue;
    for (const ulm_state& s : copies) {
      [e copyFromBuffer:l.states sourceOffset:s.from * state
               toBuffer:l.states destinationOffset:s.state * state size:state];
      [e copyFromBuffer:l.ring sourceOffset:s.from * ring
               toBuffer:l.ring destinationOffset:s.state * ring size:ring];
    }
  }
  [e endEncoding];
}

// Linear attention, from x to a.
void encode_delta(ulm_engine* m, Encoder e, const Layer& l, const Slot& s, int n) {
  const int heads = m->c.delta_values;
  const MTLSize simdgroup = MTLSizeMake(32, 1, 1);
  // Memory that this layer would need for ordinary attention.
  id<MTLBuffer> inputs = m->q, gate = m->v, keys = m->rotated, made = m->k;
  if (encode_sums(m, e, {&l.inputs, &l.head_gate}, m->x, n)) barrier(e);
  encode_linear(m, e, l.inputs, m->x, inputs, n);
  encode_linear(m, e, l.head_gate, m->x, gate, n);
  encode_linear(m, e, l.fade, m->x, m->fades, n);
  encode_linear(m, e, l.rate, m->x, m->rates, n);
  barrier(e);

  [e setComputePipelineState:s.few ? m->delta_few : m->delta_inputs];
  bind(e, 0, inputs);
  bind(e, 1, l.ring);
  bind(e, 2, l.conv);
  bind(e, 3, m->fades);
  bind(e, 4, m->rates);
  bind(e, 5, l.decay);
  bind(e, 6, s.pos);  // these three and the number of tokens are the same in every kernel
  bind(e, 7, s.seq);
  bind(e, 8, s.states);
  bind(e, 13, l.notes);
  if (s.few) {
    bind(e, 9, l.states);
    bind(e, 10, l.head_norm);
    bind(e, 11, gate);
    bind(e, 12, m->a);
    bind(e, 14, s.stretches);
    [e setThreadgroupMemoryLength:kFewBytes * s.few atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake(heads, s.n_stretches, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * m->delta_sgs, 1, 1)];
    return;
  }
  bind(e, 9, keys);
  bind(e, 10, m->cells);
  bind(e, 11, m->gates);
  [e setBytes:&n length:sizeof n atIndex:12];
  [e dispatchThreadgroups:MTLSizeMake(m->c.delta_keys, n, 1) threadsPerThreadgroup:simdgroup];
  barrier(e);

  [e setComputePipelineState:m->delta_run];
  bind(e, 0, l.states);
  bind(e, 1, keys);
  bind(e, 2, m->cells);
  bind(e, 3, m->gates);
  bind(e, 4, made);
  bind(e, 5, s.stretches);
  [e dispatchThreadgroups:MTLSizeMake(heads * kCell / 8, s.n_stretches, 1)
      threadsPerThreadgroup:simdgroup];
  barrier(e);

  [e setComputePipelineState:m->delta_gate];
  bind(e, 0, made);
  bind(e, 1, l.head_norm);
  bind(e, 2, gate);
  bind(e, 3, m->a);
  bind(e, 4, inputs);
  bind(e, 5, l.ring);
  [e dispatchThreadgroups:MTLSizeMake(heads, n, 1) threadsPerThreadgroup:simdgroup];
}

// The parts of an MLP, each of which needs the results of the one before. So two MLPs can
// run at the same time, part by part.
using Stages = std::vector<std::function<void()>>;

void encode_router(ulm_engine* m, Encoder e, const Linear& l, id<MTLBuffer> in, id<MTLBuffer> out,
                   int n) {
  if (!m->c.dense_router) return encode_linear(m, e, l, in, out, n, m->router_sums);
  [e setComputePipelineState:m->dense_router[n > 1]];
  bind(e, 0, l.weight);
  bind(e, 1, in);
  bind(e, 2, out);
  // Four tokens at once. These may go past the last one, as in other products.
  [e dispatchThreadgroups:MTLSizeMake(l.out / 4, n > 1 ? (n + 3) / 4 : 1, 1)
      threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

// The experts of a layer, from router_x and expert_x to mixed. The GPU sorts the step's tokens
// by expert first, and that decides how much there is to do.
Stages expert_stages(ulm_engine* m, Encoder e, const Layer* l, int n) {
  const bool int8 = uses_int8(m, n);
  const bool tiny = uses_tiny(m, n);
  const int size = int8 || tiny ? 2 : n > 1 ? 1 : 0;
  const int outs[2] = {kInnerOuts[size], kOuterOuts[size]};
  // The 16-bit kernels read scales and biases from the tables too, if there are any.
  const auto bind_matrix = [=](int index, const Linear& l) {
    bind(e, index, l.weight);
    if (m->rounded) return bind(e, index + 1, l.int8_table);
    bind(e, index + 1, l.scales);
    bind(e, index + 2, l.biases);
  };
  const MTLSize group = MTLSizeMake(size == 2 ? 128 : 64, 1, 1);
  Stages stages;
  if (!m->c.dense_router && needs_sums(m, l->router, n))
    stages.push_back([=] { encode_sums(m, e, l->router, m->router_x, n, m->router_sums); });
  stages.push_back([=] {
    encode_router(m, e, l->router, m->router_x, m->scores, n);
    if (int8)
      encode_round(m, e, l->expert_gate, m->expert_x, m->expert_rounded, m->expert_steps, n);
  });
  stages.push_back([=] {
    const ulm_config& c = m->c;
    [e setComputePipelineState:m->route];
    bind(e, 0, m->scores);
    bind(e, 1, m->shares);
    bind(e, 2, m->pairs);
    bind(e, 3, m->tiles);
    bind(e, 4, m->grids);
    const int step[4] = {n, kPairs[size], c.expert_hidden / outs[0], c.dim / outs[1]};
    [e setBytes:step length:sizeof step atIndex:5];
    if (c.gemma) bind(e, 6, l->expert_scales);
    if (c.gpt_oss) bind(e, 6, l->router_bias);
    [e setThreadgroupMemoryLength:c.experts * 4 atIndex:0];
    [e setThreadgroupMemoryLength:(n * c.chosen + 15) / 16 * 16 atIndex:1];
    const int threads = MIN(32 * n, max_threads(m->route) / 32 * 32);
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
  });
  stages.push_back([=] {
    [e setComputePipelineState:m->expert_in[l->expert_gate.variant][size]];
    if (int8) [e setThreadgroupMemoryLength:2 * 64 * 80 atIndex:0];
    bind_matrix(0, l->expert_gate);
    bind_matrix(3, l->expert_up);
    bind(e, 6, int8 ? m->expert_rounded : m->expert_x);
    bind(e, 7, m->inner);
    bind(e, 8, m->pairs);
    bind(e, 9, m->tiles);
    if (int8) bind(e, 10, m->expert_steps);
    if (int8) bind(e, 11, m->inner_steps);
    [e dispatchThreadgroupsWithIndirectBuffer:m->grids indirectBufferOffset:0
                        threadsPerThreadgroup:group];
  });
  stages.push_back([=] {
    [e setComputePipelineState:m->expert_out[l->expert_down.variant][size]];
    if (int8) [e setThreadgroupMemoryLength:2 * 64 * 80 atIndex:0];
    bind_matrix(0, l->expert_down);
    bind(e, 3, m->inner);
    bind(e, 4, m->made);
    bind(e, 5, m->pairs);
    bind(e, 6, m->tiles);
    if (int8) bind(e, 7, m->inner_steps);
    [e dispatchThreadgroupsWithIndirectBuffer:m->grids indirectBufferOffset:12
                        threadsPerThreadgroup:group];
  });
  stages.push_back([=] {
    [e setComputePipelineState:m->expert_sum];
    bind(e, 0, m->made);
    bind(e, 1, m->shares);
    bind(e, 2, m->mixed);
    [e dispatchThreads:MTLSizeMake(m->c.dim / 4, n, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  });
  return stages;
}

// The plain MLP of a layer, from x to d.
Stages plain_stages(ulm_engine* m, Encoder e, const Layer* l, int n) {
  if (l->gate.int8_table && l->up.int8_table && l->down.int8_table && uses_int8(m, n))
    return {
        [=] { encode_round(m, e, l->gate, m->x, m->rounded, m->steps, n); },
        [=] {
          [e setComputePipelineState:m->mlp_int8[l->source >= 0][l->gate.variant / kSymmetric]];
          bind(e, 0, l->gate.weight);
          bind(e, 1, l->gate.int8_table);
          bind(e, 2, m->rounded);
          bind(e, 3, m->steps);
          bind(e, 4, m->up);
          bind(e, 6, m->mlp_steps);
          bind(e, 7, l->up.weight);
          bind(e, 8, l->up.int8_table);
          dispatch_int8(e, l->gate.out, n);
        },
        [=] { encode_int8(e, l->down, m->up, m->mlp_steps, m->d, n); },
    };
  Stages stages;
  if (needs_sums(m, l->gate, n)) stages.push_back([=] { encode_sums(m, e, l->gate, m->x, n); });
  stages.push_back([=] {
    encode_linear(m, e, l->gate, m->x, m->gate, n);
    encode_linear(m, e, l->up, m->x, m->up, n);
  });
  stages.push_back([=] {
    [e setComputePipelineState:m->swiglu];
    bind(e, 0, m->gate);
    bind(e, 1, m->up);
    [e dispatchThreads:MTLSizeMake((NSUInteger)l->gate.out * n, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  });
  if (needs_sums(m, l->down, n)) stages.push_back([=] { encode_sums(m, e, l->down, m->up, n); });
  stages.push_back([=] { encode_linear(m, e, l->down, m->up, m->d, n); });
  return stages;
}

void encode_mlps(ulm_engine* m, Encoder e, const Layer& l, int n) {
  Stages plain, experts;
  if (m->c.hidden) plain = plain_stages(m, e, &l, n);
  if (m->c.experts) experts = expert_stages(m, e, &l, n);
  for (size_t i = 0; i < MAX(plain.size(), experts.size()); i++) {
    if (i) barrier(e);
    if (i < plain.size()) plain[i]();
    if (i < experts.size()) experts[i]();
  }
}

// Makes the inputs that the layers have of their own, from the tokens and h.
void encode_layer_inputs(ulm_engine* m, Encoder e, id<MTLBuffer> tokens, id<MTLBuffer> previous,
                         int n) {
  if (encode_sums(m, e, m->project_inputs, m->h, n)) barrier(e);
  encode_linear(m, e, m->project_inputs, m->h, m->layer_inputs, n);
  barrier(e);
  [e setComputePipelineState:m->make_inputs];
  bind(e, 0, m->input_table.weight);
  bind(e, 1, m->input_table.scales);
  bind(e, 2, m->input_table.biases);
  bind(e, 3, tokens);
  bind(e, 4, previous);
  bind(e, 5, m->layer_inputs);
  bind(e, 6, m->inputs_norm);
  [e dispatchThreadgroups:MTLSizeMake(m->c.layers, n, 1)
      threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  barrier(e);
}

// Adds what the MLP made to h, and lets h decide how much of the layer's own inputs counts.
// encode_after_mlps then adds the result from d.
void encode_layer_input(ulm_engine* m, Encoder e, const Layer& l, int layer, int n) {
  barrier(e);
  [e setComputePipelineState:m->add_attention];
  bind(e, 0, m->h);
  bind(e, 1, m->d);
  bind(e, 2, l.after_mlps);
  bind(e, 3, l.mlp_norm);  // nothing reads this second norm, in x
  bind(e, 4, m->x);
  [e setThreadgroupMemoryLength:2 * 8 * 4 atIndex:0];
  [e dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(8 * 32, 1, 1)];
  barrier(e);
  if (encode_sums(m, e, l.input_gate, m->h, n)) barrier(e);
  encode_linear(m, e, l.input_gate, m->h, m->gate, n);
  barrier(e);
  [e setComputePipelineState:m->gate_input];
  bind(e, 0, m->gate);
  bind(e, 1, Span{m->layer_inputs, (uint64_t)layer * m->c.layer_input * 2});
  [e dispatchThreads:MTLSizeMake(m->c.layer_input, n, 1)
      threadsPerThreadgroup:MTLSizeMake(MIN(m->c.layer_input, 256), 1, 1)];
  barrier(e);
  if (encode_sums(m, e, l.input_up, m->gate, n)) barrier(e);
  encode_linear(m, e, l.input_up, m->gate, m->d, n);
}

// Copies h to its place in the trace, if there is one: before this layer, or after the last.
void encode_trace(ulm_engine* m, Encoder e, int layer, int n) {
  if (!m->trace) return;
  const int width = m->c.dim * m->c.streams;
  [e setComputePipelineState:m->keep];
  bind(e, 0, m->h);
  [e setBuffer:m->trace offset:(uint64_t)layer * n * width * 2 atIndex:1];
  [e dispatchThreads:MTLSizeMake(width, n, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// Copies h for the guesser if it reads what the layer before this one left.
void encode_seen(ulm_engine* m, Encoder e, int layer, int n) {
  const ulm_guesser& g = m->c.guesser;
  if (!g.layers) return;
  for (int i = 0; i < g.sources; i++) {
    if (g.source[i] != layer - 1) continue;
    [e setComputePipelineState:m->guesser.keep];
    bind(e, 0, m->h);
    [e setBuffer:m->guesser.seen offset:(uint64_t)i * m->c.dim * 2 atIndex:1];
    [e dispatchThreads:MTLSizeMake(m->c.dim, n, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
}

// Writes the guesser's keys and values for the tokens of a step. All its layers make them of
// the same vectors.
void encode_context(ulm_engine* m, Encoder e, const Slot& s, int n) {
  const Guesser& g = m->guesser;
  barrier(e);
  if (encode_sums(m, e, g.fuse, g.seen, n)) barrier(e);
  encode_linear(m, e, g.fuse, g.seen, g.fused, n);
  barrier(e);
  encode_norm(m, e, g.fused_norm, false, n, g.fused, g.context);
  barrier(e);
  if (encode_sums(m, e, g.layers[0].k, g.context, n)) barrier(e);
  for (const Layer& l : g.layers) {
    encode_linear(m, e, l.k, g.context, m->k, n);
    encode_linear(m, e, l.v, g.context, m->v, n);
    barrier(e);
    encode_kv(m, e, l, s, n);
    barrier(e);
  }
}

// Mixes every token of x with the one before, on the way into or out of a part of a layer.
void encode_mix(ulm_engine* m, Encoder e, const Mixer& mixer, bool after, id<MTLBuffer> x, int n) {
  const Guesser& g = m->guesser;
  if (!after) {
    if (encode_sums(m, e, mixer.factors, x, n)) barrier(e);
    encode_linear(m, e, mixer.factors, x, g.factors, n);
    barrier(e);
  }
  [e setComputePipelineState:g.mix];
  bind(e, 0, x);
  bind(e, 1, g.factors);
  bind(e, 2, mixer.base);
  const int use[2] = {after, n};
  [e setBytes:use length:sizeof use atIndex:3];
  [e dispatchThreads:MTLSizeMake(m->c.dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  barrier(e);
}

void encode_embed(ulm_engine* m, Encoder e, id<MTLBuffer> tokens, id<MTLBuffer> previous, int n) {
  [e setComputePipelineState:m->embed];
  bind(e, 0, m->embedding.weight);
  bind(e, 1, m->embedding.scales);
  bind(e, 2, m->embedding.biases);
  bind(e, 3, tokens);
  bind(e, 4, previous);
  bind(e, 5, m->h);
  [e dispatchThreads:MTLSizeMake(m->c.dim, n, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  barrier(e);
}

// The guesser on n tokens, for n_out of them.
void encode_guess(ulm_engine* m, Encoder e, int n, int n_out) {
  const Guesser& g = m->guesser;
  encode_embed(m, e, g.slot.tokens, g.slot.tokens, n);
  encode_norm(m, e, g.layers[0].attention_norm, false, n);
  barrier(e);
  for (size_t i = 0; i < g.layers.size(); i++) {
    const Layer& l = g.layers[i];
    encode_mix(m, e, g.attention[i], false, m->x, n);
    encode_attention(m, e, l, g.slot, n, g.ends);
    barrier(e);
    if (encode_sums(m, e, l.o, m->a, n)) barrier(e);
    encode_linear(m, e, l.o, m->a, m->d, n);
    barrier(e);
    encode_mix(m, e, g.attention[i], true, m->d, n);
    encode_norm(m, e, l.mlp_norm, true, n);
    barrier(e);
    encode_mix(m, e, g.mlp[i], false, m->x, n);
    for (const auto& stage : plain_stages(m, e, &l, n)) {
      stage();
      barrier(e);
    }
    encode_mix(m, e, g.mlp[i], true, m->d, n);
    encode_norm(m, e, i + 1 < g.layers.size() ? g.layers[i + 1].attention_norm : g.final_norm,
                true, n);
    barrier(e);
  }
  encode_gather(m, e, g.rows, g.last, n_out);
  barrier(e);
  if (encode_sums(m, e, m->head, g.last, n_out)) barrier(e);
  encode_linear(m, e, m->head, g.last, g.logits, n_out);
  encode_linear(m, e, g.choose, g.last, g.vectors, n_out);
  barrier(e);
  [e setComputePipelineState:g.best];
  bind(e, 0, g.logits);
  bind(e, 1, g.tokens);
  bind(e, 2, g.scores);
  const int threads = MIN(max_threads(g.best), 1024) / 32 * 32;
  [e setThreadgroupMemoryLength:threads * 4 atIndex:0];
  [e setThreadgroupMemoryLength:1024 * 8 atIndex:1];  // LISTED
  [e setThreadgroupMemoryLength:16 atIndex:2];
  [e dispatchThreadgroups:MTLSizeMake(n_out, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

// The lookups of a step may start when the one before is done, and still run while the GPU is
// at the first layers. So it waits for them as late as possible, between two encoders.
void encode_wait(ulm_engine* m, id<MTLCommandBuffer> commands, Encoder __strong& e,
                 const Slot& s) {
  [e endEncoding];
  [commands encodeWaitForEvent:m->looked value:s.looked_up];
  e = [commands computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
}

// If only some of the tokens matter in the end, the last layer with a KV cache of its own is the
// last one that sees the others, and all that it does with them is to write their keys and values.
void encode_step(ulm_engine* m, id<MTLCommandBuffer> commands, Encoder __strong& e, Slot& s,
                 id<MTLBuffer> previous, int n) {
  const ulm_config& c = m->c;
  const Slot* rows = &s;  // the tokens that are left
  encode_embed(m, e, s.tokens, previous, n);
  if (s.n_given) {
    [e setComputePipelineState:m->place];
    bind(e, 0, s.given);
    bind(e, 1, s.given_rows);
    bind(e, 2, m->h);
    [e dispatchThreads:MTLSizeMake(c.dim, s.n_given, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier(e);
  }
  if (c.layer_input) encode_layer_inputs(m, e, s.tokens, previous, n);
  const Layer* before = nullptr;
  for (Layer& l : m->layers) {
    const int index = (int)(&l - m->layers.data());
    if (c.streams > 1) {
      const bool looks = c.lookup.size && c.lookup.layer == index;
      encode_add_streams(m, e, before ? 2 : 0, before,
                         looks ? m->lookup.query_norm : l.before_attention.norm, n);
      encode_trace(m, e, index, n);
      if (looks) {
        encode_wait(m, commands, e, s);
        encode_lookup(m, e, s, n);
        encode_add_streams(m, e, 0, nullptr, l.before_attention.norm, n);
      }
      encode_mix_streams(m, e, l.before_attention, n);
    } else if (before) {
      encode_after_mlps(m, e, *before, l.attention_norm, n);
    } else {
      encode_norm(m, e, l.attention_norm, false, n);
    }
    before = &l;
    barrier(e);
    if (c.streams == 1) encode_trace(m, e, index, n);  // while attention reads x
    encode_seen(m, e, index, n);
    if (l.kind < 0) {
      encode_delta(m, e, l, s, n);
    } else if (s.n_kept >= 0 && index == c.layers - c.shared - 1) {
      encode_attention(m, e, l, s, n, nil, kWrite);
      if (!s.n_kept) return;
      encode_cut(m, e, s);
      rows = &m->late[&s - m->slots];
      n = s.n_kept;
      m->several = rows->several;
      encode_attention(m, e, l, *rows, n, nil, kRead);
    } else {
      encode_attention(m, e, l, *rows, n);
    }
    barrier(e);

    if (encode_sums(m, e, l.o, m->a, n)) barrier(e);
    encode_linear(m, e, l.o, m->a, m->d, n);
    barrier(e);
    if (c.streams > 1) {
      encode_add_streams(m, e, 1, &l, l.before_mlps.norm, n);
      encode_mix_streams(m, e, l.before_mlps, n);
    } else {
      encode_after_attention(m, e, l, n);
    }
    barrier(e);
    encode_mlps(m, e, l, n);
    if (c.layer_input) encode_layer_input(m, e, l, index, n);
    barrier(e);
  }
  if (!s.n_out && !s.n_hidden && !m->trace) return;

  if (c.streams > 1) {
    encode_add_streams(m, e, 2, before, m->mixer.norm, n);
    encode_mix_streams(m, e, m->mixer, n);
  } else {
    encode_after_mlps(m, e, *before, m->final_norm, n);
  }
  barrier(e);
  encode_trace(m, e, c.layers, n);
  if (s.n_hidden) encode_gather(m, e, rows->hidden_rows, s.hidden, s.n_hidden);
  if (!s.n_out) return;
  encode_gather(m, e, rows->out_rows, m->last, s.n_out);
  barrier(e);
  if (encode_sums(m, e, m->head, m->last, s.n_out)) barrier(e);
  encode_linear(m, e, m->head, m->last, s.logits, s.n_out);
  barrier(e);
  [e setComputePipelineState:m->sample];
  bind(e, 0, s.logits);
  bind(e, 1, s.samples);
  bind(e, 2, s.out);
  NSUInteger threads = MIN(m->sample.maxTotalThreadsPerThreadgroup, (NSUInteger)1024) / 32 * 32;
  [e setThreadgroupMemoryLength:32 * 4 atIndex:0];
  [e setThreadgroupMemoryLength:32 * 4 atIndex:1];
  [e dispatchThreadgroups:MTLSizeMake(s.n_out, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

// Whether the accelerators' registers are laid out the way some kernels fill them. A
// macOS update could change that, and then slower kernels are used.
bool slots_match(ulm_engine* m, const char* kernel, const char* what, const char* instead) {
  id<MTLComputePipelineState> check = m->pipeline(kernel);
  id<MTLBuffer> wrong = [m->device newBufferWithLength:32 * 4 options:MTLResourceStorageModeShared];
  bool ok = check && wrong && check.threadExecutionWidth == 32;
  if (ok) {
    memset(wrong.contents, 1, 32 * 4);
    id<MTLCommandBuffer> commands = [m->queue commandBuffer];
    Encoder e = [commands computeCommandEncoder];
    [e setComputePipelineState:check];
    bind(e, 0, wrong);
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    ok = !commands.error;
    for (int i = 0; i < 32; i++) ok = ok && !((const uint32_t*)wrong.contents)[i];
  }
  if (!ok)  // nobody should miss that a faster path is off
    fprintf(stderr, "ulmium: the %s kernels do not match this macOS version, using the %s\n",
            what, instead);
  return ok;
}

bool is_table(const std::string& name) { return name.find(".ngram_embedding.") != std::string::npos; }

// Whether a tensor is only read to make the 8-bit tables. The experts' kernels find their
// scales and biases there, and these take a tenth of the model's memory.
bool only_for_tables(ulm_engine* m, const std::string& name) {
  return m->rounded && name.find(".switch_") != std::string::npos && !name.ends_with(".weight");
}

// A matrix of the guesser, as its checkpoint has it.
bool is_unrounded(const std::string& name) {
  return name.starts_with("guesser.") && name.ends_with(".weight") &&
         name.find("norm") == std::string::npos;
}

void map_file(File& f) {
  const int fd = open(f.path.c_str(), O_RDONLY);
  if (fd < 0) return;
  const size_t page = getpagesize();
  f.map_size = (f.size + page - 1) / page * page;
  void* map = mmap(nullptr, f.map_size, PROT_READ, MAP_SHARED, fd, 0);
  if (map != MAP_FAILED) f.map = map;
  close(fd);
}

// Puts tensors that follow each other in a file into one buffer.
id<MTLBuffer> load(ulm_engine* m, const File& f, const std::vector<Tensor*>& run) {
  const uint64_t start = run[0]->offset, stop = run.back()->offset + run.back()->size;
  if (f.map) {
    const uint64_t page = getpagesize(), first = start / page * page;
    id<MTLBuffer> b = [m->device newBufferWithBytesNoCopy:(char*)f.map + first
                                                   length:(stop - first + page - 1) / page * page
                                                  options:MTLResourceStorageModeShared
                                              deallocator:nil];
    if (b) {
      for (Tensor* t : run) t->span = {b, t->offset - first};
      return b;
    }
  }
  uint64_t bytes = 0;
  for (Tensor* t : run) {
    t->span.offset = bytes;
    bytes += (t->size + 15) / 16 * 16;
  }
  id<MTLBuffer> b = [m->device newBufferWithLength:MAX(bytes, 16ull)
                                           options:MTLResourceStorageModeShared];
  const int fd = open(f.path.c_str(), O_RDONLY);
  for (Tensor* t : run) {
    t->span.buffer = b;
    for (uint64_t done = 0; b && done < t->size;) {
      const ssize_t got = pread(fd, (char*)b.contents + t->span.offset + done,
                                MIN(t->size - done, 1ull << 30), t->offset + done);
      if (got <= 0) b = nil;
      else done += got;
    }
  }
  if (fd >= 0) close(fd);
  return b;
}

// Neighbours in a file share a buffer if they are needed equally long. Tensors stay in the
// file if they can, as macOS may then take the memory back while the model rests.
bool load_tensors(ulm_engine* m) {
  std::vector<std::pair<Tensor*, std::vector<id<MTLBuffer>>*>> all;  // and who keeps its buffer
  for (auto& [name, t] : m->tensors)
    if (!is_table(name) && !t.span.buffer)
      all.push_back({&t, is_unrounded(name)         ? &m->unrounded
                       : only_for_tables(m, name) ? &m->loading
                                                  : &m->resident});
  std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) {
    return std::tie(a.first->file, a.first->offset) < std::tie(b.first->file, b.first->offset);
  });
  // The GPU can only read from multiples of 4 bytes.
  std::vector<bool> in_place(m->files.size(), true);
  for (const auto& [t, keeper] : all)
    if (t->offset % 4) in_place[t->file] = false;
  for (size_t i = 0; i < m->files.size(); i++)
    if (in_place[i]) map_file(m->files[i]);
  for (size_t i = 0, end; i < all.size(); i = end) {
    const auto [first, keeper] = all[i];
    std::vector<Tensor*> run = {first};
    for (end = i + 1; end < all.size() && all[end].first->file == first->file &&
                      all[end].second == keeper &&
                      all[end].first->offset == run.back()->offset + run.back()->size;
         end++)
      run.push_back(all[end].first);
    id<MTLBuffer> b = load(m, m->files[first->file], run);
    if (!b) {
      fail("cannot load " + m->files[first->file].path);
      return false;
    }
    keeper->push_back(b);
  }
  return true;
}

bool make_int8_tables(ulm_engine* m) {
  if (!m->rounded) return true;
  id<MTLCommandBuffer> commands = [m->queue commandBuffer];
  Encoder e = [commands computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
  std::vector<std::pair<Linear*, bool>> all = {{&m->lookup.key, false}, {&m->lookup.value, false}};
  for (Layer& layer : m->layers)
    for (Linear* l : layer.matrices())
      all.push_back({l, l == &layer.gate || l == &layer.up || l == &layer.expert_gate ||
                            l == &layer.expert_up});
  for (const auto& [l, mlp] : all) {
    if (!l->int8_table) continue;
    [e setComputePipelineState:m->table_kernel(*l)];
    bind(e, 0, l->scales);
    bind(e, 1, l->biases);
    bind(e, 2, l->int8_table);
    [e setBytes:&mlp length:sizeof mlp atIndex:3];
    [e dispatchThreads:MTLSizeMake(l->in / m->c.group, (NSUInteger)l->count * l->out, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    }
  [e endEncoding];
  [commands commit];
  [commands waitUntilCompleted];
  if (commands.error) fail("cannot prepare the 8-bit tables: " + describe(commands.error));
  return !commands.error;
}

// The matrices of the guesser by name, with their inputs and outputs.
std::vector<std::tuple<std::string, int, int>> guesser_matrices(const ulm_config& c) {
  const ulm_guesser& g = c.guesser;
  const int q_out = g.heads * g.attention.head_dim, factors = 4 * (c.dim / kMixed);
  const int kv_out = g.attention.kv_heads * g.attention.head_dim;
  std::vector<std::tuple<std::string, int, int>> all = {
      {"fc", g.sources * c.dim, c.dim}, {"candidate_selector.hidden_projection", c.dim, g.rank}};
  for (int i = 0; i < g.layers; i++) {
    const std::string p = "layers." + std::to_string(i) + ".";
    all.insert(all.end(), {{p + "self_attn.q_proj", c.dim, q_out},
                           {p + "self_attn.k_proj", c.dim, kv_out},
                           {p + "self_attn.v_proj", c.dim, kv_out},
                           {p + "self_attn.o_proj", q_out, c.dim},
                           {p + "mlp.gate_proj", c.dim, g.hidden},
                           {p + "mlp.up_proj", c.dim, g.hidden},
                           {p + "mlp.down_proj", g.hidden, c.dim},
                           {p + "attention_conv.kernel_projection", c.dim, factors},
                           {p + "mlp_conv.kernel_projection", c.dim, factors}});
  }
  return all;
}

// Quantizes the guesser's matrices, which then look as if the checkpoint had them like that.
bool round_guesser(ulm_engine* m) {
  const ulm_config& c = m->c;
  id<MTLCommandBuffer> commands = [m->queue commandBuffer];
  Encoder e = [commands computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
  bool ok = true;
  for (const auto& [name, in, out] : guesser_matrices(c)) {
    const std::string p = "guesser." + name;
    const uint64_t weights = (uint64_t)in * out;
    Span from;
    id<MTLComputePipelineState> quantize = m->pipeline("quantize", in, out);
    ok = quantize && m->find(p + ".weight", weights * 2, from);
    if (!ok) break;
    [e setComputePipelineState:quantize];
    bind(e, 0, from);
    const std::pair<const char*, uint64_t> made[] = {{".weight", weights * c.bits / 8},
                                                     {".scales", weights / c.group * 2},
                                                     {".biases", weights / c.group * 2}};
    for (int i = 0; i < 3 && ok; i++) {
      id<MTLBuffer> b = m->allocate(made[i].second);
      if (!(ok = b != nil)) fail("not enough memory for the guesser");
      bind(e, i + 1, b);
      m->tensors[p + made[i].first] = Tensor{0, 0, made[i].second, {b, 0}};
    }
    if (!ok) break;
    [e dispatchThreads:MTLSizeMake(in / c.group, out, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  }
  [e endEncoding];
  if (!ok) return false;
  [commands commit];
  [commands waitUntilCompleted];
  m->unrounded.clear();
  if (commands.error) fail("cannot quantize the guesser: " + describe(commands.error));
  return !commands.error;
}

bool find_guesser(ulm_engine* m) {
  if (!round_guesser(m)) return false;
  const ulm_config& c = m->c;
  Guesser& g = m->guesser;
  std::map<std::string, Linear*> places = {{"fc", &g.fuse},
                                           {"candidate_selector.hidden_projection", &g.choose}};
  const std::string all = "guesser.";
  bool ok = m->find(all + "hidden_norm.weight", c.dim * 2, g.fused_norm) &&
            m->find(all + "norm.weight", c.dim * 2, g.final_norm);
  for (int i = 0; ok && i < c.guesser.layers; i++) {
    const std::string p = "layers." + std::to_string(i) + ".";
    Layer& l = g.layers[i];
    places.insert({{p + "self_attn.q_proj", &l.q},
                   {p + "self_attn.k_proj", &l.k},
                   {p + "self_attn.v_proj", &l.v},
                   {p + "self_attn.o_proj", &l.o},
                   {p + "mlp.gate_proj", &l.gate},
                   {p + "mlp.up_proj", &l.up},
                   {p + "mlp.down_proj", &l.down},
                   {p + "attention_conv.kernel_projection", &g.attention[i].factors},
                   {p + "mlp_conv.kernel_projection", &g.mlp[i].factors}});
    const uint64_t head = c.guesser.attention.head_dim * 2, base = 2 * 2 * c.dim * 2;
    ok = m->find(all + p + "input_layernorm.weight", c.dim * 2, l.attention_norm) &&
         m->find(all + p + "post_attention_layernorm.weight", c.dim * 2, l.mlp_norm) &&
         m->find(all + p + "self_attn.q_norm.weight", head, l.q_norm) &&
         m->find(all + p + "self_attn.k_norm.weight", head, l.k_norm) &&
         m->find(all + p + "attention_conv.base_kernel", base, g.attention[i].base) &&
         m->find(all + p + "mlp_conv.base_kernel", base, g.mlp[i].base);
  }
  for (const auto& [name, in, out] : guesser_matrices(c))
    ok = ok && m->find(all + name, in, out, *places[name], kNever);
  return ok && (g.keep = m->pipeline("keep_beside")) && (g.mix = m->pipeline("mix_tokens")) &&
         (g.best = m->pipeline("best_tokens"));
}

bool find_attention(ulm_engine* m, const std::string& layer, Layer& l) {
  const ulm_config& c = m->c;
  const ulm_attention& a = c.attention[l.kind];
  const std::string p = layer + "self_attn.";
  const int q_out = c.heads * a.head_dim, kv_out = a.kv_heads * a.head_dim;
  if (l.source >= 0)
    return m->find(p + "q_proj", c.dim, q_out, l.q, kAlone) &&
           m->find(p + "o_proj", q_out, c.dim, l.o, kAlone) &&
           m->find(p + "q_norm.weight", a.head_dim * 2, l.q_norm);
  return m->find(p + "q_proj", c.dim, c.gated ? 2 * q_out : q_out, l.q, kAlone) &&
         m->find(p + "k_proj", c.dim, kv_out, l.k, kAlone) &&
         (a.shared_values || m->find(p + "v_proj", c.dim, kv_out, l.v, kAlone)) &&
         m->find(p + "o_proj", q_out, c.dim, l.o, kAlone) &&
         (!c.bias || (m->find(p + "q_proj.bias", q_out * 2, l.q_bias) &&
                      m->find(p + "k_proj.bias", kv_out * 2, l.k_bias) &&
                      m->find(p + "v_proj.bias", kv_out * 2, l.v_bias))) &&
         (!c.gpt_oss || (m->find(p + "o_proj.bias", c.dim * 2, l.o_bias) &&
                         m->find(p + "sinks", c.heads * 2, l.sinks))) &&
         (!c.qk_norm || (m->find(p + "q_norm.weight", a.head_dim * 2, l.q_norm) &&
                         m->find(p + "k_norm.weight", a.head_dim * 2, l.k_norm)));
}

// What a mixture of streams is made with. Its first matrix gets rows of zeros, as the products
// need a multiple of 64.
bool find_streams(ulm_engine* m, const std::string& p, bool shares, Streams& s) {
  const ulm_config& c = m->c;
  const int width = c.dim * c.streams, rows = c.squeezed + (shares ? c.streams : 0);
  const int padded_rows = (c.squeezed + c.streams + 63) / 64 * 64;
  const std::string down = p + "input_mix_weight_down";
  const int bits = m->bits_of(down, (uint64_t)rows * width);
  const std::pair<const char*, uint64_t> parts[] = {{".weight", (uint64_t)width * bits / 8},
                                                    {".scales", (uint64_t)width / c.group * 2},
                                                    {".biases", (uint64_t)width / c.group * 2}};
  for (const auto& [part, row] : parts) {
    if (m->symmetric.count(down) && !strcmp(part, ".biases")) break;
    Span from;
    if (!m->find(down + part, rows * row, from)) return false;
    id<MTLBuffer> b = m->allocate(padded_rows * row);
    if (!b) return !fail("not enough memory for the model");
    memcpy(b.contents, (const char*)from.buffer.contents + from.offset, rows * row);
    memset((char*)b.contents + rows * row, 0, (padded_rows - rows) * row);
    m->tensors[down + part] = Tensor{0, 0, padded_rows * row, {b, 0}};
  }
  return m->find(p + "hc_norm.weight", width * 2, s.norm) &&
         m->find(down, width, padded_rows, s.down, kNever) &&
         m->find(p + "input_mix_weight_up", c.squeezed, width, s.up, kNever);
}

// Puts the rows of two matrices together, which have the same bits.
bool join(ulm_engine* m, const std::string& name, const std::string& first,
          const std::string& second) {
  const bool symmetric = m->symmetric.count(first);
  if (symmetric != (bool)m->symmetric.count(second)) return !fail("cannot join " + first);
  for (const char* part : {".weight", ".scales", ".biases"}) {
    if (symmetric && !strcmp(part, ".biases")) break;
    Span spans[2];
    uint64_t sizes[2];
    for (int i = 0; i < 2; i++) {
      const auto it = m->tensors.find((i ? second : first) + part);
      if (it == m->tensors.end()) return !fail("missing tensor " + (i ? second : first) + part);
      sizes[i] = it->second.size, spans[i] = it->second.span;
    }
    id<MTLBuffer> b = m->allocate(sizes[0] + sizes[1]);
    if (!b) return !fail("not enough memory for the model");
    for (int i = 0; i < 2; i++)
      memcpy((char*)b.contents + (i ? sizes[0] : 0),
             (const char*)spans[i].buffer.contents + spans[i].offset, sizes[i]);
    m->tensors[name + part] = Tensor{0, 0, sizes[0] + sizes[1], {b, 0}};
  }
  if (symmetric) m->symmetric.insert(name);
  return true;
}

bool find_index(ulm_engine* m, const std::string& p, Layer& l) {
  const int out = (m->c.index_heads + 1) * kIndexDim;
  if (m->tensors.count(p + "index_q_proj.weight") &&  // GGUF files have them apart
      !join(m, p + "index_qk_proj", p + "index_q_proj", p + "index_k_proj"))
    return false;
  return m->find(p + "index_qk_proj", m->c.dim, out, l.index, kAlone) &&
         m->find(p + "q_layernorm.weight", kIndexDim * 2, l.index_q_norm) &&
         m->find(p + "k_layernorm.weight", kIndexDim * 2, l.index_k_norm);
}

// Bytes of a table's row: weights, scales and biases. The types in GGUF files may need 8 bits.
std::array<uint64_t, 3> row_parts(ulm_engine* m) {
  const ulm_config& c = m->c;
  const uint64_t numbers = c.lookup.width / c.group * 2;
  return {(uint64_t)c.lookup.width * (m->ggml_tables.empty() ? c.bits : 8) / 8, numbers, numbers};
}

// Opens a file for reading a row now and then.
bool open_table(File& file) {
  if (file.fd >= 0) return true;
  file.fd = open(file.path.c_str(), O_RDONLY);
  if (file.fd < 0) return !fail("cannot read " + file.path);
  fcntl(file.fd, F_RDAHEAD, 0);  // the rows are all over the file
  return true;
}

int table_count(const ulm_lookup& l) { return l.size ? (l.size - 1) * l.each : 0; }

bool find_lookup(ulm_engine* m) {
  const ulm_config& c = m->c;
  const std::string p = "model.layers." + std::to_string(c.lookup.layer) + ".ple.";
  const int width = c.dim * c.streams, found = table_count(c.lookup) * c.lookup.width;
  Lookup& l = m->lookup;
  if (!m->find(p + "key_proj", found, width, l.key, kAlone) ||
      !m->find(p + "value_proj", found, c.dim, l.value, kAlone) ||
      !m->find(p + "norm_query.weight", width * 2, l.query_norm) ||
      !m->find(p + "norm_key.weight", width * 2, l.key_norm) ||
      !m->find(p + "norm_conv.weight", width * 2, l.made_norm) ||
      !m->find(p + "conv1d.weight", width * kLookTaps * 2, l.conv))
    return false;
  const auto parts = row_parts(m);
  for (int i = 0; i < table_count(c.lookup); i++) {
    const std::string name = p + "ple_embedding.ngram_embedding." + std::to_string(i);
    ulm_engine::Table table;
    if (!m->ggml_tables.empty()) {
      const auto it = m->ggml_tables.find(name);
      if (it == m->ggml_tables.end() || it->second.in != c.lookup.width ||
          it->second.rows != (uint64_t)c.lookup.rows[i])
        return !fail("missing table, or wrong size of " + name);
      File& file = m->files[it->second.file];
      if (!open_table(file)) return false;
      table.fd[0] = file.fd;
      table.parts[0] = it->second.offset;
      table.ggml = it->second.type;
      m->tables.push_back(table);
      continue;
    }
    const char* suffixes[] = {".weight", ".scales", ".biases"};
    for (int k = 0; k < 3; k++) {
      const auto it = m->tensors.find(name + suffixes[k]);
      Span none;
      if (it == m->tensors.end() || it->second.size != c.lookup.rows[i] * parts[k])
        return m->find(name + suffixes[k], c.lookup.rows[i] * parts[k], none);
      File& file = m->files[it->second.file];
      if (!open_table(file)) return false;
      table.fd[k] = file.fd;
      table.parts[k] = it->second.offset;
    }
    m->tables.push_back(table);
  }
  // Only now is it known how many bits the rows have.
  const uint64_t row = parts[0] + parts[1] + parts[2];
  for (Slot& s : m->slots) {
    s.looked = m->allocate((uint64_t)c.max_tokens * table_count(c.lookup) * row);
    if (!s.looked) return !fail("not enough memory for the lookups");
  }
  m->look_up = m->pipeline("look_up", 0, 0, false, 1, 1, 1, false,
                           parts[0] == (uint64_t)c.lookup.width * c.bits / 8 ? 0 : kOtherBits);
  m->gate_lookups = m->pipeline("gate_lookups");
  m->convolve_lookups = m->pipeline("convolve_lookups");
  m->keep_lookups = m->pipeline("keep_lookups");
  for (id<MTLComputePipelineState> i :
       {m->look_up, m->gate_lookups, m->convolve_lookups, m->keep_lookups}) {
    if (!i) return false;
    if (max_threads(i) < 256) return !fail("this GPU runs too few threads per threadgroup");
  }
  m->lookups = dispatch_queue_create("ulmium.lookups", DISPATCH_QUEUE_SERIAL);
  m->looked = [m->device newSharedEvent];
  m->said.resize(c.states);
  return true;
}

// Reads the rows that the tokens of a step find in the tables.
bool read_rows(ulm_engine* m, const std::vector<std::array<uint64_t, ULM_TABLES>>& rows,
               id<MTLBuffer> looked) {
  const auto parts = row_parts(m);
  const size_t row = parts[0] + parts[1] + parts[2], count = m->tables.size();
  if (rows.size() * count * row > looked.length) return false;
  char* to = (char*)looked.contents;
  std::atomic<bool> ok{true}, *done = &ok;  // a block cannot hold it itself
  dispatch_apply(rows.size() * count, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                 ^(size_t i) {
                   const ulm_engine::Table& table = m->tables[i % count];
                   char* at = to + i * row;
                   if (table.ggml >= 0) {
                     const int width = m->c.lookup.width;
                     const uint64_t size = ggml::row_bytes(table.ggml, width);
                     uint8_t data[kLongestRow];
                     const uint64_t from = table.parts[0] + rows[i / count][i % count] * size;
                     if (pread(table.fd[0], data, size, from) != (ssize_t)size) {
                       *done = false;
                       return;
                     }
                     ggml::write_groups(table.ggml, data, nullptr, width / ggml::kGroup, 8,
                                        (uint8_t*)at, (uint16_t*)(at + parts[0]),
                                        (uint16_t*)(at + parts[0] + parts[1]));
                     return;
                   }
                   for (int k = 0; k < 3; k++) {
                     const uint64_t from = table.parts[k] + rows[i / count][i % count] * parts[k];
                     if (pread(table.fd[k], at, parts[k], from) != (ssize_t)parts[k]) *done = false;
                     at += parts[k];
                   }
                 });
  return ok;
}

// Lets the CPU look up the tokens of a step, once it knows those that the step before sampled.
void start_lookup(ulm_engine* m, Slot& s, const Slot& before, const int32_t* tokens,
                  const int32_t* pos, const int32_t* seq, int n, const ulm_state* states,
                  std::vector<ulm_state> copies) {  // by value, for the block below
  struct Token { int32_t id, pos; ulm_state use; };
  std::vector<Token> all(n);
  bool waits = false;
  for (int i = 0; i < n; i++) {
    all[i] = {tokens[i], pos[i], states[seq[i]]};
    waits |= tokens[i] < 0;
  }
  s.looked_up = ++m->last_lookup;
  s.lost = false;
  const uint64_t value = s.looked_up;
  Slot* slot = &s;
  id<MTLCommandBuffer> earlier = waits ? before.commands : nil;
  const int32_t* sampled = (const int32_t*)before.out.contents;
  dispatch_async(m->lookups, ^{
    @autoreleasepool {
      const ulm_lookup& l = m->c.lookup;
      [earlier waitUntilCompleted];
      for (const ulm_state& copy : copies) m->said[copy.state] = m->said[copy.from];
      std::vector<std::array<uint64_t, ULM_TABLES>> rows(all.size());
      for (size_t i = 0; i < all.size(); i++) {
        const Token& t = all[i];
        auto& said = m->said[t.use.state];
        const int32_t id = t.id < 0 ? sampled[-1 - t.id] : t.id;
        said[t.pos % kSaid] = id;
        uint64_t mixed = id * l.factor[0];
        bool ended = false;  // nothing from before the end of a text counts
        for (int k = 1; k < l.size; k++) {
          ended = ended || k > t.pos;
          const int32_t token = ended ? l.end : said[(t.pos - k) % kSaid];
          ended = ended || token == l.end;
          mixed ^= token * l.factor[k];
          for (int j = (k - 1) * l.each; j < k * l.each; j++) rows[i][j] = mixed % l.rows[j];
        }
        if (t.use.keep_at == t.pos + 1) m->said[t.use.keep_in] = said;
      }
      if (!read_rows(m, rows, slot->looked)) slot->lost = true;
      m->looked.signaledValue = value;
    }
  });
}

bool find_delta(ulm_engine* m, const std::string& p, Layer& l) {
  const ulm_config& c = m->c;
  const int heads = c.delta_values, cells = heads * kCell;
  const int inputs = 2 * c.delta_keys * kCell + cells;  // queries, keys and values
  std::vector<float> speed, bias;
  if (!m->find(p + "in_proj_qkv", c.dim, inputs, l.inputs, kAlone) ||
      !m->find(p + "in_proj_z", c.dim, cells, l.head_gate, kAlone) ||
      !m->find(p + "in_proj_a", c.dim, heads, l.fade, kNever) ||
      !m->find(p + "in_proj_b", c.dim, heads, l.rate, kNever) ||
      !m->find(p + "out_proj", cells, c.dim, l.o, kAlone) ||
      !m->find(p + "conv1d.weight", inputs * kTaps * 2, l.conv) ||
      !m->find(p + "norm.weight", kCell * 2, l.head_norm) ||
      !m->read(p + "A_log", heads, speed) || !m->read(p + "dt_bias", heads, bias))
    return false;
  float* decay = (float*)l.decay.contents;
  for (int i = 0; i < heads; i++) {
    decay[2 * i] = exp(speed[i]);
    decay[2 * i + 1] = bias[i];
  }
  return true;
}

// The shapes of a model for kernels.metal, which describes them.
NSString* macros(const ulm_config& c, const Attention& a, int bits, bool attention_only,
                 bool tiny = false) {
  return [NSString
      stringWithFormat:@"#define T %s\n#define BITS %d\n#define GROUP %d\n#define DIM %d\n"
                        "#define HEADS %d\n#define KV_HEADS %d\n#define HEAD_DIM %d\n"
                        "#define WINDOW %d\n#define VOCAB %d\n#define QK_NORM %d\n"
                        "#define EPS %.9ef\n#define SHARE %d\n#define SPLIT %d\n"
                        "#define BLOCK %d\n#define MAX_BLOCKS %d\n#define EXPERTS %d\n"
                        "#define CHOSEN %d\n#define GEMMA %d\n#define SOFTCAP %.9ef\n"
                        "#define ROTARY %d\n#define GATED %d\n#define DELTA_KEYS %d\n"
                        "#define DELTA_VALUES %d\n#define DELTA_SIGMOID %d\n"
                        "#define ATTENTION_ONLY %d\n#define GPT_OSS %d\n#define MXFP4 %d\n"
                        "#define SCORE_SCALE %.9ef\n#define SOURCES %d\n#define BIAS %d\n"
                        "#define STREAMS %d\n#define LOW %d\n#define DOWN %d\n"
                        "#define LOOK_TABLES %d\n#define LOOK_WIDTH %d\n#define LOOK_STEP %d\n"
                        "#define INDEX_HEADS %d\n#define INDEX_MOST %d\n"
                        "#define LAYERS %d\n#define LAYER_INPUT %d\n",
                       c.bfloat ? "bfloat" : "half", bits, tiny ? kTinyGroup : c.group, c.dim,
                       a.heads, a.c.kv_heads, a.c.head_dim, a.c.window, c.vocab, c.qk_norm,
                       c.eps, a.share, a.split,
                       c.block_tokens, c.max_blocks, c.experts, c.chosen, c.gemma, c.softcap,
                       a.c.rotary, a.gated, c.delta_keys, c.delta_values,
                       c.delta_sigmoid, attention_only, c.gpt_oss, tiny,
                       c.score_scale ? c.score_scale : 1 / sqrtf(a.c.head_dim), c.guesser.sources,
                       c.bias, c.streams, c.squeezed, (c.squeezed + c.streams + 63) / 64 * 64,
                       table_count(c.lookup), c.lookup.width, c.lookup.size, c.index_heads,
                       c.index_most, c.layers, c.layer_input];
}

// Decides how attention reads for the n tokens of a step: stretches of consecutive ones go to the
// prompt kernel, the rest one by one.
void split_step(ulm_engine* m, Slot& s, int n) {
  const int *pos = (const int*)s.pos.contents, *seq = (const int*)s.seq.contents;
  int *singles = (int*)s.singles.contents, *runs = (int*)s.runs.contents;
  s.n_singles = s.n_runs = 0;
  for (int i = 0, end; i < n; i = end) {
    for (end = i + 1;
         end < n && end < i + kRun && seq[end] == seq[i] && pos[end] == pos[end - 1] + 1;)
      end++;
    if (m->prompt_attention && end - i >= (m->exact ? kExactTokens + 1 : kMinRun)) {
      runs[2 * s.n_runs] = i;
      runs[2 * s.n_runs++ + 1] = end - i;
    } else {
      for (int t = i; t < end; t++) singles[s.n_singles++] = t;
    }
  }
  int64_t before = 0;
  for (int i = 0; i < s.n_singles; i++) before += pos[singles[i]];
  s.long_singles = before >= (int64_t)s.n_singles * kOpenLong;
}

// Finds the tokens that something is read of. If these are not all n, late becomes the step with
// only them.
void keep_rows(ulm_engine* m, Slot& s, Slot& late, int n) {
  std::vector<int> place(n, -1);  // of every token among those that are kept
  const std::pair<id<MTLBuffer>, int> wanted[] = {{s.out_rows, s.n_out},
                                                  {s.hidden_rows, s.n_hidden}};
  for (const auto& [rows, count] : wanted)
    for (int i = 0; i < count; i++) place[((const int*)rows.contents)[i]] = 0;
  const int *pos = (const int*)s.pos.contents, *seq = (const int*)s.seq.contents;
  std::vector<int> kept;
  late.several = false;
  late.ahead = s.ahead;
  std::set<int> seen;
  for (int i = 0; i < n; i++) {
    if (place[i] < 0) continue;
    place[i] = (int)kept.size();
    ((int*)late.pos.contents)[kept.size()] = pos[i];
    ((int*)late.seq.contents)[kept.size()] = seq[i];
    if (s.ahead)
      ((int*)late.ahead_ends.contents)[kept.size()] = ((const int*)s.ahead_ends.contents)[i];
    late.several |= !seen.insert(seq[i]).second;
    kept.push_back(i);
  }
  if ((int)kept.size() == n) return;
  s.n_kept = (int)kept.size();
  memcpy(s.kept.contents, kept.data(), kept.size() * 4);
  const id<MTLBuffer> to[] = {late.out_rows, late.hidden_rows};
  for (int k = 0; k < 2; k++)
    for (int i = 0; i < wanted[k].second; i++)
      ((int*)to[k].contents)[i] = place[((const int*)wanted[k].first.contents)[i]];
  split_step(m, late, s.n_kept);
}

}  // namespace

const char* ulm_error(void) { return g_error.c_str(); }

uint64_t ulm_memory_budget(void) {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    return device ? device.recommendedMaxWorkingSetSize : 0;
  }
}

int ulm_multiply(ulm_engine* m, const char* name, const uint16_t* x, int n, uint16_t* y) {
  @autoreleasepool {
    Layer& layer = m->layers[0];
    std::map<std::string, Linear*> all = {{"o", &layer.o}};
    if (layer.kind < 0)
      all.insert({{"inputs", &layer.inputs}, {"head_gate", &layer.head_gate},
                  {"fade", &layer.fade}, {"rate", &layer.rate}});
    else
      all.insert({{"q", &layer.q}, {"k", &layer.k}, {"v", &layer.v}});
    if (m->c.experts) all["router"] = &layer.router;
    if (m->c.layer_input)
      all.insert({{"input_gate", &layer.input_gate}, {"input_up", &layer.input_up}});
    if (m->c.hidden) all.insert({{"gate", &layer.gate}, {"up", &layer.up}, {"down", &layer.down}});
    if (n < 1 || n > m->c.max_tokens) return fail("bad number of tokens");
    const bool experts = m->c.experts && !strcmp(name, "experts");
    const bool mlp = experts || (m->c.hidden && !strcmp(name, "mlp"));
    if (!mlp && !all.count(name)) return fail(std::string("no matrix called ") + name);
    const Linear& l = mlp ? layer.o : *all[name];
    if (!l.weight.buffer) return fail(std::string("the first layer has no matrix ") + name);
    const uint64_t rows = padded(n), size = (uint64_t)n * 2;
    const MTLResourceOptions shared = MTLResourceStorageModeShared;
    const int width = mlp ? m->c.dim : l.in, made = mlp ? m->c.dim : l.out;
    id<MTLBuffer> in =
        mlp ? m->x : [m->device newBufferWithLength:rows * width * 2 options:shared];
    id<MTLBuffer> out = experts ? m->mixed
                        : mlp   ? m->d
                                : [m->device newBufferWithLength:rows * made * 2 options:shared];
    if (!in || !out) return fail("not enough memory");
    memcpy(in.contents, x, size * width);
    if (experts)  // which may read inputs of their own
      for (id<MTLBuffer> b : {m->router_x, m->expert_x}) memmove(b.contents, x, size * width);
    id<MTLCommandBuffer> commands = [m->queue commandBuffer];
    Encoder e = [commands computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if (mlp) {
      encode_mlps(m, e, layer, n);
    } else if (m->c.dense_router && &l == &layer.router) {
      encode_router(m, e, l, in, out, n);
    } else {
      if (encode_sums(m, e, l, in, n)) barrier(e);
      encode_linear(m, e, l, in, out, n);
    }
    [e endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.error) return fail("the GPU failed: " + describe(commands.error));
    memcpy(y, out.contents, size * made);
    return 0;
  }
}

int ulm_uses_tensor(ulm_engine* m) { return m->tensor; }

int ulm_uses_int8(ulm_engine* m) { return m->rounded != nil; }

int ulm_has_accelerators(ulm_engine* m) { return m->has_accelerators; }

const char* ulm_device_name(ulm_engine* m) { return m->device_name.c_str(); }

ulm_engine* ulm_create(const ulm_config* config, const char* source, const int32_t* layer_kinds,
                       const float* inv_freq) {
  @autoreleasepool {
    const ulm_config& c = *config;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
      fail("no Metal device");
      return nullptr;
    }
    if (padded(c.max_tokens) * c.chosen + c.experts * 4 > device.maxThreadgroupMemoryLength) {
      fail("steps of " + std::to_string(c.max_tokens) + " tokens are too long for this model");
      return nullptr;
    }
    Attention kinds[ULM_KINDS + 1];
    std::vector<int> used;  // of these
    for (int i = 0; i < c.kinds; i++) used.push_back(i);
    if (c.guesser.layers) used.push_back(ULM_KINDS);
    for (int i : used) {
      Attention& a = kinds[i];
      const bool guesser = i == ULM_KINDS;
      a.c = guesser ? c.guesser.attention : c.attention[i];
      a.heads = guesser ? c.guesser.heads : c.heads;
      a.gated = !guesser && c.gated;
      // Heads that share a threadgroup read the keys and values once. More than 5, or 5 of
      // 128, would cost too many registers and too much threadgroup memory.
      const int per_kv = a.heads / a.c.kv_heads;
      a.share = MAX(1, MIN(MIN(5, per_kv), 640 / a.c.head_dim));
      while (per_kv % a.share) a.share--;
      if (a.c.head_dim > 128 && a.c.head_dim % 128 == 0) a.split = a.c.head_dim / 128;
    }
    // Our short macro names would break Apple's headers, so those come first.
    MTLCompileOptions* options = [MTLCompileOptions new];
    NSError* error = nil;
    bool tensor = false, has_accelerators = false;
    if (@available(macOS 26.4, *)) {  // the first version with 4-bit tensors
      has_accelerators = [device supportsFamily:MTLGPUFamilyMetal4] &&
                         [device supportsFamily:(MTLGPUFamily)1010 /* Apple10 */];
      tensor = c.tensor && has_accelerators;
    }
    id<MTLLibrary> other_library = nil, expert_library = nil;
    const auto compile = [&] {
      options.languageVersion = MTLLanguageVersion3_1;
      if (@available(macOS 26.4, *))
        if (tensor) options.languageVersion = MTLLanguageVersion4_0;
      NSString* headers =
          tensor ? @"#include <metal_stdlib>\n#include <metal_tensor>\n"
                    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                    "#define TENSOR 1\n"
                 : @"#include <metal_stdlib>\n#define TENSOR 0\n";
      const auto library = [&](const Attention& a, int bits, bool attention_only,
                               bool tiny = false) {
        NSString* sizes = macros(c, a, bits, attention_only, tiny);
        NSString* text = [NSString stringWithFormat:@"%@%@#line 1\n%s", headers, sizes, source];
        return [device newLibraryWithSource:text options:options error:&error];
      };
      for (int i : used)
        if (!(kinds[i].library = library(kinds[i], c.bits, i > 0))) return false;
      if (c.other_bits != c.bits)
        if (!(other_library = library(kinds[0], c.other_bits, false))) return false;
      if (c.gpt_oss && !(expert_library = library(kinds[0], 4, false, true))) return false;
      return true;
    };
    bool compiled = compile();
    if (!compiled && tensor) {  // the older kernels still work, but nobody should miss this
      fprintf(stderr, "ulmium: the neural accelerator kernels do not compile, "
                      "using the slower ones: %s\n", describe(error).c_str());
      tensor = false;
      compiled = compile();
    }
    if (!compiled) {
      fail("cannot compile kernels: " + describe(error));
      return nullptr;
    }

    ulm_engine* m = new ulm_engine();
    m->c = c;
    m->device = device;
    m->device_name = device.name.UTF8String;
    m->queue = [device newCommandQueue];
    m->library = kinds[0].library;
    m->other_library = other_library;
    m->expert_library = expert_library;
    m->tensor = tensor;
    m->has_accelerators = has_accelerators;
    const uint64_t n = padded(c.max_tokens), two = 2;
    // The output matrix always uses the 16-bit kernels, whose tiles have 32 rows.
    const uint64_t outputs = (c.max_outputs + 31) / 32 * 32;
    uint64_t q_out = 0, kv_out = 0;  // of the widest kind
    bool whole_tiles = true;
    for (int i : used) {
      Attention& a = m->attention[i] = kinds[i];
      const uint64_t bytes = a.c.head_dim / 2 * sizeof(float);
      a.inv_freq = m->allocate(bytes);
      memcpy(a.inv_freq.contents, inv_freq, bytes);
      inv_freq += a.c.head_dim / 2;
      q_out = MAX(q_out, (uint64_t)a.heads * a.c.head_dim);
      kv_out = MAX(kv_out, (uint64_t)a.c.kv_heads * a.c.head_dim);
      whole_tiles = whole_tiles && a.c.kv_heads * a.c.head_dim % 64 == 0;
    }
    const uint64_t streams = c.dim * c.streams;
    m->h = m->allocate(n * streams * two);
    if (c.streams > 1) {
      m->wide = m->allocate(n * streams * two);
      m->opened = m->allocate(n * streams * two);
      m->squeezed = m->allocate(n * ((c.squeezed + c.streams + 63) / 64 * 64) * two);
      m->low = m->allocate(n * c.squeezed * two);
      m->stream_shares = m->allocate(n * c.streams * sizeof(float));
    }
    const uint64_t found = table_count(c.lookup) * c.lookup.width;
    if (found) m->found = m->allocate(n * found * two);
    if (c.index_heads) {
      m->index_made = m->allocate(n * (c.index_heads + 1) * kIndexDim * two);
      m->index_queries = m->allocate(n * c.index_heads * kIndexDim * two);
      m->chosen = m->allocate(n * c.max_blocks);
      m->group_scores =
          m->allocate((uint64_t)kChoosers * c.max_blocks * (c.block_tokens / kPool) * 4);
    }
    m->x = m->allocate(n * c.dim * two);
    m->d = m->allocate(n * c.dim * two);
    // Linear attention uses the same memory. Its outputs are cells, and with them, queries and
    // keys go through the convolution.
    const uint64_t cells = c.delta_values * kCell, keys = 2 * c.delta_keys * kCell;
    m->q = m->allocate(n * MAX(q_out * (c.gated ? 2 : 1), keys + cells) * two);
    // A run can start at any token, and its tile reads 32 rows.
    m->rotated = m->allocate((n + kRun) * MAX(q_out, keys) * two);
    m->a = m->allocate(n * MAX(q_out, cells) * two);
    m->k = m->allocate(n * MAX(kv_out, cells) * two);
    m->v = m->allocate(n * MAX(kv_out, cells) * two);
    if (cells) {
      m->fades = m->allocate(n * c.delta_values * two);
      m->rates = m->allocate(n * c.delta_values * two);
      m->cells = m->allocate(n * cells * two);
      m->gates = m->allocate(n * c.delta_values * 3 * sizeof(float));
    }
    m->last = m->allocate(outputs * c.dim * two);
    const ulm_guesser& gc = c.guesser;
    const uint64_t hidden = MAX(MAX(c.hidden, c.shared_hidden), MAX(gc.hidden, c.layer_input));
    const uint64_t widest = MAX(MAX((uint64_t)MAX(c.dim, gc.sources * c.dim), hidden),
                                MAX(MAX(q_out, cells), MAX(streams, found)));
    m->sums = m->allocate(MAX(n, outputs) * (widest / c.group) * sizeof(float));
    if (hidden) {
      m->gate = m->allocate(n * hidden * two);
      m->up = m->allocate(n * hidden * two);
    }
    const uint64_t inputs = c.layers * c.layer_input;
    if (inputs) m->layer_inputs = m->allocate(n * inputs * two);
    if (c.shared) {
      m->late_h = m->allocate(n * c.dim * two);
      m->late_x = m->allocate(n * c.dim * two);
      m->late_inputs = m->allocate(n * inputs * two);
    }
    // Rows of the experts' down products. The last tile of every expert may not be full.
    const uint64_t inner = n * c.chosen + c.experts * kPairs[2];
    const auto unless_alone = [&](id<MTLBuffer> shared, uint64_t bytes) {
      return c.hidden ? m->allocate(bytes) : shared;
    };
    if (c.experts) {
      // Only Gemma has a norm for each of them.
      m->router_x = c.gemma ? m->allocate(n * c.dim * two) : m->x;
      m->expert_x = c.gemma ? m->allocate(n * c.dim * two) : m->x;
      m->router_sums = unless_alone(m->sums, n * (c.dim / c.group) * sizeof(float));
      m->mixed = unless_alone(m->d, n * c.dim * two);
      m->scores = m->allocate(n * c.experts * two);
      m->shares = m->allocate(n * c.chosen * sizeof(float));
      m->pairs = m->allocate(inner * 4);
      m->tiles = m->allocate((n * c.chosen / kPairs[1] + c.experts) * 8);
      m->grids = m->allocate(6 * 4);
      m->inner = m->allocate(inner * c.expert_hidden * two);
      m->made = m->allocate(n * c.chosen * c.dim * two);
    }
    // q, k and v share one rounded input, so k and v must also have whole tiles of 64
    // outputs. The other matrices always do.
    const bool fits = c.bits == 4 && c.group == 64;
    const bool slots = tensor && c.bits == 4 && (fits || c.group == 32) && (c.int8 || !c.experts) &&
                       slots_match(m, "slot_check", "8-bit prompt", "16-bit ones");
    // Integers make steps of 2 to 5 tokens up to a sixth slower. That pays off with a trained
    // guesser, which is right about more tokens at a time, and those are for models with states.
    m->exact = fits && !c.experts && c.states;
    if (m->exact && slots && slots_match(m, "exact_check", "small-step", "ones without them")) {
      m->exact_codes = m->allocate(2 * kExactTokens * widest);
      m->exact_steps = m->allocate(kExactTokens * (widest / c.group) * 2 * sizeof(float));
    }
    m->direct = tensor && fits && c.dim < kDirectWidth &&
                slots_match(m, "direct_check", "small-batch", "ones that need group sums");
    if (slots && c.int8 && whole_tiles) {
      m->rounded = m->allocate(n * widest);
      m->steps = m->allocate(n * (widest / c.group) * 2 * sizeof(float));
      m->mlp_steps = m->allocate(n * (hidden / c.group) * 2 * sizeof(float));
      m->expert_rounded = unless_alone(m->rounded, n * c.dim);
      m->expert_steps = unless_alone(m->steps, n * (c.dim / c.group) * 2 * sizeof(float));
      m->inner_steps = m->allocate(inner * (c.expert_hidden / c.group) * 2 * sizeof(float));
    }
    for (Slot& s : m->slots) {
      s.tokens = m->allocate(n * 4);
      s.pos = m->allocate(n * 4);
      s.seq = m->allocate(n * 4);
      s.singles = m->allocate(n * 4);
      s.runs = m->allocate(n * 8);
      s.states = m->allocate(n * sizeof(ulm_state));
      s.stretches = m->allocate(n * 8);
      s.tables = m->allocate((uint64_t)c.max_tokens * c.max_blocks * 4);
      s.out_rows = m->allocate(c.max_outputs * 4);
      s.hidden_rows = m->allocate(n * 4);
      s.hidden = m->allocate(n * c.dim * two);
      s.samples = m->allocate(c.max_outputs * sizeof(ulm_sample));
      s.out = m->allocate(c.max_outputs * 4);
      s.logits = m->allocate(c.vocab % 8 ? 0 : outputs * c.vocab * two);
      if (!c.shared) continue;
      s.kept = m->allocate(n * 4);
      Slot& late = m->late[&s - m->slots];
      late.tables = s.tables;
      late.runs = m->allocate(n * 8);
      for (id<MTLBuffer> __strong* b :
           {&late.pos, &late.seq, &late.singles, &late.out_rows, &late.hidden_rows})
        *b = m->allocate(n * 4);
    }
    if (gc.layers) {
      Guesser& g = m->guesser;
      const uint64_t rows = padded(gc.block);
      g.seen = m->allocate(n * gc.sources * c.dim * two);
      g.fused = m->allocate(n * c.dim * two);
      g.context = m->allocate(n * c.dim * two);
      g.factors = m->allocate(rows * 4 * (c.dim / kMixed) * two);
      g.last = m->allocate(rows * c.dim * two);
      g.logits = m->allocate((uint64_t)(gc.block + 31) / 32 * 32 * c.vocab * two);
      g.vectors = m->allocate(rows * gc.rank * two);
      g.tokens = m->allocate(rows * ULM_BEST * 4);
      g.scores = m->allocate(rows * ULM_BEST * 4);
      for (id<MTLBuffer> __strong* b :
           {&g.rows, &g.ends, &g.slot.tokens, &g.slot.pos, &g.slot.seq, &g.slot.singles})
        *b = m->allocate(rows * 4);
      g.slot.tables = m->allocate(c.max_blocks * 4);
      for (int i = 0; i < gc.block; i++) {
        ((int*)g.rows.contents)[i] = i + 1;
        ((int*)g.slot.singles.contents)[i] = i;
        ((int*)g.slot.seq.contents)[i] = 0;
      }
      g.layers.resize(gc.layers);
      g.attention.resize(gc.layers);
      g.mlp.resize(gc.layers);
      for (Layer& l : g.layers) l.kind = ULM_KINDS;
    }
    m->layers.resize(c.layers);
    m->whole.resize(c.states);
    m->ends.resize(c.states);
    for (Layer& l : m->layers) l.kind = *layer_kinds++;
    for (int i = c.layers - c.shared; i < c.layers; i++) {
      int& source = m->layers[i].source;
      source = c.layers - c.shared - 1;
      while (source >= 0 && m->layers[source].kind != m->layers[i].kind) source--;
      if (source >= 0 && m->layers[i].kind >= 0) continue;
      fail("layer " + std::to_string(i) + " has no KV cache to share");
      delete m;
      return nullptr;
    }
    if (found) {
      const uint64_t kept = (kLookTaps - 1) * c.lookup.size + kFew;
      if (!(m->lookup.ring = m->allocate(c.states * kept * streams * two))) {
        fail("cannot allocate the states, use fewer sequences");
        delete m;
        return nullptr;
      }
    }
    for (Layer* i : m->all_layers()) {
      Layer& l = *i;
      if (l.source >= 0) continue;
      bool enough;
      if (l.kind < 0) {
        l.states = m->allocate(c.states * cells * kCell * sizeof(float));
        l.ring = m->allocate(c.states * kRing * (keys + cells) * two);
        l.decay = m->allocate(c.delta_values * 2 * sizeof(float));
        const uint64_t noted = c.delta_keys * kCell + cells + c.delta_values;
        l.notes = m->allocate(c.states * kNotes * noted * sizeof(float));
        enough = l.states && l.ring && l.decay && l.notes;
      } else {
        const ulm_attention& a = m->attention[l.kind].c;
        const uint64_t kv_bytes =
            (uint64_t)c.blocks * a.kv_heads * c.block_tokens * a.head_dim * two;
        l.keys = m->allocate(kv_bytes);
        l.values = m->allocate(kv_bytes);
        enough = l.keys && l.values;
        if (c.index_heads) {
          const uint64_t keys = (uint64_t)c.blocks * c.block_tokens * kIndexDim * two;
          l.index_keys = m->allocate(keys);
          l.index_pools = m->allocate(keys / kPool);
          enough = enough && l.index_keys && l.index_pools;
        }
      }
      if (!enough) {
        fail("cannot allocate the KV cache, use fewer blocks or sequences");
        delete m;
        return nullptr;
      }
    }
    return m;
  }
}

void ulm_destroy(ulm_engine* m) {
  if (!m) return;
  @autoreleasepool {
    for (Slot& s : m->slots) [s.commands waitUntilCompleted];
    if (m->refresh) {
      dispatch_source_cancel(m->refresh);
      dispatch_sync(m->refresh_queue, ^{});  // wait for a refresh that is running
    }
    if (m->lookups) dispatch_sync(m->lookups, ^{});
    const std::vector<File> files = m->files;
    delete m;
    for (const File& f : files) {
      if (f.map) munmap(f.map, f.map_size);
      if (f.fd >= 0) close(f.fd);
    }
  }
}

int ulm_add_file(ulm_engine* m, const char* path, uint64_t data_start) {
  struct stat st;
  if (stat(path, &st) || (uint64_t)st.st_size < data_start)
    return fail(std::string("cannot read ") + path);
  File f;
  f.path = path;
  f.size = st.st_size;
  f.data_start = data_start;
  m->files.push_back(f);
  return (int)m->files.size() - 1;
}

int ulm_set_tensor(ulm_engine* m, const char* name, int file, uint64_t offset, uint64_t size) {
  if (file < 0 || file >= (int)m->files.size()) return fail("no such file");
  const File& f = m->files[file];
  const uint64_t room = f.size - f.data_start;
  if (offset >= room || size > room - offset) return fail(std::string("bad offset for ") + name);
  m->tensors[name] = Tensor{file, f.data_start + offset, size, Span()};
  return 0;
}

int ulm_set_data(ulm_engine* m, const char* name, const void* data, uint64_t size) {
  @autoreleasepool {
    id<MTLBuffer> b = m->allocate(size);
    if (!b) return fail("not enough memory for the model");
    memcpy(b.contents, data, size);
    m->tensors[name] = Tensor{0, 0, size, {b, 0}};
    return 0;
  }
}

int ulm_set_ggml(ulm_engine* m, const char* name, int file, uint64_t offset, int type, int in,
                 int rows, const int32_t* from_row, const int32_t* from_columns, int bits,
                 int symmetric) {
  @autoreleasepool {
    if (file < 0 || file >= (int)m->files.size()) return fail("no such file");
    if (m->c.group != ggml::kGroup || !m->c.bfloat) return fail("GGUF needs groups of 32");
    const uint64_t row = ggml::row_bytes(type, in), groups = (uint64_t)rows * (in / ggml::kGroup);
    const bool tiny = type == ggml::MXFP4;
    if (!row || (bits != 8 && (bits != 4 || !(tiny || ggml::has_four_bits(type)))) ||
        (symmetric && !ggml::is_symmetric(type)) ||
        (tiny && (bits != 4 || from_columns || !symmetric)))
      return fail(std::string("cannot read the type of ") + name);
    // The weights, then the scales, then the biases, if there are any.
    const uint64_t weights = (uint64_t)rows * in * bits / 8;
    const uint64_t scales = groups * (tiny ? 1 : 2);
    id<MTLBuffer> b = m->allocate(weights + scales * (symmetric ? 1 : 2));
    if (!b) return fail("not enough memory for the model");
    const File& f = m->files[file];
    char* to = (char*)b.contents;
    if (!ggml::convert(f.path.c_str(), f.data_start + offset, type, in, rows, from_row,
                       from_columns, bits, (uint8_t*)to, (uint16_t*)(to + weights),
                       symmetric ? nullptr : (uint16_t*)(to + weights) + groups))
      return fail(std::string("cannot read ") + name + " from " + f.path);
    const std::string n = name;
    m->tensors[n + ".weight"] = Tensor{0, 0, weights, {b, 0}};
    m->tensors[n + ".scales"] = Tensor{0, 0, scales, {b, weights}};
    if (tiny) return 0;
    if (symmetric) m->symmetric.insert(n);
    else m->tensors[n + ".biases"] = Tensor{0, 0, groups * 2, {b, weights + groups * 2}};
    return 0;
  }
}

int ulm_set_ggml_table(ulm_engine* m, const char* name, int file, uint64_t offset, int type,
                       int in, uint64_t first, uint64_t rows) {
  if (file < 0 || file >= (int)m->files.size()) return fail("no such file");
  const File& f = m->files[file];
  const uint64_t row = ggml::row_bytes(type, in);
  if (!row || row > kLongestRow || type == ggml::MXFP4 || m->c.group != ggml::kGroup ||
      (m->c.bits != 8 && m->c.other_bits != 8))
    return fail(std::string("cannot read the type of ") + name);
  const uint64_t start = f.data_start + offset;
  if (start > f.size || first + rows > (f.size - start) / row)
    return fail(std::string("bad offset for ") + name);
  m->ggml_tables[name] = {file, type, in, start + first * row, rows};
  return 0;
}

int ulm_finalize(ulm_engine* m) {
  @autoreleasepool {
    const ulm_config& c = m->c;
    if (!load_tensors(m)) return -1;
    if (!m->find("model.embed_tokens", c.dim, c.vocab, m->embedding, kNever)) return -1;
    if (c.streams > 1 ? !find_streams(m, "model.hyper_connection_mixer.", false, m->mixer)
                      : !m->find("model.norm.weight", c.dim * 2, m->final_norm))
      return -1;
    if (c.lookup.size && !find_lookup(m)) return -1;
    const int inputs = c.layers * c.layer_input;
    if (inputs &&
        (!m->find("model.embed_tokens_per_layer", inputs, c.vocab, m->input_table) ||
         !m->find("model.per_layer_model_projection", c.dim, inputs, m->project_inputs, kNever) ||
         !m->find("model.per_layer_projection_norm.weight", c.layer_input * 2, m->inputs_norm)))
      return -1;
    if (m->tensors.count("lm_head.weight")) {
      if (!m->find("lm_head", c.dim, c.vocab, m->head, kNever)) return -1;
    } else {
      m->head = m->embedding;
    }
    for (int i = 0; i < c.layers; i++) {
      Layer& l = m->layers[i];
      const std::string p = "model.layers." + std::to_string(i) + ".";
      if (l.kind < 0 ? !find_delta(m, p + "linear_attn.", l) : !find_attention(m, p, l)) return -1;
      // One more expert, which every token goes through, is a plain MLP too.
      const bool shared = c.hidden && c.experts && !c.gemma;
      const std::string mlp = p + (shared ? "mlp.shared_expert." : "mlp.");
      const int hidden = l.source < 0 ? c.hidden : c.shared_hidden;
      if (hidden && (!m->find(mlp + "gate_proj", c.dim, hidden, l.gate, kMlp) ||
                     !m->find(mlp + "up_proj", c.dim, hidden, l.up, kMlp) ||
                     !m->find(mlp + "down_proj", hidden, c.dim, l.down, kAlone)))
        return -1;
      // These are small, so the 16-bit products cost little.
      if (c.layer_input &&
          (!m->find(p + "per_layer_input_gate", c.dim, c.layer_input, l.input_gate, kNever) ||
           !m->find(p + "per_layer_projection", c.layer_input, c.dim, l.input_up, kNever)))
        return -1;
      if (shared &&
          !(l.share = m->read_row(p + "mlp.shared_expert_gate", c.dim)))
        return -1;
      if (c.experts) {
        const std::string router = p + (c.gemma     ? "router.proj"
                                        : c.gpt_oss ? "mlp.router"
                                                    : "mlp.gate");
        const std::string experts = p + (c.gemma     ? "experts.switch_glu."
                                         : c.gpt_oss ? "mlp.experts."
                                                     : "mlp.switch_mlp.");
        l.router.in = c.dim, l.router.out = c.experts;
        const bool found_router =
            c.dense_router
                ? m->find(router + ".weight", (uint64_t)c.dim * c.experts * 2, l.router.weight)
                : m->find(router, c.dim, c.experts, l.router, kNever);
        if (!found_router ||
            (c.gpt_oss && !m->find(router + ".bias", c.experts * 2, l.router_bias)) ||
            !m->find_experts(experts + "gate_proj", c.dim, c.expert_hidden, l.expert_gate) ||
            !m->find_experts(experts + "up_proj", c.dim, c.expert_hidden, l.expert_up) ||
            !m->find_experts(experts + "down_proj", c.expert_hidden, c.dim, l.expert_down))
          return -1;
      }
      if (c.index_heads && l.kind >= 0 && !find_index(m, p + "self_attn.indexer.", l)) return -1;
      if (c.streams > 1) {
        if (!find_streams(m, p + "attn_hyper_connection.", true, l.before_attention) ||
            !find_streams(m, p + "mlp_hyper_connection.", true, l.before_mlps))
          return -1;
        continue;
      }
      const auto vector = [&](const char* name, int size, Span& span) {
        return m->find(p + name, size * 2, span);
      };
      // In Gemma, post_attention_layernorm is for what attention made, not for the MLP's input.
      bool found = vector("input_layernorm.weight", c.dim, l.attention_norm) &&
                   vector("post_attention_layernorm.weight", c.dim,
                          c.gemma ? l.after_attention : l.mlp_norm);
      if (c.gemma)
        found = found && vector("pre_feedforward_layernorm.weight", c.dim, l.mlp_norm) &&
                vector("post_feedforward_layernorm.weight", c.dim, l.after_mlps);
      if (c.gemma == 4) found = found && vector("layer_scalar", 1, l.scale);
      if (c.layer_input)
        found = found && vector("post_per_layer_input_norm.weight", c.dim, l.after_input);
      if (c.gemma && c.experts)
        found = found && vector("pre_feedforward_layernorm_2.weight", c.dim, l.expert_norm) &&
                vector("post_feedforward_layernorm_1.weight", c.dim, l.after_plain) &&
                vector("post_feedforward_layernorm_2.weight", c.dim, l.after_experts) &&
                vector("router.scale", c.dim, l.router_norm) &&
                vector("router.per_expert_scale", c.experts, l.expert_scales);
      if (!found) return -1;
    }
    if (m->rounded) {
      bool enough = true;
      const auto build = [&](const char* name, int in, int out, int variant) {
        id<MTLComputePipelineState> p =
            m->pipeline(name, in, out, false, 1, 1, 1, false, variant);
        enough = enough && (!p || max_threads(p) >= 128);
        return p;
      };
      for (const Layer& l : m->layers) {
        const int inner = l.expert_gate.variant, outer = l.expert_down.variant;
        const int hidden = l.source < 0 ? c.hidden : c.shared_hidden;
        auto& mlp = m->mlp_int8[l.source >= 0][l.gate.variant / kSymmetric];
        if (hidden && !(mlp = build("mlp_int8", c.dim, hidden, l.gate.variant & kSymmetric)))
          return -1;
        if (c.experts && (!(m->expert_in[inner][2] =
                                build("expert_in_int8", c.dim, c.expert_hidden, inner)) ||
                          !(m->expert_out[outer][2] =
                                build("expert_out_int8", c.expert_hidden, c.dim, outer))))
          return -1;
      }
      for (const Linear* i : {&m->lookup.key, &m->lookup.value})
        enough = enough && (!i->int8 || max_threads(i->int8) >= 128);
      for (Layer& l : m->layers)
        for (const Linear* i : l.matrices()) {
          if (!i->int8_table) continue;
          enough = enough && (!i->int8 || max_threads(i->int8) >= 128);
          enough = enough && max_threads(m->table_kernel(*i)) >= 256;
        }
      if (!report_threads(enough, "8-bit prompt", "16-bit ones")) m->rounded = nil;
    }
    if (!make_int8_tables(m)) return -1;
    if (c.guesser.layers && !find_guesser(m)) return -1;
    if (m->rounded)
      for (Layer& l : m->layers)
        for (Linear* i : {&l.expert_gate, &l.expert_up, &l.expert_down})
          i->scales = i->biases = Span();
    if (!m->rounded) m->resident.insert(m->resident.end(), m->loading.begin(), m->loading.end());
    m->loading.clear();
    m->tensors.clear();
    if (c.experts) {
      const char *in[] = {"expert_in1", "expert_in4"}, *out[] = {"expert_out1", "expert_out4"};
      const bool tables = m->rounded != nil;
      if (c.gpt_oss && m->tensor && c.dim % 64 == 0 && c.expert_hidden % 64 == 0 &&
          slots_match(m, "tiny_check", "large-step expert", "ones for small steps")) {
        m->expert_in[0][2] = m->pipeline("expert_in_tiny", c.dim, c.expert_hidden);
        m->expert_out[0][2] = m->pipeline("expert_out_tiny", c.expert_hidden, c.dim);
        if (!m->expert_in[0][2] || !m->expert_out[0][2]) return -1;
        m->tiny = report_threads(
            MIN(max_threads(m->expert_in[0][2]), max_threads(m->expert_out[0][2])) >= 128,
            "large-step expert", "ones for small steps");
      }
      for (const Layer& l : m->layers) {
        const int inner = l.expert_gate.variant, outer = l.expert_down.variant;
        if (inner != l.expert_up.variant)
          return fail("the two matrices that an expert starts with need the same format");
        for (int size = 0; size < 2; size++) {
          const auto first = m->expert_in[inner][size] = m->pipeline(
              in[size], c.dim, c.expert_hidden, false, 1, 1, 1, tables, inner);
          const auto second = m->expert_out[outer][size] = m->pipeline(
              out[size], c.expert_hidden, c.dim, false, 1, 1, 1, tables, outer);
          if (!first || !second) return -1;
          if (MIN(max_threads(first), max_threads(second)) < 64)
            return fail("this GPU runs too few threads per threadgroup");
        }
      }
      m->route = m->pipeline("route");
      m->expert_sum = m->pipeline("expert_sum");
      if (!m->route || !m->expert_sum) return -1;
      if (max_threads(m->route) < 32 || max_threads(m->expert_sum) < 256)
        return fail("this GPU runs too few threads per threadgroup");
    }
    if (c.dense_router) {
      m->dense_router[0] = m->pipeline("dense_router1");
      m->dense_router[1] = m->pipeline("dense_router4");
      if (!m->dense_router[0] || !m->dense_router[1]) return -1;
    }
    if (c.streams > 1) {
      const char* names[] = {"norm_streams", "add_attention_streams", "add_mlp_streams"};
      for (int i = 0; i < 3; i++) m->add_streams[i] = m->pipeline(names[i]);
      m->squeeze = m->pipeline("squeeze");
      m->mix_streams = m->pipeline("mix_streams");
      for (id<MTLComputePipelineState> i : {m->add_streams[0], m->add_streams[1],
                                            m->add_streams[2], m->squeeze, m->mix_streams}) {
        if (!i) return -1;
        if (max_threads(i) < 256) return fail("this GPU runs too few threads per threadgroup");
      }
    }
    if (c.index_heads) {
      m->index_tokens = m->pipeline("index_tokens");
      m->choose_groups = m->pipeline("choose_groups");
      if (!m->index_tokens || !m->choose_groups) return -1;
    }
    m->embed = m->pipeline("embed", 0, 0, false, 1, 1, 1, false, m->embedding.variant);
    if (c.gpt_oss) {
      if (!(m->no_bias = m->allocate(c.dim * 2))) return -1;
      memset(m->no_bias.contents, 0, c.dim * 2);
    }
    m->norm = m->pipeline("add_norm", 0, 0, false);
    m->add_norm = m->pipeline("add_norm", 0, 0, true);
    m->swiglu = m->pipeline("swiglu");
    if (c.gemma) {
      m->add_attention = m->pipeline("add_attention");
      m->add_mlps = m->pipeline("add_mlps");
      if (!m->add_attention || !m->add_mlps) return -1;
      if (MIN(max_threads(m->add_attention), max_threads(m->add_mlps)) < 256)
        return fail("this GPU runs too few threads per threadgroup");
    }
    if (c.layer_input) {
      m->make_inputs = m->pipeline("make_layer_inputs", 0, 0, false, 1, 1, 1, false,
                                   m->input_table.variant);
      m->gate_input = m->pipeline("gate_layer_input");
      m->gather_inputs = m->pipeline("gather", inputs);
      if (!m->make_inputs || !m->gate_input || !m->gather_inputs) return -1;
      if (MIN(max_threads(m->gate_input), max_threads(m->gather_inputs)) < 256)
        return fail("this GPU runs too few threads per threadgroup");
    }
    if (c.experts && c.hidden && !c.gemma) {
      if (!(m->add_shared = m->pipeline("add_shared"))) return -1;
      if (max_threads(m->add_shared) < 256)
        return fail("this GPU runs too few threads per threadgroup");
    }
    if (c.delta_values) {
      m->delta_few = m->pipeline("delta_few");
      m->delta_inputs = m->pipeline("delta_inputs");
      m->delta_run = m->pipeline("delta_run");
      m->delta_gate = m->pipeline("delta_gate");
      if (!m->delta_few || !m->delta_inputs || !m->delta_run || !m->delta_gate) return -1;
      while (m->delta_sgs * 32 > max_threads(m->delta_few)) m->delta_sgs /= 2;
    }
    m->prompt_attention =
        m->tensor && slots_match(m, "attention_check", "prompt attention", "single-token ones");
    const int memory = m->device.maxThreadgroupMemoryLength - 16;
    bool enough = true;
    for (Attention& a : m->attention) {
      if (!a.library) continue;
      const auto build = [&](const char* name) {
        return m->build(a.library, name, [MTLFunctionConstantValues new]);
      };
      a.kv_write = build("kv_write");
      a.rotate = build("rotate");
      a.single = build("attention");
      if (!a.kv_write || !a.rotate || !a.single) return -1;
      // As many simdgroups as the threadgroup memory and the kernel's registers allow.
      a.sgs = MIN(MIN(16, memory / (a.share * (a.c.head_dim * 4 + 8))), max_threads(a.single) / 32);
      if (c.index_heads) {
        a.single_chosen = m->build(a.library, "attention", [MTLFunctionConstantValues new], true);
        if (!a.single_chosen) return -1;
        a.sgs = MIN(a.sgs, max_threads(a.single_chosen) / 32);
      }
      if (a.sgs < 1) return fail("the attention heads are too large for this GPU");
      const bool guesser = &a == &m->attention[ULM_KINDS];  // its steps are too short
      if (!m->prompt_attention || guesser) continue;
      if (!(a.prompt = build("prompt_attention"))) return -1;
      const int threads = a.split > 1 ? 32 * a.split : kRun * 2 * a.share;
      enough = enough && max_threads(a.prompt) >= threads;
      if (!c.index_heads) continue;
      a.prompt_chosen =
          m->build(a.library, "prompt_attention", [MTLFunctionConstantValues new], true);
      if (!a.prompt_chosen) return -1;
      enough = enough && max_threads(a.prompt_chosen) >= threads;
    }
    if (!report_threads(enough, "prompt attention", "single-token ones"))
      m->prompt_attention = false;
    m->gather = m->pipeline("gather", c.dim);
    m->sample = m->pipeline("sample");
    if (!m->embed || !m->norm || !m->add_norm || !m->swiglu || !m->gather || !m->sample)
      return -1;
    for (id<MTLComputePipelineState> p : {m->embed, m->norm, m->add_norm, m->swiglu, m->gather})
      if (max_threads(p) < 256)
        return fail("this GPU runs too few threads per threadgroup");

    // Keep weights and KV wired so that steps do not pay for residency.
    if (@available(macOS 15.0, *)) {
      MTLResidencySetDescriptor* d = [MTLResidencySetDescriptor new];
      d.initialCapacity = m->resident.size();
      NSError* error = nil;
      id<MTLResidencySet> set = [m->device newResidencySetWithDescriptor:d error:&error];
      if (set) {
        for (id<MTLBuffer> b : m->resident) [set addAllocation:b];
        [set commit];
        [set requestResidency];
        [m->queue addResidencySet:set];
        m->residency = set;
        start_refresh(m);
      }
    }
    return 0;
  }
}

int ulm_grow(ulm_engine* m, int blocks) {
  @autoreleasepool {
    ulm_config& c = m->c;
    if (blocks <= c.blocks) return fail("the KV cache can only grow");
    for (const Slot& s : m->slots) [s.commands waitUntilCompleted];
    // One layer at a time, so that few of them are in memory twice.
    for (Layer* i : m->all_layers()) @autoreleasepool {
      Layer& l = *i;
      if (l.kind < 0 || l.source >= 0) continue;
      const ulm_attention& a = m->attention[l.kind].c;
      const uint64_t block = (uint64_t)a.kv_heads * c.block_tokens * a.head_dim * 2;
      id<MTLCommandBuffer> commands = [m->queue commandBuffer];
      id<MTLBlitCommandEncoder> e = [commands blitCommandEncoder];
      std::vector<id<MTLBuffer>> added, removed;
      std::vector<std::pair<id<MTLBuffer> __strong*, uint64_t>> all = {{&l.keys, block},
                                                                       {&l.values, block}};
      if (l.index_keys) {
        const uint64_t keys = c.block_tokens * kIndexDim * 2;
        all.insert(all.end(), {{&l.index_keys, keys}, {&l.index_pools, keys / kPool}});
      }
      std::vector<id<MTLBuffer> __strong*> places;
      for (const auto& [old, block] : all) {
        if ((*old).length >= blocks * block) continue;  // a call before ran out of memory
        id<MTLBuffer> larger = [m->device newBufferWithLength:blocks * block
                                                      options:MTLResourceStorageModeShared];
        if (!larger) {
          [e endEncoding];
          return fail("not enough memory for a larger KV cache");
        }
        [e copyFromBuffer:*old sourceOffset:0 toBuffer:larger destinationOffset:0
                     size:c.blocks * block];
        added.push_back(larger), removed.push_back(*old), places.push_back(old);
      }
      [e endEncoding];
      [commands commit];
      [commands waitUntilCompleted];
      if (commands.error) return fail("cannot grow the KV cache: " + describe(commands.error));
      if (added.empty()) continue;
      for (size_t i = 0; i < added.size(); i++) {
        *places[i] = added[i];
        std::replace(m->resident.begin(), m->resident.end(), removed[i], added[i]);
      }
      if (!m->residency) continue;
      dispatch_sync(m->refresh_queue, ^{  // which uses the set too
        if (@available(macOS 15.0, *)) {
          id<MTLResidencySet> set = m->residency;
          for (id<MTLBuffer> b : removed) [set removeAllocation:b];
          for (id<MTLBuffer> b : added) [set addAllocation:b];
          [set commit];
        }
      });
    }
    c.blocks = blocks;
    return 0;
  }
}

// Makes what only steps with given vectors or ends need.
bool prepare_given(ulm_engine* m, Slot& s, Slot& late, bool given, bool ahead, bool placed) {
  const ulm_config& c = m->c;
  const auto make = [&](id<MTLBuffer> __strong& b, uint64_t bytes) {
    if (!b) b = [m->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    return b || !fail("not enough memory for the vectors of images");
  };
  if (given) {
    if (!m->place && !(m->place = m->pipeline("place"))) return false;
    if (!make(s.given, (uint64_t)c.max_tokens * c.dim * 2)) return false;
    if (!make(s.given_rows, c.max_tokens * 4)) return false;
  }
  if (placed) {
    if (!make(s.places, c.max_tokens * 12)) return false;
    for (int i = 0; i < c.kinds; i++) {
      Attention& a = m->attention[i];
      const auto build = [&](const char* name) {
        return m->build(a.library, name, [MTLFunctionConstantValues new], false, false, true);
      };
      if (!a.write_placed && !(a.write_placed = build("kv_write"))) return false;
      if (!a.rotate_placed && !(a.rotate_placed = build("rotate"))) return false;
    }
    if (c.index_heads) {
      if (!make(s.group_places, c.max_tokens * 12)) return false;
      if (!m->index_placed)
        m->index_placed = m->build(m->library, "index_tokens", [MTLFunctionConstantValues new],
                                   false, false, true);
      if (!m->index_placed) return false;
    }
  }
  if (!ahead) return true;
  // Kernels read whole runs, also past the last token.
  if (!make(s.ahead_ends, (c.max_tokens + kRun) * 4)) return false;
  if (c.shared && !make(late.ahead_ends, (c.max_tokens + kRun) * 4)) return false;
  for (int i = 0; i < c.kinds; i++) {
    Attention& a = m->attention[i];
    if (!sees_ahead(m, a) || a.single_ahead) continue;
    const auto build = [&](const char* name) {
      return m->build(a.library, name, [MTLFunctionConstantValues new], false, true);
    };
    if (m->prompt_attention) {
      if (!(a.prompt_ahead = build("prompt_attention"))) return false;
      if (max_threads(a.prompt_ahead) < (a.split > 1 ? 32 * a.split : kRun * 2 * a.share))
        return !fail("this GPU runs too few threads per threadgroup for images");
    }
    id<MTLComputePipelineState> single = build("attention");
    if (!single) return false;
    a.sgs_ahead = MIN(a.sgs, max_threads(single) / 32);
    if (a.sgs_ahead < 1) return !fail("the attention heads are too large for this GPU");
    a.single_ahead = single;
  }
  return true;
}

int ulm_submit(ulm_engine* m, int n, const int32_t* tokens, const int32_t* pos, const int32_t* seq,
              int n_seqs, const int32_t* tables, int n_out, const int32_t* out_rows,
              const ulm_sample* samples, int n_hidden, const int32_t* hidden_rows,
              const ulm_state* states, int n_given, const int32_t* given_rows,
              const uint16_t* given, const int32_t* ends, const int32_t* places,
              const int32_t* group_places) {
  @autoreleasepool {
    const ulm_config& c = m->c;
    if (n < 1 || n > c.max_tokens || n_seqs < 1 || n_seqs > c.max_tokens || n_out < 0 ||
        n_out > c.max_outputs || n_hidden < 0 || n_hidden > c.max_tokens)
      return fail("step is empty or too large");
    m->last_step = now();
    if (m->resting.exchange(false)) set_refresh(m);
    if (n_out && !m->head.qmv[0]) return fail("this model cannot generate text");
    // An index outside its table would make the GPU write to arbitrary memory.
    for (int i = 0; i < n; i++) {
      if (tokens[i] >= c.vocab || tokens[i] < -c.max_outputs) return fail("token id out of range");
      if (seq[i] < 0 || seq[i] >= n_seqs) return fail("sequence index out of range");
      if (pos[i] < 0 || pos[i] >= c.max_blocks * c.block_tokens)
        return fail("position out of range");
    }
    for (int i = 0; i < n_seqs * c.max_blocks; i++)
      if (tables[i] < 0 || tables[i] >= c.blocks) return fail("block index out of range");
    for (int i = 0; i < n_out; i++)
      if (out_rows[i] < 0 || out_rows[i] >= n) return fail("output row out of range");
    for (int i = 0; i < n_hidden; i++)
      if (hidden_rows[i] < 0 || hidden_rows[i] >= n) return fail("hidden row out of range");
    if (n_given < 0 || n_given > n) return fail("too many given vectors");
    for (int i = 0; i < n_given; i++)
      if (given_rows[i] < 0 || given_rows[i] >= n) return fail("given row out of range");
    if (places && c.shared) return fail("this model has no places for tokens of images");
    if (places && c.index_heads && !group_places) return fail("groups of tokens need places too");
    bool ahead = false;
    for (int i = 0; ends && i < n; i++) {
      if (ends[i] < pos[i]) return fail("a token must see itself");
      if (ends[i] == pos[i]) continue;
      ahead = true;
      if (i + 1 == n || seq[i + 1] != seq[i] || pos[i + 1] != pos[i] + 1 || ends[i + 1] < ends[i])
        return fail("a token sees others that are not in its step");
    }
    std::vector<int32_t> stretches;  // first token and count of every sequence
    std::vector<ulm_state> copies;
    bool keeps = false;
    if (c.delta_values) {
      if (!states) return fail("this model needs states");
      std::vector<bool> taken(c.states), seen(n_seqs);
      const auto take = [&](int state) {
        const bool free = state >= 0 && state < c.states && !taken[state];
        if (free) taken[state] = true;
        return free;
      };
      for (int i = 0; i < n_seqs; i++) {
        if (!take(states[i].state)) return fail("every sequence needs a state of its own");
        if (states[i].keep_at && !take(states[i].keep_in)) return fail("cannot keep a state there");
        if (states[i].from >= 0) copies.push_back(states[i]);
        keeps |= states[i].keep_at != 0;
      }
      for (const ulm_state& copy : copies)
        if (copy.from >= c.states || taken[copy.from]) return fail("cannot copy that state");
      for (int i = 0, end; i < n; i = end) {
        for (end = i + 1; end < n && seq[end] == seq[i]; end++)
          if (pos[end] != pos[end - 1] + 1) return fail("a sequence skips a position");
        if (seen[seq[i]]) return fail("the tokens of a sequence do not follow each other");
        seen[seq[i]] = true;
        // The last tokens of a sequence can be replaced, but only if there are notes of them.
        const ulm_state& use = states[seq[i]];
        const bool again = pos[i] && use.from < 0;
        if (again && (pos[i] < m->whole[use.state] || pos[i] > m->ends[use.state]))
          return fail("the state is not at that position");
        stretches.insert(stretches.end(), {i, end - i});
      }
    }

    const int index = m->next_slot;
    Slot& s = m->slots[index];
    if (s.commands) return fail("too many steps in flight");
    if ((n_given || ahead || places) &&
        !prepare_given(m, s, m->late[index], n_given, ahead, places))
      return -1;
    s.n_given = n_given;
    s.ahead = ahead;
    s.placed = places;
    if (places) memcpy(s.places.contents, places, n * 12);
    if (places && c.index_heads) memcpy(s.group_places.contents, group_places, n * 12);
    if (n_given) {
      memcpy(s.given.contents, given, (size_t)n_given * c.dim * 2);
      memcpy(s.given_rows.contents, given_rows, n_given * 4);
    }
    if (ahead) memcpy(s.ahead_ends.contents, ends, n * 4);
    memcpy(s.tokens.contents, tokens, n * 4);
    memcpy(s.pos.contents, pos, n * 4);
    memcpy(s.seq.contents, seq, n * 4);
    memcpy(s.tables.contents, tables, (size_t)n_seqs * c.max_blocks * 4);
    memcpy(s.out_rows.contents, out_rows, n_out * 4);
    memcpy(s.samples.contents, samples, n_out * sizeof(ulm_sample));
    memcpy(s.hidden_rows.contents, hidden_rows, n_hidden * 4);
    memcpy(s.stretches.contents, stretches.data(), stretches.size() * 4);
    s.n_stretches = (int)stretches.size() / 2;
    s.few = 0;
    for (int k = 0; k < s.n_stretches; k++) {
      const int first = stretches[2 * k], count = stretches[2 * k + 1];
      ulm_state use = states[seq[first]];
      if (!pos[first] || use.from >= 0) m->whole[use.state] = pos[first];
      use.from = pos[first] - m->whole[use.state];  // from now on, the number of notes
      ((ulm_state*)s.states.contents)[seq[first]] = use;
      s.few = MAX(s.few, !pos[first] || use.from + count > kNotes ? kFew + 1 : count);
    }
    if (keeps || s.few > kFew) s.few = 0;
    for (int k = 0; k < s.n_stretches; k++) {
      const int first = stretches[2 * k], end = pos[first] + stretches[2 * k + 1];
      const ulm_state& use = ((const ulm_state*)s.states.contents)[seq[first]];
      m->ends[use.state] = end;
      if (!s.few) m->whole[use.state] = end;
      else if (use.from >= kLate) m->whole[use.state] += kLate;
      if (use.keep_at) m->whole[use.keep_in] = m->ends[use.keep_in] = use.keep_at;
    }
    s.n_out = n_out;
    s.n_hidden = n_hidden;
    split_step(m, s, n);
    s.several = n > n_seqs;
    s.n_kept = -1;
    if (c.shared && !m->trace) keep_rows(m, s, m->late[index], n);
    s.chooses = false;
    for (int i = 0; i < n && c.index_heads; i++)
      s.chooses |= (pos[i] + 1) / kPool > c.index_most;
    if (c.lookup.size)
      start_lookup(m, s, m->slots[m->previous_slot], tokens, pos, seq, n, states, copies);

    id<MTLCommandBuffer> commands = [m->queue commandBufferWithUnretainedReferences];
    if (!copies.empty()) encode_copies(m, [commands blitCommandEncoder], copies);
    Encoder e = [commands computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    m->several = s.several;
    encode_step(m, commands, e, s, m->slots[m->previous_slot].out, n);
    if (s.n_kept > 0) swap_late(m);
    if (c.guesser.layers) encode_context(m, e, s, n);
    [e endEncoding];
    [commands commit];
    s.commands = commands;
    m->previous_slot = index;
    m->next_slot = (index + 1) % ULM_SLOTS;
    return index;
  }
}

int ulm_guess(ulm_engine* m, int token, int pos, const int32_t* table, int size, int n_out,
              int32_t* tokens, float* scores, uint16_t* vectors, double* gpu_seconds) {
  @autoreleasepool {
    const ulm_config& c = m->c;
    Guesser& g = m->guesser;
    if (!c.guesser.layers) return fail("this model has no guesser");
    if (size < 2 || size > c.guesser.block || n_out < 1 || n_out >= size)
      return fail("bad number of guesses");
    if (token < 0 || token >= c.vocab) return fail("token id out of range");
    if (pos < 0 || pos + size > c.max_blocks * c.block_tokens) return fail("position out of range");
    for (int i = 0; i < c.max_blocks; i++)
      if (table[i] < 0 || table[i] >= c.blocks) return fail("block index out of range");
    for (const Slot& s : m->slots)
      if (s.commands) return fail("a step is still running");
    m->last_step = now();
    if (m->resting.exchange(false)) set_refresh(m);
    memcpy(g.slot.tables.contents, table, c.max_blocks * 4);
    for (int i = 0; i < size; i++) {
      ((int*)g.slot.tokens.contents)[i] = i ? c.guesser.mask : token;
      ((int*)g.slot.pos.contents)[i] = pos + i;
      ((int*)g.ends.contents)[i] = pos + size - 1;
    }
    g.slot.n_singles = size;
    id<MTLCommandBuffer> commands = [m->queue commandBufferWithUnretainedReferences];
    Encoder e = [commands computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    encode_guess(m, e, size, n_out);
    [e endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.error) return fail("the GPU failed to guess: " + describe(commands.error));
    if (gpu_seconds) *gpu_seconds = commands.GPUEndTime - commands.GPUStartTime;
    memcpy(tokens, g.tokens.contents, n_out * ULM_BEST * 4);
    memcpy(scores, g.scores.contents, n_out * ULM_BEST * 4);
    memcpy(vectors, g.vectors.contents, (size_t)n_out * c.guesser.rank * 2);
    return 0;
  }
}

int ulm_wait(ulm_engine* m, int slot, int32_t* out, double* gpu_seconds) {
  @autoreleasepool {
    if (slot < 0 || slot >= ULM_SLOTS || !m->slots[slot].commands) return fail("no such step");
    Slot& s = m->slots[slot];
    [s.commands waitUntilCompleted];
    id<MTLCommandBuffer> commands = s.commands;
    s.commands = nil;
    if (commands.status == MTLCommandBufferStatusError)
      return fail("GPU step failed: " + describe(commands.error));
    if (s.lost.exchange(false)) return fail("cannot read the lookup tables of this model");
    if (gpu_seconds) *gpu_seconds = commands.GPUEndTime - commands.GPUStartTime;
    memcpy(out, s.out.contents, s.n_out * 4);
    return 0;
  }
}

const uint16_t* ulm_logits(ulm_engine* m, int slot) {
  return (const uint16_t*)m->slots[slot].logits.contents;
}

const uint16_t* ulm_hidden(ulm_engine* m, int slot) {
  return (const uint16_t*)m->slots[slot].hidden.contents;
}

int ulm_set_trace(ulm_engine* m, int on) {
  @autoreleasepool {
    for (const Slot& s : m->slots)
      if (s.commands) return fail("a step is still running");
    m->trace = nil;
    if (!on) return 0;
    if (!m->keep && !(m->keep = m->pipeline("keep"))) return -1;
    const uint64_t bytes =
        (uint64_t)(m->c.layers + 1) * m->c.max_tokens * m->c.dim * m->c.streams * 2;
    m->trace = [m->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    return m->trace ? 0 : fail("not enough memory for the hidden states");
  }
}

const uint16_t* ulm_trace(ulm_engine* m) { return (const uint16_t*)m->trace.contents; }
