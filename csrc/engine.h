// C interface to the Metal engine. Python calls it through ctypes.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ULM_KINDS 2

// The attention of some layers of a model.
typedef struct {
  int32_t kv_heads, head_dim;
  int32_t window;         // tokens that a token attends to, itself included, or 0 for all
  int32_t shared_values;  // the keys, before their norm and rotation, are also the values
  int32_t rotary;         // head elements that are rotated by position, from the first on
} ulm_attention;

#define ULM_SOURCES 8
#define ULM_BEST 16

// A small model that was trained to guess the next tokens of this one, from what some of its
// layers make of the text (DFlash 2). It shares this one's embedding and output matrix.
typedef struct {
  int32_t layers;  // 0 without one
  ulm_attention attention;
  int32_t heads, hidden;
  int32_t block;    // tokens that it works on at the same time, the last known one included
  int32_t mask;     // the token that stands for one to guess
  int32_t rank;     // size of the vectors that ulm_guess gives
  int32_t sources;  // the number of layers it reads
  int32_t source[ULM_SOURCES];  // which ones, in this order
} ulm_guesser;

#define ULM_TABLES 32
#define ULM_NGRAM 4

// Tables that one layer looks the last tokens of a text up in, as Qwen4 does. They stay in the
// file, and the CPU reads the rows that a step needs. Every token gets one row of each table:
// with t[0] as the token and t[i] as the i-th before it, the first `each` tables use t[0] and
// t[1], the next ones also t[2], and so on. The row is the xor of all t[i] * factor[i] modulo
// the table's rows. From before the start of the text or an `end` token, only `end` is seen.
typedef struct {
  int32_t layer;  // which adds what it finds before its attention
  int32_t size;   // tokens that make a row, or 0 for models without tables
  int32_t each, width;  // width is the numbers in a row
  int32_t end;
  uint64_t factor[ULM_NGRAM];
  int64_t rows[ULM_TABLES];  // of (size - 1) * each tables
} ulm_lookup;

typedef struct {
  ulm_attention attention[ULM_KINDS];
  int32_t kinds;  // how many of these the model has
  int32_t vocab, dim, hidden, layers, heads;
  int32_t bits, group, qk_norm, bfloat;
  int32_t bias;          // queries, keys and values have one, and then no norm
  int32_t block_tokens;  // tokens per KV block
  int32_t blocks;        // KV blocks in the pool, until ulm_grow
  int32_t max_blocks;    // block table entries per sequence
  int32_t max_tokens;    // tokens per step
  int32_t max_outputs;   // sampled outputs per step
  int32_t tensor;        // use the neural accelerators when the GPU has them
  int32_t int8;          // round activations to 8 bits in large steps on them
  int32_t experts;       // experts per layer, or 0
  int32_t chosen;        // experts that each token goes through
  int32_t expert_hidden; // hidden is the size of the plain MLP, or 0 if there are only experts
  int32_t other_bits;    // weight bits of the matrices that do not have `bits`, or the same
  int32_t gemma;         // which generation of Gemma this is, 3 or 4, or 0 for other models
  int32_t gpt_oss;       // biases everywhere, attention sinks, and experts in MXFP4
  int32_t gated;         // queries come with a gate for what attention makes of them
  int32_t delta_keys;    // query and key heads of linear attention, or 0
  int32_t delta_values;  // its value heads
  int32_t delta_sigmoid; // the gate of its answers is a sigmoid, not a SiLU
  int32_t states;        // sequences that can have a state for it at the same time
  int32_t dense_router;  // the matrix that picks the experts is not quantized
  int32_t streams;       // vectors that a token has between the layers (hyper-connections), or 1
  int32_t squeezed;      // size of what their mixtures are made from
  int32_t index_heads;   // of the small attention that picks what the full one reads, or 0
  int32_t index_most;    // groups of 4 tokens that it picks
  int32_t shared;        // last layers that read the KV cache of the last one of their kind
                         // before them, and have none of their own
  int32_t shared_hidden; // size of the plain MLP in these
  int32_t layer_input;   // numbers that a token brings along for every layer, or 0
  float eps;
  float softcap;         // limit of the logits, or 0
  float score_scale;     // of the attention scores, or 0 for 1 / sqrt(head_dim)
  ulm_guesser guesser;
  ulm_lookup lookup;
} ulm_config;

typedef struct {
  float temperature;
  uint32_t seed;
} ulm_sample;

// What a step does with a sequence's state for linear attention.
typedef struct {
  int32_t state;    // the sequence's own, which starts again at position 0
  int32_t from;     // a state to copy there before the step, or -1
  int32_t keep_at;  // after this many tokens of the sequence, its state is also written to
  int32_t keep_in;  // this one. 0 for never
} ulm_state;

typedef struct ulm_engine ulm_engine;

// Functions that return int give 0 on success. ulm_error() describes the last
// failure on this thread.
const char* ulm_error(void);

// layer_kinds has the index of each layer's attention, or -1 for linear attention. inv_freq
// has head_dim / 2 rotary frequencies for every kind, one after the other, and then those of
// the guesser.
ulm_engine* ulm_create(const ulm_config* config, const char* kernel_source,
                       const int32_t* layer_kinds, const float* inv_freq);
void ulm_destroy(ulm_engine* e);

// Adds a safetensors file whose tensor data starts at data_start. Returns its index, or -1.
int ulm_add_file(ulm_engine* e, const char* path, uint64_t data_start);
// Names a tensor of size bytes at an offset from data_start. Those of the guesser start with
// "guesser.". Its matrices are not quantized yet, but bfloat. Tables for lookups stay in the file.
int ulm_set_tensor(ulm_engine* e, const char* name, int file, uint64_t offset, uint64_t size);
// Names a tensor whose size bytes are at data, which are copied.
int ulm_set_data(ulm_engine* e, const char* name, const void* data, uint64_t size);
// Makes the matrix name of [rows][in] with bits per weight from one in a GGUF file, which is at
// offset from data_start. type is its ggml_type. Row i was from_row[i] in the file, and the 32
// columns from i * 32 on were those from from_columns[i] * 32 on. Null is for the same order.
// symmetric is for types whose code in the middle is always 0. The matrix gets no biases then.
// MXFP4 keeps its tiny floats, and its scales take a byte.
int ulm_set_ggml(ulm_engine* e, const char* name, int file, uint64_t offset, int type, int in,
                 int rows, const int32_t* from_row, const int32_t* from_columns, int bits,
                 int symmetric);
// Names a table for lookups of [rows][in], whose first row is a later one of a matrix in a GGUF
// file. It stays in the file.
int ulm_set_ggml_table(ulm_engine* e, const char* name, int file, uint64_t offset, int type, int in,
                       uint64_t first, uint64_t rows);
// Loads the tensors, checks that every weight is present and compiles the pipelines.
int ulm_finalize(ulm_engine* e);

// Makes the pool this many KV blocks. The ones there are now keep their numbers and contents.
// Waits for the steps in flight, whose results can still be read.
int ulm_grow(ulm_engine* e, int blocks);

// Submits a step without waiting for it. tokens[i] < 0 means output -1-tokens[i]
// of the step submitted just before. tables is [n_seqs][max_blocks]. out_rows
// lists the tokens to sample after, and hidden_rows the tokens whose hidden state
// to keep. At most ULM_SLOTS steps can be in flight.
// With linear attention, a sequence's tokens must follow each other, and there is one of
// states for every sequence. A step can use a state for one purpose only, but copy from the
// same one several times.
// given has vectors [n_given][dim] in the model's type, which take the place of the embeddings
// of the tokens in given_rows. ends has the last position that every token sees in layers with a
// window, or is null if that is its own. A token that sees others after it must be in one step
// with them, and may not see further than they do.
// places has [n][3] places in time, height and width for the rotary embedding, which take turns
// with its frequencies. If it is null, those of a token are all its position. Selective attention
// also needs group_places, which are those of the first token of every token's group of four.
// Returns a slot for ulm_wait, or -1.
#define ULM_SLOTS 3
int ulm_submit(ulm_engine* e, int n, const int32_t* tokens, const int32_t* pos, const int32_t* seq,
              int n_seqs, const int32_t* tables, int n_out, const int32_t* out_rows,
              const ulm_sample* samples, int n_hidden, const int32_t* hidden_rows,
              const ulm_state* states, int n_given, const int32_t* given_rows,
              const uint16_t* given, const int32_t* ends, const int32_t* places,
              const int32_t* group_places);
// Waits for a step and copies its sampled tokens. gpu_seconds may be null.
int ulm_wait(ulm_engine* e, int slot, int32_t* out, double* gpu_seconds);
// Raw logits of a finished step, [n_out][vocab] in the model's type, before the softcap.
// Valid until the slot is used again.
const uint16_t* ulm_logits(ulm_engine* e, int slot);
// The hidden states a finished step kept, after the final norm: [n_hidden][dim].
const uint16_t* ulm_hidden(ulm_engine* e, int slot);

// Lets the guesser work on the token at pos, whose steps have not run yet, and the size - 1
// after it. All tokens before pos must have gone through ulm_submit, and the table must have
// room for all of these. For each of the first n_out tokens after pos, from the best one on:
// tokens and scores are [n_out][ULM_BEST], the most likely tokens and their logits. vectors is
// [n_out][rank] in the model's type and says how they fit to each other. Waits until it is
// done, so with no step in flight.
int ulm_guess(ulm_engine* e, int token, int pos, const int32_t* table, int size, int n_out,
              int32_t* tokens, float* scores, uint16_t* vectors, double* gpu_seconds);

// While on, every step also keeps the hidden states between the layers, in one place for all
// steps. So wait for a step and read them before submitting the next. Changing it needs no
// step in flight.
int ulm_set_trace(ulm_engine* e, int on);
// What the last step with n tokens kept: [layers + 1][n][streams][dim], from the first layer's input
// to the last one's output, before the final norm. Null unless ulm_set_trace is on.
const uint16_t* ulm_trace(ulm_engine* e);

// Multiplies n tokens [n][in] by one matrix of the first layer, such as "q", the way a
// step of n tokens does. y is [n][out]. "mlp" runs the whole plain MLP and "experts" the
// router and the experts. "gate" and "up" keep 16-bit activations as they are only rounded
// there. For tests, with no step in flight.
int ulm_multiply(ulm_engine* e, const char* name, const uint16_t* x, int n, uint16_t* y);

// Whether the kernels for the neural accelerators are in use.
int ulm_uses_tensor(ulm_engine* e);
// Whether large steps round activations to 8 bits.
int ulm_uses_int8(ulm_engine* e);
// Whether this GPU and macOS version can run them.
int ulm_has_accelerators(ulm_engine* e);
const char* ulm_device_name(ulm_engine* e);
uint64_t ulm_memory_budget(void);

#ifdef __cplusplus
}
#endif
