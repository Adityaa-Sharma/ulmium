// C interface to the Metal engine. Python calls it through ctypes.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  int32_t vocab, dim, hidden, layers, heads, kv_heads, head_dim;
  int32_t bits, group, qk_norm, bfloat;
  int32_t block_tokens;  // tokens per KV block
  int32_t blocks;        // KV blocks in the pool
  int32_t max_blocks;    // block table entries per sequence
  int32_t max_tokens;    // tokens per step
  int32_t max_seqs;      // sequences per step, and outputs per step
  int32_t tensor;        // use the neural accelerators when the GPU has them
  float eps;
} mv_config;

typedef struct {
  float temperature;
  uint32_t seed;
} mv_sample;

typedef struct mv_engine mv_engine;

// Functions that return int give 0 on success. mv_error() describes the last
// failure on this thread.
const char* mv_error(void);

mv_engine* mv_create(const mv_config* config, const char* kernel_source, const float* inv_freq);
void mv_destroy(mv_engine* e);

// Maps a safetensors file whose tensor data starts at data_start. Returns its
// index, or -1.
int mv_add_file(mv_engine* e, const char* path, uint64_t data_start);
// Names a tensor at an offset from data_start.
int mv_set_tensor(mv_engine* e, const char* name, int file, uint64_t offset);
// Checks that every weight is present and compiles the pipelines.
int mv_finalize(mv_engine* e);

// Submits a step without waiting for it. tokens[i] < 0 means output -1-tokens[i]
// of the step submitted just before. tables is [n_seqs][max_blocks]. out_rows
// lists the tokens to sample after. At most MV_SLOTS steps can be in flight.
// Returns a slot for mv_wait, or -1.
#define MV_SLOTS 3
int mv_submit(mv_engine* e, int n, const int32_t* tokens, const int32_t* pos, const int32_t* seq,
              int n_seqs, const int32_t* tables, int n_out, const int32_t* out_rows,
              const mv_sample* samples);
// Waits for a step and copies its sampled tokens. gpu_seconds may be null.
int mv_wait(mv_engine* e, int slot, int32_t* out, double* gpu_seconds);
// Raw logits of a finished step, [n_out][vocab] in the model's type. Valid until
// the slot is used again.
const uint16_t* mv_logits(mv_engine* e, int slot);

// Whether the kernels for the neural accelerators are in use.
int mv_uses_tensor(mv_engine* e);
// Whether this GPU and macOS version can run them.
int mv_has_accelerators(mv_engine* e);
const char* mv_device_name(mv_engine* e);
uint64_t mv_memory_budget(void);

#ifdef __cplusplus
}
#endif
