// A small C interface for running Metal kernels from Python, for models that are not built
// like a language model. Python lays out the memory and lists the kernels of a step, and this
// encodes the whole list at once.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ulm_gpu ulm_gpu;

const char* ulm_gpu_error(void);  // why the last call of this thread failed
ulm_gpu* ulm_gpu_create(void);
void ulm_gpu_destroy(ulm_gpu*);
const char* ulm_gpu_name(ulm_gpu*);
int ulm_gpu_has_accelerators(ulm_gpu*);

// These return an id, or -1 on failure.
int ulm_gpu_library(ulm_gpu*, const char* source, int tensor);
int ulm_gpu_pipeline(ulm_gpu*, int library, const char* name, const int32_t* constants, int count);
int ulm_gpu_buffer(ulm_gpu*, uint64_t bytes);
// Maps a file read-only, without copying it.
int ulm_gpu_file(ulm_gpu*, const char* path, uint64_t* size);

int ulm_gpu_threads(ulm_gpu*, int pipeline);  // the most that a threadgroup may have
void* ulm_gpu_contents(ulm_gpu*, int buffer);
void ulm_gpu_free(ulm_gpu*, int buffer);

// Runs a list of operations and waits for them. Each is a row of numbers:
//   pipeline, whether to wait for the operations before it,
//   count of buffers, then buffer and offset of each,
//   count of 32-bit constants, then the constants, which are bound after the buffers,
//   count of threadgroup allocations, then the bytes of each,
//   threadgroups in x, y and z, threads per threadgroup.
// A pipeline of -1 stands alone and ends a command buffer. seconds gets the GPU time of each
// command buffer, up to `count` of them.
int ulm_gpu_run(ulm_gpu*, const int64_t* program, int64_t length, double* seconds, int count);

#ifdef __cplusplus
}
#endif
