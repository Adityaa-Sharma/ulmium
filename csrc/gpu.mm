#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <string>
#include <vector>

#include "gpu.h"

namespace {

thread_local std::string g_error;

int fail(const std::string& message) {
  g_error = message;
  return -1;
}

std::string describe(NSError* error) {
  return error ? std::string(error.localizedDescription.UTF8String) : "unknown error";
}

}  // namespace

struct ulm_gpu {
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  id residency = nil;
  bool has_accelerators = false;
  std::vector<id<MTLLibrary>> libraries;
  std::vector<id<MTLComputePipelineState>> pipelines;
  std::vector<id<MTLBuffer>> buffers;  // nil once freed

  int add(id<MTLBuffer> b) {
    if (!b) return fail("not enough memory");
    if (@available(macOS 15.0, *)) {
      [(id<MTLResidencySet>)residency addAllocation:b];
      [(id<MTLResidencySet>)residency commit];
    }
    buffers.push_back(b);
    return (int)buffers.size() - 1;
  }
};

const char* ulm_gpu_error(void) { return g_error.c_str(); }

ulm_gpu* ulm_gpu_create(void) {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
      fail("no Metal device");
      return nullptr;
    }
    ulm_gpu* g = new ulm_gpu;
    g->device = device;
    g->queue = [device newCommandQueue];
    if (@available(macOS 15.0, *)) {
      id<MTLResidencySet> set =
          [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
      if (set) [g->queue addResidencySet:set];
      g->residency = set;
    }
    if (@available(macOS 26.4, *))
      g->has_accelerators = [device supportsFamily:MTLGPUFamilyMetal4] &&
                            [device supportsFamily:(MTLGPUFamily)1010 /* Apple10 */];
    return g;
  }
}

void ulm_gpu_destroy(ulm_gpu* g) {
  @autoreleasepool {
    delete g;
  }
}

const char* ulm_gpu_name(ulm_gpu* g) { return g->device.name.UTF8String; }

int ulm_gpu_has_accelerators(ulm_gpu* g) { return g->has_accelerators; }

int ulm_gpu_library(ulm_gpu* g, const char* source, int tensor) {
  @autoreleasepool {
    MTLCompileOptions* options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion3_1;
    if (@available(macOS 26.4, *))
      if (tensor) options.languageVersion = MTLLanguageVersion4_0;
    NSError* error = nil;
    id<MTLLibrary> l = [g->device newLibraryWithSource:@(source) options:options error:&error];
    if (!l) return fail("cannot compile the kernels: " + describe(error));
    g->libraries.push_back(l);
    return (int)g->libraries.size() - 1;
  }
}

int ulm_gpu_pipeline(ulm_gpu* g, int library, const char* name, const int32_t* constants,
                     int count) {
  @autoreleasepool {
    MTLFunctionConstantValues* values = [MTLFunctionConstantValues new];
    for (int i = 0; i < count; i++)
      [values setConstantValue:constants + i type:MTLDataTypeInt atIndex:i];
    NSError* error = nil;
    id<MTLFunction> f = [g->libraries[library] newFunctionWithName:@(name)
                                                    constantValues:values
                                                             error:&error];
    id<MTLComputePipelineState> p =
        f ? [g->device newComputePipelineStateWithFunction:f error:&error] : nil;
    if (!p) return fail(std::string("cannot build kernel ") + name + ": " + describe(error));
    g->pipelines.push_back(p);
    return (int)g->pipelines.size() - 1;
  }
}

int ulm_gpu_buffer(ulm_gpu* g, uint64_t bytes) {
  @autoreleasepool {
    return g->add([g->device newBufferWithLength:MAX(bytes, 16ull)
                                         options:MTLResourceStorageModeShared]);
  }
}

int ulm_gpu_file(ulm_gpu* g, const char* path, uint64_t* size) {
  @autoreleasepool {
    const int fd = open(path, O_RDONLY);
    struct stat info;
    if (fd < 0 || fstat(fd, &info)) {
      if (fd >= 0) close(fd);
      return fail(std::string("cannot open ") + path);
    }
    const size_t page = getpagesize(), length = (info.st_size + page - 1) / page * page;
    void* map = mmap(nullptr, length, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) return fail(std::string("cannot map ") + path);
    *size = info.st_size;
    id<MTLBuffer> b = [g->device newBufferWithBytesNoCopy:map
                                                   length:length
                                                  options:MTLResourceStorageModeShared
                                              deallocator:^(void* p, NSUInteger n) {
                                                munmap(p, n);
                                              }];
    if (!b) {
      munmap(map, length);
      return fail(std::string("the GPU cannot read ") + path);
    }
    // Not in the residency set, which would keep all of it in memory.
    g->buffers.push_back(b);
    return (int)g->buffers.size() - 1;
  }
}

int ulm_gpu_threads(ulm_gpu* g, int pipeline) {
  return (int)g->pipelines[pipeline].maxTotalThreadsPerThreadgroup;
}

void* ulm_gpu_contents(ulm_gpu* g, int buffer) { return g->buffers[buffer].contents; }

void ulm_gpu_free(ulm_gpu* g, int buffer) {
  @autoreleasepool {
    if (!g->buffers[buffer]) return;
    if (@available(macOS 15.0, *)) {
      [(id<MTLResidencySet>)g->residency removeAllocation:g->buffers[buffer]];
      [(id<MTLResidencySet>)g->residency commit];
    }
    g->buffers[buffer] = nil;
  }
}

int ulm_gpu_run(ulm_gpu* g, const int64_t* p, int64_t length, double* seconds, int count) {
  @autoreleasepool {
    std::vector<id<MTLCommandBuffer>> all;
    id<MTLComputeCommandEncoder> e = nil;
    bool too_large = false;
    const int64_t* end = p + length;
    const auto finish = [&] {
      if (!e) return;
      [e endEncoding];
      [all.back() commit];
      e = nil;
    };
    while (p < end) {
      const int64_t pipeline = *p++;
      if (pipeline < 0) {
        finish();
        continue;
      }
      if (!e) {
        all.push_back([g->queue commandBuffer]);
        e = [all.back() computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
      }
      if (*p++) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
      [e setComputePipelineState:g->pipelines[pipeline]];
      const int buffers = (int)*p++;
      for (int i = 0; i < buffers; i++, p += 2)
        [e setBuffer:g->buffers[p[0]] offset:p[1] atIndex:i];
      const int constants = (int)*p++;
      if (constants) {
        std::vector<int32_t> words(p, p + constants);
        [e setBytes:words.data() length:constants * 4 atIndex:buffers];
        p += constants;
      }
      const int memories = (int)*p++;
      for (int i = 0; i < memories; i++) [e setThreadgroupMemoryLength:*p++ atIndex:i];
      // Metal would skip the operation without telling anyone.
      too_large |= p[3] > (int64_t)g->pipelines[pipeline].maxTotalThreadsPerThreadgroup;
      [e dispatchThreadgroups:MTLSizeMake(p[0], p[1], p[2])
          threadsPerThreadgroup:MTLSizeMake(p[3], 1, 1)];
      p += 4;
    }
    finish();
    for (size_t i = 0; i < all.size(); i++) {
      [all[i] waitUntilCompleted];
      if ((int)i < count) seconds[i] = all[i].GPUEndTime - all[i].GPUStartTime;
    }
    for (id<MTLCommandBuffer> c : all)
      if (c.error) return fail("the GPU failed: " + describe(c.error));
    if (too_large) return fail("a threadgroup has too many threads");
    return (int)all.size();
  }
}
