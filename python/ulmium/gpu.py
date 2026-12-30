"""Runs Metal kernels on plain memory, for models that are not language models."""

import ctypes as C
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
STANDARD = "#include <metal_stdlib>\n"
HEADERS = """#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
"""


class GpuError(RuntimeError):
    pass


def _library():
    path = Path(os.environ.get("ULMIUM_LIBGPU", HERE / "libengine.dylib"))
    if not path.exists():
        raise GpuError("the Metal engine is not built: run `pip install -e .` on a Mac")
    lib = C.CDLL(str(path))
    p, i, s, u = C.c_void_p, C.c_int, C.c_char_p, C.c_uint64
    for name, result, args in [
        ("error", s, []),
        ("create", p, []),
        ("destroy", None, [p]),
        ("name", s, [p]),
        ("has_accelerators", i, [p]),
        ("library", i, [p, s, i]),
        ("pipeline", i, [p, i, s, p, i]),
        ("buffer", i, [p, u]),
        ("file", i, [p, s, C.POINTER(C.c_uint64)]),
        ("threads", i, [p, i]),
        ("contents", p, [p, i]),
        ("free", None, [p, i]),
        ("run", i, [p, p, C.c_int64, p, i]),
    ]:
        f = getattr(lib, "ulm_gpu_" + name)
        f.restype, f.argtypes = result, args
    return lib


class Memory:
    """A piece of GPU memory, which NumPy can read and write too."""

    def __init__(self, gpu, buffer, offset, size):
        self.gpu, self.buffer, self.offset, self.size = gpu, buffer, offset, size

    def __getitem__(self, part):
        """A range of bytes."""
        start, stop, _ = part.indices(self.size)
        return Memory(self.gpu, self.buffer, self.offset + start, stop - start)

    def array(self, dtype, *shape):
        base = self.gpu._lib.ulm_gpu_contents(self.gpu._handle, self.buffer)
        raw = (C.c_uint8 * self.size).from_address(base + self.offset)
        a = np.frombuffer(raw, dtype)
        return a[: int(np.prod(shape))].reshape(shape) if shape else a

    def free(self):
        self.gpu._lib.ulm_gpu_free(self.gpu._handle, self.buffer)


class Gpu:
    def __init__(self):
        self._lib = _library()
        self._handle = self._lib.ulm_gpu_create()
        if not self._handle:
            raise GpuError(self._error())
        self.has_accelerators = bool(self._lib.ulm_gpu_has_accelerators(self._handle))
        self.name = self._lib.ulm_gpu_name(self._handle).decode()
        self._pipelines = {}

    def _error(self):
        return self._lib.ulm_gpu_error().decode()

    def _check(self, result):
        if result < 0:
            raise GpuError(self._error())
        return result

    def compile(self, source, tensor=True):
        """tensor is whether it uses the neural accelerators."""
        text = ((HEADERS if tensor else STANDARD) + source).encode()
        return self._check(self._lib.ulm_gpu_library(self._handle, text, int(tensor)))

    def pipeline(self, library, name, *constants):
        key = library, name, constants
        if key not in self._pipelines:
            values = (C.c_int32 * len(constants))(*constants)
            self._pipelines[key] = self._check(
                self._lib.ulm_gpu_pipeline(
                    self._handle, library, name.encode(), values, len(constants)
                )
            )
        return self._pipelines[key]

    def threads(self, pipeline):
        return self._lib.ulm_gpu_threads(self._handle, pipeline)

    def memory(self, size):
        return Memory(self, self._check(self._lib.ulm_gpu_buffer(self._handle, size)), 0, size)

    def put(self, array):
        array = np.ascontiguousarray(array)
        m = self.memory(array.nbytes)
        m.array(np.uint8)[:] = array.reshape(-1).view(np.uint8)
        return m

    def file(self, path):
        size = C.c_uint64()
        buffer = self._check(
            self._lib.ulm_gpu_file(self._handle, str(path).encode(), C.byref(size))
        )
        return Memory(self, buffer, 0, size.value)

    def run(self, program):
        """Runs the operations of a Program. Returns the GPU seconds of its command buffers."""
        words = np.array(program.words, np.int64)
        seconds = np.zeros(max(1, program.splits + 1))
        n = self._check(
            self._lib.ulm_gpu_run(
                self._handle, words.ctypes.data, len(words), seconds.ctypes.data, len(seconds)
            )
        )
        return seconds[:n]

    def __del__(self):
        if getattr(self, "_handle", None):
            self._lib.ulm_gpu_destroy(self._handle)


class Program:
    """A list of operations, encoded as ulm_gpu_run reads them."""

    def __init__(self):
        self.words = []
        self.splits = 0

    def add(self, pipeline, memory, constants, groups, threads, shared=(), wait=True):
        """Adds one operation. With wait, it starts after all operations before it."""
        w = self.words
        w += [pipeline, int(wait), len(memory)]
        for m in memory:
            w += [m.buffer, m.offset]
        w += [len(constants), *constants, len(shared), *shared]
        w += [*groups, *(1,) * (3 - len(groups)), threads]

    def split(self):
        """Ends the command buffer, so that the GPU can start on it."""
        self.words.append(-1)
        self.splits += 1
