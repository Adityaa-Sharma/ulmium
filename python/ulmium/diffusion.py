"""What the image models share: reading their weights and listing the operations of a step.

csrc/diffusion.metal has the kernels and says how things lie in memory.
"""

from pathlib import Path

import numpy as np

from .engine import EngineError, read_header
from .gpu import Gpu, GpuError, Memory, Program

HERE = Path(__file__).parent
GROUP, ROWS, SGS = 64, 16, 8
PAD = ROWS * SGS  # tokens are padded to a multiple of this
STRIP = 5  # at most this many times 64 outputs before the next tokens
# In the order of their numbers in diffusion.metal.
CONSTANTS = (
    "IN OUT GOAL STRIDE TOKENS TO_GROUPS TO_FIRST SPLIT NORM ADDS WIDTH PAIRED NORMED CAUSAL SHARE "
    "TAPS UP LOUD WHOLE STILL GATED REPEAT WIDER LONGER SUMMED DILATION "
    "CHANGED HALVED OTHERS"
).split()
# These are 1 if nobody sets them, and the others 0.
ONE = "SPLIT", "SHARE", "UP", "WIDER", "LONGER", "SUMMED", "STRIDE", "DILATION"
HEADS, STREAM, PLAIN = 0, 1, 2  # what products are for
LAYER, RMS = 1, 2  # norms


def strips(columns):
    """How many columns of 64 outputs a strip has. All strips have the same size."""
    return next(n for n in range(STRIP, 0, -1) if columns % n == 0)


def padded(tokens):
    return -(-tokens // PAD) * PAD


class Linear:
    """A quantized matrix, in the order that the kernels want."""

    def __init__(self, inputs, outputs, weights, table):
        self.inputs, self.outputs = inputs, outputs
        self.weights, self.table = weights, table

    def rows(self, first, count):
        """Some of the outputs, by themselves."""
        n = self.inputs
        return Linear(
            n,
            count,
            self.weights[first * n : (first + count) * n],
            self.table[first * n // 16 : (first + count) * n // 16],
        )


class Checkpoint:
    """The tensors of a safetensors file, or of all that are in a folder."""

    def __init__(self, path: Path):
        self.tensors = {}
        self.added = {}  # what LoRAs add to matrices, by name
        for file in sorted(path.glob("*.safetensors")) if path.is_dir() else [path]:
            header, start = read_header(file)
            for name, t in header.items():
                first, end = t["data_offsets"]
                self.tensors[name] = file, start + first, end - first, t["dtype"], t["shape"]
        if not self.tensors:
            raise EngineError(f"no safetensors files in {path}")

    def __contains__(self, name):
        return name in self.tensors

    def shape(self, name):
        return self._find(name)[4]

    def kind(self, name):
        return self._find(name)[3]

    def size(self, name):
        return self._find(name)[2]

    def quantized(self, name):
        return name + ".scales" in self

    def matrix(self, name):
        """The outputs and inputs of a matrix. Quantized bytes may be stored in words."""
        if not self.quantized(name):
            outputs, inputs = self.shape(name + ".weight")
            return outputs, inputs
        outputs, groups = self.shape(name + ".scales")
        if self._find(name + ".weight")[2] != outputs * groups * GROUP:
            raise EngineError(f"{name} is not quantized to 8 bits in groups of {GROUP}")
        return outputs, groups * GROUP

    def _find(self, name):
        if name not in self.tensors:
            raise EngineError(f"missing tensor {name}")
        return self.tensors[name]

    def read_into(self, name, memory: Memory):
        file, start, size, _, _ = self._find(name)
        with open(file, "rb", buffering=0) as f:
            f.seek(start)
            to = memoryview(memory.array(np.uint8))[:size]
            while len(to):
                n = f.readinto(to)
                if not n:
                    raise EngineError(f"{file} ends too early")
                to = to[n:]

    def read(self, name) -> np.ndarray:
        """A tensor as 32-bit floats."""
        file, start, size, kind, shape = self._find(name)
        with open(file, "rb") as f:
            f.seek(start)
            raw = f.read(size)
        if kind == "BF16":
            a = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif kind in ("F16", "F32", "F64", "I32", "I64"):
            stored = np.dtype(f"<{kind[0].lower()}{int(kind[1:]) // 8}")
            a = np.frombuffer(raw, stored).astype(np.float32)
        else:
            raise EngineError(f"cannot read {name}, which is {kind}")
        a = a.reshape(shape)
        change = self.change(name.removesuffix(".weight"))
        return a + change[0] @ change[1] if change else a

    def change(self, name):
        """The two matrices whose product LoRAs add to a matrix, or None."""
        if name not in self.added:
            return None
        ups, downs = zip(*(part.read() for part in self.added[name]), strict=True)
        return np.concatenate(ups, 1), np.concatenate(downs, 0)

    def rows(self, name, rows) -> np.ndarray:
        """Some rows of a matrix, as 32-bit floats."""
        values, change = self._rows(name, rows), self.change(name)
        return values + change[0][rows] @ change[1] if change else values

    def _rows(self, name, rows):
        outputs, inputs = self.matrix(name)
        file, start, _, kind, _ = self._find(name + ".weight")
        if not self.quantized(name):
            stored = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32}[kind]
            values = np.memmap(file, stored, "r", start, (outputs, inputs))[rows]
            if kind == "BF16":
                values = (values.astype(np.uint32) << 16).view(np.float32)
            return values.astype(np.float32)
        weights = np.memmap(file, np.uint8, "r", start, (outputs, inputs))[rows]
        scales, biases = (self.read(f"{name}.{x}")[rows] for x in ("scales", "biases"))
        weights = weights.reshape(len(rows), -1, GROUP).astype(np.float32)
        return (weights * scales[..., None] + biases[..., None]).reshape(len(rows), inputs)


class Unsupported(EngineError):
    """This computer has no GPU that can run these models."""


class Kernels:
    """The GPU with diffusion.metal, and the operations that models are made of."""

    def __init__(self, int8: bool = True):
        """int8 rounds activations to 8 bits, which is faster and a little less exact."""
        try:
            self.gpu = Gpu()
        except GpuError as e:
            raise Unsupported(str(e)) from None
        if not self.gpu.has_accelerators:
            raise Unsupported(
                "image models need a GPU with neural accelerators (M5 or later) and macOS 26.4"
            )
        source = (HERE / "diffusion.metal").read_text()

        def library(exact, code):
            return self.gpu.compile(
                f"#define EXACT {exact}\ntypedef {code} Code;\n#line 1\n" + source
            )

        self.exact = library(1, "half")
        self.fast = library(0, "int8_t") if int8 else self.exact
        self._staging = {}
        self.ones = self.floats(np.ones(16384))
        self.zeros = self.floats(np.zeros(16384))
        wrong = self.gpu.memory(32 * 4)
        for lib in {self.exact, self.fast}:
            p = Program()
            p.add(self.gpu.pipeline(lib, "layout_check"), [wrong], [], (1,), 32)
            self.gpu.run(p)
            if wrong.array(np.uint32).any():
                raise EngineError("this GPU orders its registers in a way we do not know yet")

    def floats(self, array):
        return self.gpu.put(np.asarray(array, np.float32))

    def code_bytes(self, lib):
        return 2 if lib == self.exact else 1

    def codes(self, tokens, width, lib):
        """Memory for the input of a product: the activations and their scales and sums."""
        n = padded(tokens) * width
        return self.gpu.memory(n * self.code_bytes(lib)), self.gpu.memory(n // GROUP * 8)

    def _pipeline(self, lib, name, **constants):
        values = [constants.get(c, int(c in ONE)) for c in CONSTANTS]
        return self.gpu.pipeline(lib, name, *values)

    @staticmethod
    def _threads(linear):
        """Threadgroups and their size, for a thread per output and group of its inputs."""
        groups = linear.inputs // GROUP
        size = next(n for n in range(min(groups, 512), 0, -1) if groups % n == 0)
        return (groups // size, linear.outputs), size

    def load(self, checkpoint: Checkpoint, name) -> Linear:
        """Reads a matrix. What is not quantized to 8 bits yet will be, in groups of 64."""
        outputs, inputs = checkpoint.matrix(name)
        if inputs % GROUP or outputs % 64:
            raise EngineError(f"{name} is {outputs} x {inputs}, and we need multiples of 64")
        size = inputs * outputs
        parts = [f"{name}.{x}" for x in ("weight", "scales", "biases")]
        kernel = "arrange"
        if not checkpoint.quantized(name):
            parts, kernel = parts[:1], "quantize_" + checkpoint.kind(parts[0])
        staging = [self._stage(i, checkpoint.size(part)) for i, part in enumerate(parts)]
        for part, memory in zip(parts, staging, strict=True):
            checkpoint.read_into(part, memory)
        l = Linear(inputs, outputs, self.gpu.memory(size), self.gpu.memory(size // 16))
        change, changes = checkpoint.change(name), []
        if change:
            kernel = "requantize" if kernel == "arrange" else kernel
            changes = [self._stage(len(staging), size * 4)]
            np.matmul(*change, out=changes[0].array(np.float32, outputs, inputs))
        p = Program()
        pipeline = self._pipeline(
            self.exact, kernel, IN=inputs, OUT=outputs, CHANGED=int(bool(change))
        )
        p.add(pipeline, [*staging, l.weights, l.table, *changes], [], *self._threads(l))
        self.gpu.run(p)
        return l

    def quantize(self, weights: np.ndarray) -> Linear:
        """The same for a matrix that is not in a file."""
        outputs, inputs = weights.shape
        source = self.floats(weights)
        l = Linear(
            inputs, outputs, self.gpu.memory(weights.size), self.gpu.memory(weights.size // 16)
        )
        p = Program()
        pipeline = self._pipeline(self.exact, "quantize_F32", IN=inputs, OUT=outputs)
        p.add(pipeline, [source, l.weights, l.table], [], *self._threads(l))
        self.gpu.run(p)
        source.free()
        return l

    def rounded(self, rows: np.ndarray):
        """Codes for a product with 16-bit activations, for rows too long for `prepare`."""
        tokens, width = rows.shape
        codes, steps = self.codes(tokens, width, self.exact)
        x = np.zeros((padded(tokens), width), np.float32)
        x[:tokens] = rows
        x = x.reshape(-1, ROWS, width // GROUP, GROUP).transpose(0, 2, 1, 3)
        top = np.maximum(np.abs(x).max(-1), 1e-30) / 1024
        codes.array(np.float16, *x.shape)[:] = x / top[..., None]
        steps.array(np.float32, *x.shape[:3], 2)[:] = np.stack([top, x.sum(-1)], -1)
        return codes, steps

    def _stage(self, i, size):
        """Memory to read files into, which the next matrix uses again."""
        if i not in self._staging or self._staging[i].size < size:
            if i in self._staging:
                self._staging[i].free()
            self._staging[i] = self.gpu.memory(size)
        return self._staging[i]

    def loaded(self):
        """Lets go of the memory that loading needed."""
        for m in self._staging.values():
            m.free()
        self._staging.clear()

    def copy(self, p, source, to, count):
        """Copies floats, 4 per thread."""
        threads = 1024
        groups = -(-count // (4 * threads))
        p.add(self._pipeline(self.exact, "copy"), [source, to], [count // 4], (groups,), threads)

    # Operations. Tokens are counted from `first`, which must be a multiple of 16.

    def prepare(
        self, p, lib, width, tokens, stream, scale, shift, codes, norm=0, eps=0.0, made=None,
        gate=None, first=0, wait=True, others=0,
    ):  # fmt: skip
        """codes = norm(stream) * scale + shift. Before that, stream += norm(made) * gate.

        The first tokens, as many as `others`, use the second row of scale and shift.
        """
        sgs = -(-width // 512)
        pipeline = self._pipeline(lib, "prepare", IN=width, NORM=norm,
                                  ADDS=int(made is not None), OTHERS=int(others > 0))  # fmt: skip
        code, step = codes
        memory = [
            stream[first * width * 4 :],
            scale,
            shift,
            code[first * width * self.code_bytes(lib) :],
            step[first * width // GROUP * 8 :],
            made[first * width * 4 :] if made else self.zeros,
            gate if gate else self.zeros,
        ]
        bits = int(np.array(eps, np.float32).view(np.int32))
        p.add(pipeline, memory, [bits, others], (tokens,), 32 * sgs, (max(16, sgs * 4),), wait)

    @staticmethod
    def _tiles(tokens, outputs):
        """Constants, threadgroups and threads of a product."""
        columns, tiles = outputs // 64, -(-tokens // ROWS)
        # Few threadgroups should be partly empty, as the GPU would do nothing there.
        sgs = min(range(SGS, SGS // 2, -1), key=lambda n: -(-tiles // n) * n)
        rows = -(-tiles // sgs)
        strip = strips(columns)
        return [strip, rows, tokens, sgs], (columns * rows,), 32 * sgs

    def _inputs(self, lib, codes, width, first):
        code, step = codes
        return [
            code[first * width * self.code_bytes(lib) :],
            step[first * width // GROUP * 8 :],
        ]

    def product(self, p, lib, linear, tokens, codes, to, goal, gate=None, more=None, first=0,
                wait=True, others=0, **k):  # fmt: skip
        """Multiplies codes by a matrix.

        For HEADS, `to` gets heads of STRIDE elements with room for TOKENS tokens. For STREAM,
        the result times gate plus more is added to `to`, and the first tokens, as many as
        `others`, use the second row of these. For the other goals gate is a bias.
        """
        width, outputs = linear.inputs, linear.outputs
        pipeline = self._pipeline(lib, "product", IN=width, OUT=outputs, GOAL=goal,
                                  OTHERS=int(others > 0), **k)  # fmt: skip
        constants, groups, threads = self._tiles(tokens, outputs)
        constants.append(others)
        offset = first * (k["STRIDE"] * 2 if goal == HEADS else outputs * 4)
        gate = gate or (self.ones if goal == STREAM else self.zeros)
        memory = [*self._inputs(lib, codes, width, first), linear.weights, linear.table]
        p.add(pipeline, [*memory, to[offset:], gate, more or self.zeros], constants, groups,
              threads, (), wait)  # fmt: skip

    def gated_mlp(self, p, lib, gate, up, tokens, codes, to, to_width, to_first=0, first=0,
                  wait=True):  # fmt: skip
        """Fills groups of codes from to_first on with silu(gate) * up."""
        k = {"TO_GROUPS": to_width // GROUP, "TO_FIRST": to_first}
        pipeline = self._pipeline(lib, "gated_mlp", IN=gate.inputs, OUT=gate.outputs, **k)
        constants, groups, threads = self._tiles(tokens, gate.outputs)
        memory = [
            *self._inputs(lib, codes, gate.inputs, first),
            gate.weights, gate.table, up.weights, up.table,
            *self._inputs(lib, to, to_width, first),
        ]  # fmt: skip
        p.add(pipeline, memory, constants, groups, threads, (), wait)

    def gelu_mlp(self, p, lib, linear, bias, tokens, codes, to, wait=True):
        """The codes `to` become gelu(codes x linear + bias)."""
        n = linear.outputs
        pipeline = self._pipeline(lib, "gelu_mlp", IN=linear.inputs, OUT=n, TO_GROUPS=n // GROUP)
        constants, groups, threads = self._tiles(tokens, n)
        memory = [*codes, linear.weights, linear.table, bias, *to]
        p.add(pipeline, memory, constants, groups, threads, (), wait)

    def rotate(self, p, lib, width, heads, stride, tokens, values, norm, turns, to, paired=True,
               eps=0.0, first=0, whole=False, wait=True):  # fmt: skip
        """Normalizes heads if there is a norm, rotates them by position and rounds them.

        whole is for a norm over all heads, which then have their own turns too.
        """
        pipeline = self._pipeline(
            lib, "rotate", WIDTH=width, PAIRED=int(paired), NORMED=int(norm is not None),
            WHOLE=int(whole), STILL=int(turns is None),
        )  # fmt: skip
        if turns is None:
            turns, first_turn = self.zeros, 0
        else:
            first_turn = first * width * 4 * (heads if whole else 1)
        code, scales = to
        memory = [
            values[first * width * 2 :], norm or self.ones, turns[first_turn:],
            code[first * width * self.code_bytes(lib) :], scales[first * 4 :],
        ]  # fmt: skip
        constants = [stride, round(eps * 1e9)]
        if whole:
            if self.gpu.threads(pipeline) < 32 * heads:
                raise EngineError(f"this GPU cannot normalize {heads} heads together")
            p.add(pipeline, memory, constants, (tokens,), 32 * heads, (max(16, heads * 4),), wait)
        else:
            p.add(pipeline, memory, constants, (tokens, heads), 32, (16,), wait)

    def attention(self, p, lib, width, heads, tokens, stride, q, k, v, to, to_width, share=1,
                  causal=False, keys=None, key_stride=None, gates=None, loud=0, first=0,
                  wait=True):  # fmt: skip
        """Fills the first groups of codes with what the heads of `tokens` tokens make."""
        split = max(1, width // 128)
        sgs = 16 if split == 1 else split
        name = "attention64" if width == 64 else "attention128"
        pipeline = self._pipeline(
            lib, name, WIDTH=width, SPLIT=split, SHARE=share, CAUSAL=int(causal), LOUD=loud,
            TO_GROUPS=to_width // GROUP, GATED=int(gates is not None),
        )  # fmt: skip
        if split == 1:
            sgs = min(sgs, self.gpu.threads(pipeline) // 32)
        constants = [stride, key_stride or stride, keys or tokens, tokens]
        shared = 2 * sgs * 4096 if split > 1 else 16
        groups = (-(-tokens // (sgs // split * ROWS)), heads)
        code = first * width * self.code_bytes(lib)
        memory = [
            q[0][code:], q[1][first * 4 :], k[0][code:], k[1][first * 4 :],
            v[first * width * 2 :], *self._inputs(lib, to, to_width, first),
            gates[first * 256 :] if gates else self.zeros,
        ]  # fmt: skip
        p.add(pipeline, memory, constants, groups, 32 * sgs, (shared,), wait)


def turns(positions, sizes, theta) -> np.ndarray:
    """The cosine and sine by which each pair of a head's elements is rotated.

    positions has a row per token and a column per axis, and sizes the elements for each.
    """
    parts = []
    for axis, size in enumerate(sizes):
        speed = 1.0 / theta ** (np.arange(0, size, 2) / size)
        parts.append(np.outer(np.asarray(positions)[:, axis], speed))
    angles = np.concatenate(parts, 1)
    return np.stack([np.cos(angles), np.sin(angles)], -1).astype(np.float32)


def wave(t, size=256) -> np.ndarray:
    """The usual embedding of points in time, cosines first."""
    speed = np.exp(-np.log(10000.0) * np.arange(size // 2) / (size // 2))
    angles = np.outer(t, speed)
    return np.concatenate([np.cos(angles), np.sin(angles)], 1).astype(np.float32)


def silu(x):
    return x / (1 + np.exp(-x))
