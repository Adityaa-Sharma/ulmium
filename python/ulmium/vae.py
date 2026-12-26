"""The decoder that turns latents into the pixels of an image."""

import numpy as np

from .diffusion import GROUP, HEADS, PLAIN, ROWS, SGS, STRIP, Checkpoint, Kernels, padded
from .gpu import Program


class Convolution:
    def __init__(self, k: Kernels, checkpoint: Checkpoint, name):
        shape, kind = checkpoint.shape(name + ".weight"), checkpoint.kind(name + ".weight")
        if shape[1] != shape[2]:
            # The inputs come second, and the kernels want them last.
            w = checkpoint.read(name + ".weight").transpose(0, 2, 3, 1)
            shape, kind, source = w.shape, "F32", k.floats(w)
        else:
            source = k.gpu.memory(checkpoint.size(name + ".weight"))
            checkpoint.read_into(name + ".weight", source)
        self.real_outputs, *kernel, inputs = shape
        self.real_inputs = inputs
        self.taps = int(np.prod(kernel))
        # Kernels take 64 outputs and 128 inputs at a time.
        self.outputs = -(-self.real_outputs // 64) * 64
        self.inputs = -(-inputs // 128) * 128
        size = self.outputs * self.taps * self.inputs
        self.weights, self.factors = k.gpu.memory(size), k.gpu.memory(size // GROUP * 2)
        p = Program()
        pipeline = k._pipeline(
            k.exact, "quantize_taps_" + kind, IN=self.inputs, OUT=self.outputs, TAPS=self.taps
        )
        p.add(pipeline, [source, self.weights, self.factors], [self.real_outputs, inputs],
              (1, self.outputs), self.inputs // GROUP * self.taps)  # fmt: skip
        k.gpu.run(p)
        source.free()
        bias = np.zeros(self.outputs, np.float32)
        bias[: self.real_outputs] = checkpoint.read(name + ".bias")
        self.bias = k.floats(bias)


class Maps:
    """The operations on a video or an image, whose size may change on the way."""

    def __init__(self, kernels: Kernels, lib):
        self.k, self.lib = kernels, lib
        self.frames = 1
        self.memory = []

    def resize(self, frames, height, width):
        self.frames, self.height, self.width = frames, height, width
        self.room = -(-width // ROWS) * ROWS

    def allocate(self, a, b, codes, channels, tiles):
        """a and b are the elements of two maps, and the rest is for codes and sums."""
        gpu = self.k.gpu
        sizes = [a * 2, b * 2, codes * self.k.code_bytes(self.lib), codes // GROUP * 8]
        sizes += [tiles * 128 * -(-channels // 64)] * 2 + [32 * 8]
        self.memory = [gpu.memory(size) for size in sizes]
        self.a, self.b, self.codes, self.steps, self.sums, self.other_sums, self.norms = self.memory

    def free(self):
        for m in self.memory:
            m.free()
        self.memory = []

    def count(self):
        """Pixels with padding, those of codes, and threadgroups for 128 pixels."""
        pixels = self.frames * self.height * self.room
        return (
            pixels,
            self.frames * (self.height + 3) * (self.room + 2),
            -(-pixels // PAD_PIXELS),
        )

    def _size(self, channels):
        """Constants and threadgroups for tiles of an image."""
        rows = self.count()[2]
        columns = channels // 64
        strip = STRIP if columns % STRIP == 0 else columns
        size = [strip, rows, self.width, self.height, self.room, self.frames]
        return size, (columns * rows,)

    def settle(self, channels):
        settle = self.k._pipeline(self.lib, "settle", IN=channels)
        self.p.add(settle, [self.sums, self.norms], self._size(channels)[0], (32,), 256, (64,))

    def _activate(self, channels, source, norm=None, up=1):
        """Fills codes from a map, after settling the sums of its norm."""
        k, p = self.k, self.p
        if norm:
            self.settle(channels)
        before = self.room
        if up > 1:
            self.resize(1, self.height * up, self.width * up)
        pipeline = k._pipeline(self.lib, "activate", IN=channels, NORMED=int(bool(norm)), UP=up)
        memory = [source, self.norms, *(norm or (k.ones, k.zeros)), self.codes, self.steps]
        groups = -(-self.width // SGS), self.frames * self.height, channels // 128
        p.add(pipeline, memory, [self.width, self.height, self.room, before], groups, 32 * SGS)

    def _activate_pixels(self, channels, source):
        """The same after a norm for each pixel."""
        sgs = max(SGS, channels // 128)
        pixels = sgs // (channels // 128)
        pipeline = self.k._pipeline(self.lib, "activate_pixels", IN=channels)
        groups = -(-self.width // pixels), self.frames * self.height
        self.p.add(pipeline, [source, self.codes, self.steps],
                   [self.width, self.height, self.room], groups, 32 * sgs, (64,))  # fmt: skip

    def _convolve(self, c: Convolution, to, adds=False, wider=1, longer=1, **constants):
        """Multiplies the codes. Outputs may become more pixels and frames of fewer channels."""
        pipeline = self.k._pipeline(
            self.lib, "convolve", IN=c.inputs, OUT=c.outputs, TAPS=c.taps, ADDS=int(adds),
            WIDER=wider, LONGER=longer, **constants,
        )  # fmt: skip
        size, groups = self._size(c.outputs)
        memory = [self.codes, self.steps, c.weights, c.factors, c.bias, to, self.sums]
        self.p.add(pipeline, memory, size, groups, 32 * SGS, (16 * SGS * 8,))
        if wider * longer > 1:
            frames = self.frames * longer - (longer > 1)
            self.resize(frames, self.height * wider, self.width * wider)


class Decoder(Maps):
    """Maps of size height x width go through resnets, and grow in three places."""

    def __init__(self, kernels: Kernels, checkpoint: Checkpoint, prefix="decoder."):
        super().__init__(kernels, kernels.fast)
        k, c = kernels, checkpoint

        def norm(name):
            return [k.floats(c.read(f"{prefix}{name}.{x}")) for x in ("weight", "bias")]

        def convolution(name):
            return Convolution(k, c, prefix + name)

        def resnet(name):
            block = [norm(name + ".norm1"), convolution(name + ".conv1")]
            block += [norm(name + ".norm2"), convolution(name + ".conv2")]
            short = name + ".conv_shortcut"
            return block + [convolution(short) if f"{prefix}{short}.weight" in c else None]

        self.first = convolution("conv_in")
        self.middle = [resnet(f"mid_block.resnets.{i}") for i in (0, 1)]
        at = "mid_block.attentions.0."
        self.attention_norm = norm(at + "group_norm")
        out = "to_out" if f"{prefix}{at}to_out.weight" in c else "to_out.0"
        self.attention = [
            (k.load(c, f"{prefix}{at}{x}"), k.floats(c.read(f"{prefix}{at}{x}.bias")))
            for x in ("to_q", "to_k", "to_v", out)
        ]
        self.blocks = []
        while f"{prefix}up_blocks.{len(self.blocks)}.resnets.0.conv1.weight" in c:
            at = f"up_blocks.{len(self.blocks)}."
            resnets = []
            while f"{prefix}{at}resnets.{len(resnets)}.conv1.weight" in c:
                resnets.append(resnet(f"{at}resnets.{len(resnets)}"))
            up = at + "upsamplers.0.conv"
            up = convolution(up) if f"{prefix}{up}.weight" in c else None
            self.blocks.append((resnets, up))
        self.last_norm, self.last = norm("conv_norm_out"), convolution("conv_out")
        k.loaded()
        self.size = None

    def _resnet(self, block):
        norm1, conv1, norm2, conv2, short = block
        self._activate(conv1.inputs, self.a, norm1)
        self._convolve(conv1, self.b)
        if short:
            sums, self.sums = self.sums, self.other_sums
            self._activate(conv1.inputs, self.a)
            self._convolve(short, self.a)
            self.sums = sums
        self._activate(conv2.inputs, self.b, norm2)
        self._convolve(conv2, self.a, adds=True)
        self.p.split()

    def _attend(self):
        k, p, lib = self.k, self.p, self.k.fast
        n, dim = self.width * self.height, self.attention[0][0].inputs
        self.settle(dim)
        p.add(k._pipeline(lib, "to_tokens", IN=dim),
              [self.a, self.norms, *self.attention_norm, self.stream],
              [self.width, self.room], (self.width, self.height), dim // 4)  # fmt: skip
        k.prepare(p, lib, dim, n, self.stream, k.ones, k.zeros, self.token_codes)
        room = padded(n)
        to = [self.heads[i * room * dim * 2 :] for i in range(3)]
        for i in range(3):
            linear, bias = self.attention[i]
            k.product(p, lib, linear, n, self.token_codes, to[i], HEADS, bias, wait=i == 0,
                      STRIDE=dim, TOKENS=room)  # fmt: skip
        for i, codes in enumerate((self.q, self.k_)):
            k.rotate(p, lib, dim, 1, room, n, to[i], None, self.still, codes, wait=i == 0)
        k.attention(p, lib, dim, 1, n, room, self.q, self.k_, to[2], self.token_codes, dim)
        linear, bias = self.attention[3]
        k.product(p, lib, linear, n, self.token_codes, self.stream, PLAIN, bias)
        constants, groups = self._size(dim)
        p.add(k._pipeline(lib, "from_tokens", OUT=dim), [self.stream, self.a, self.sums],
              constants, groups, 32 * SGS, (16 * SGS * 8,))  # fmt: skip
        p.split()

    def _start(self, height, width):
        k, gpu = self.k, self.k.gpu
        self.free()
        self.size = height, width
        dim = self.first.outputs
        # The largest maps and codes, while walking through the blocks.
        self.resize(1, height, width)
        pixels, inner, tiles = self.count()
        a, b, codes, channels = pixels * dim, pixels * dim, inner * dim, dim
        for resnets, up in self.blocks:
            for _, conv1, _, conv2, _ in resnets:
                a = max(a, pixels * max(conv1.inputs, conv2.outputs))
                b = max(b, pixels * conv1.outputs)
                codes = max(codes, inner * max(conv1.inputs, conv2.inputs))
                channels = conv2.outputs
            if up:
                self.resize(1, self.height * 2, self.width * 2)
                pixels, inner, tiles = self.count()
                a, codes = max(a, pixels * up.outputs), max(codes, inner * channels)
        self.allocate(a, b, codes, dim, tiles)
        n, code = padded(height * width), k.code_bytes(self.lib)
        more = [
            gpu.memory(size)
            for size in (
                n * dim * 4, 3 * n * dim * 2, n * dim * code, n * 4, n * dim * code, n * 4,
                n * dim * code, n * dim // GROUP * 8, n * dim * 4,
            )
        ]  # fmt: skip
        self.memory += more
        (self.stream, self.heads, q, qs, key, ks, tokens, token_steps, self.still) = more
        self.q, self.k_, self.token_codes = (q, qs), (key, ks), (tokens, token_steps)
        self.still.array(np.float32, n * dim // 2, 2)[:] = 1, 0

        self.resize(1, height, width)
        p = self.p = Program()
        self._activate(self.first.inputs, self.b)
        self._convolve(self.first, self.a)
        self._resnet(self.middle[0])
        self._attend()
        self._resnet(self.middle[1])
        for resnets, up in self.blocks:
            for block in resnets:
                self._resnet(block)
            if up:
                self._activate(up.inputs, self.a, up=2)
                self._convolve(up, self.a)
                p.split()
        self._activate(self.last.inputs, self.a, self.last_norm)
        self._convolve(self.last, self.b)

    def __call__(self, latents: np.ndarray) -> np.ndarray:
        """Makes [height * 8][width * 8][3] of [height][width][channels]."""
        height, width, channels = latents.shape
        if self.size != (height, width):
            self._start(height, width)
        room = -(-width // ROWS) * ROWS
        first = self.b.array(np.float16, height, room, self.first.inputs)
        first[:] = 0
        first[:, :width, :channels] = latents
        self.seconds = self.k.gpu.run(self.p)
        image = self.b.array(np.float16, self.height, self.room, self.last.outputs)
        return image[:, : self.width, : self.last.real_outputs].astype(np.float32)


PAD_PIXELS = ROWS * SGS
