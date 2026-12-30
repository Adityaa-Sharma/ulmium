"""Turns latents into the pixels of an image, and pixels into latents."""

import numpy as np

from .diffusion import GROUP, HEADS, PLAIN, ROWS, SGS, Checkpoint, Kernels, padded, strips
from .gpu import Program


class Convolution:
    def __init__(self, k: Kernels, checkpoint: Checkpoint, name, inputs_last=None, still=False,
                 times=1.0):  # fmt: skip
        """The shape tells where the inputs are, but not if there are 3 and the kernel is 3 x 3.

        still is for the kernel of a video that only ever sees frames that are the same. What it
        makes is multiplied by times.
        """
        shape, kind = checkpoint.shape(name + ".weight"), checkpoint.kind(name + ".weight")
        if inputs_last is None:
            inputs_last = shape[1] == shape[2]
        if still:
            w = checkpoint.read(name + ".weight").sum(1) * np.float32(times)
            shape, kind, source = w.shape, "F32", k.floats(w)
        elif not inputs_last:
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
        bias[: self.real_outputs] = checkpoint.read(name + ".bias") * times
        self.bias = k.floats(bias)


class Maps:
    """The operations on a video or an image, whose size may change on the way."""

    def __init__(self, kernels: Kernels, lib):
        self.k, self.lib = kernels, lib
        self.frames = 1
        self.memory = []
        self.tiles = None  # those that the last sums are from, if they had another size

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
        strip = strips(columns)
        size = [strip, rows, self.width, self.height, self.room, self.frames]
        return size, (columns * rows,)

    def settle(self, channels):
        settle = self.k._pipeline(self.lib, "settle", IN=channels)
        size = self._size(channels)[0]
        size[1] = self.tiles or size[1]
        self.p.add(settle, [self.sums, self.norms], size, (32,), 256, (64,))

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
        self.tiles = None
        if wider * longer > 1:
            frames = self.frames * longer - (longer > 1)
            self.resize(frames, self.height * wider, self.width * wider)

    def _halve(self, c: Convolution, to):
        """Multiplies the codes for every other pixel each way, with a border below and right."""
        pipeline = self.k._pipeline(
            self.lib, "convolve", IN=c.inputs, OUT=c.outputs, TAPS=c.taps, HALVED=1
        )
        columns, tiles = c.outputs // 64, -(-self.height // 2 * self.room // PAD_PIXELS)
        size = [strips(columns), tiles, self.width, self.height // 2, self.room, 1]
        memory = [self.codes, self.steps, c.weights, c.factors, c.bias, to, self.sums]
        self.p.add(pipeline, memory, size, (columns * tiles,), 32 * SGS, (16 * SGS * 8,))
        self.resize(1, self.height // 2, self.width // 2)
        self.tiles = tiles


class Coder(Maps):
    """Maps go through resnets, and change their size between blocks of them."""

    def __init__(self, kernels: Kernels, checkpoint: Checkpoint, prefix, way, lib):
        super().__init__(kernels, lib)
        k, c = kernels, checkpoint

        def norm(name):
            return [k.floats(c.read(f"{prefix}{name}.{x}")) for x in ("weight", "bias")]

        _, height, width, _ = c.shape(prefix + "conv_out.weight")
        inputs_last = height == width

        def convolution(name):
            return Convolution(k, c, prefix + name, inputs_last)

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
        while f"{prefix}{way}_blocks.{len(self.blocks)}.resnets.0.conv1.weight" in c:
            at = f"{way}_blocks.{len(self.blocks)}."
            resnets = []
            while f"{prefix}{at}resnets.{len(resnets)}.conv1.weight" in c:
                resnets.append(resnet(f"{at}resnets.{len(resnets)}"))
            change = f"{at}{way}samplers.0.conv"
            change = convolution(change) if f"{prefix}{change}.weight" in c else None
            self.blocks.append((resnets, change))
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
        k, p, lib = self.k, self.p, self.lib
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

    def _middle(self):
        self._resnet(self.middle[0])
        self._attend()
        self._resnet(self.middle[1])

    def _start(self, height, width):
        k, gpu = self.k, self.k.gpu
        self.free()
        self.size = height, width
        # The largest maps and codes, while walking through the blocks.
        dim = self.attention[0][0].inputs
        a = b = codes = tiles = 0
        self.resize(1, height, width)

        def fit(to_a, to_b, inputs):
            nonlocal a, b, codes, tiles
            pixels, inner, most = self.count()
            a, b = max(a, pixels * to_a), max(b, pixels * to_b)
            codes, tiles = max(codes, inner * inputs), max(tiles, most)

        fit(self.first.outputs, self.first.inputs, self.first.inputs)
        for resnets, change in self.blocks:
            for _, conv1, _, conv2, _ in resnets:
                fit(max(conv1.inputs, conv2.outputs), conv1.outputs,
                    max(conv1.inputs, conv2.inputs))  # fmt: skip
            if change:
                fit(change.inputs, 0, change.inputs)
                self._change_size()
                fit(change.outputs, 0, change.inputs)
        fit(self.last.inputs, self.last.outputs, self.last.inputs)
        middle = self._middle_size(height, width)
        self.resize(1, *middle)
        fit(dim, dim, dim)
        height, width = middle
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

        self.resize(1, *self.size)
        self.tiles = None
        self.p = Program()
        self._plan()

    def _run(self, x: np.ndarray) -> np.ndarray:
        """Takes and returns [height][width][channels]."""
        height, width, channels = x.shape
        if self.size != (height, width):
            self._start(height, width)
        room = -(-width // ROWS) * ROWS
        first = self.b.array(np.float16, height, room, self.first.inputs)
        first[:] = 0
        first[:, :width, :channels] = x
        self.seconds = self.k.gpu.run(self.p)
        made = self.b.array(np.float16, self.height, self.room, self.last.outputs)
        return made[:, : self.width, : self.last.real_outputs].astype(np.float32)


class Decoder(Coder):
    """Grows in three places, after the attention."""

    def __init__(self, kernels: Kernels, checkpoint: Checkpoint, prefix="decoder."):
        super().__init__(kernels, checkpoint, prefix, "up", kernels.fast)

    def _change_size(self):
        self.resize(1, self.height * 2, self.width * 2)

    def _middle_size(self, height, width):
        return height, width

    def _plan(self):
        self._activate(self.first.inputs, self.b)
        self._convolve(self.first, self.a)
        self._middle()
        for resnets, up in self.blocks:
            for block in resnets:
                self._resnet(block)
            if up:
                self._activate(up.inputs, self.a, up=2)
                self._convolve(up, self.a)
                self.p.split()
        self._activate(self.last.inputs, self.a, self.last_norm)
        self._convolve(self.last, self.b)

    def __call__(self, latents: np.ndarray) -> np.ndarray:
        """Makes [height * 8][width * 8][3] of [height][width][channels]."""
        return self._run(latents)


class Encoder(Coder):
    """Shrinks in three places, before the attention."""

    def __init__(self, kernels: Kernels, checkpoint: Checkpoint, prefix="encoder."):
        # Always with 16 bits: this takes no time next to the steps, and all of them see it.
        super().__init__(kernels, checkpoint, prefix, "down", kernels.exact)

    def _change_size(self):
        self.resize(1, self.height // 2, self.width // 2)

    def _middle_size(self, height, width):
        times = 2 ** sum(change is not None for _, change in self.blocks)
        return height // times, width // times

    def _plan(self):
        self._activate(self.first.inputs, self.b)
        self._convolve(self.first, self.a)
        for resnets, down in self.blocks:
            for block in resnets:
                self._resnet(block)
            if down:
                self._activate(down.inputs, self.a)
                self._halve(down, self.a)
                self.p.split()
        self._middle()
        self._activate(self.last.inputs, self.a, self.last_norm)
        self._convolve(self.last, self.b)

    def __call__(self, pixels: np.ndarray) -> np.ndarray:
        """Makes means and variances of [height / 8][width / 8][channels] of [height][width][3]."""
        return self._run(pixels)


PAD_PIXELS = ROWS * SGS
