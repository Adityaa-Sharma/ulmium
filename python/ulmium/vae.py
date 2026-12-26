"""The decoder that turns latents into the pixels of an image."""

import numpy as np

from .diffusion import GROUP, HEADS, PLAIN, ROWS, SGS, STRIP, Checkpoint, Kernels, padded
from .gpu import Program


class Convolution:
    def __init__(self, k: Kernels, checkpoint: Checkpoint, name):
        w = checkpoint.read(name + ".weight")
        if w.shape[1] != w.shape[2]:
            w = w.transpose(0, 2, 3, 1)  # to [outputs][height][width][inputs]
        self.real_outputs, kernel, _, inputs = w.shape
        self.taps = kernel**2
        # Kernels take 64 outputs and 128 inputs at a time.
        self.outputs, self.inputs = -(-w.shape[0] // 64) * 64, -(-inputs // 128) * 128
        full = np.zeros((self.outputs, self.taps, self.inputs), np.float32)
        full[: len(w), :, :inputs] = w.reshape(len(w), self.taps, inputs)
        # To [outputs / 64][group][tap][64 outputs][64].
        full = full.reshape(-1, 64, self.taps, self.inputs // GROUP, GROUP)
        full = full.transpose(0, 3, 2, 1, 4)
        # Factors in 16 bits, rounded up so that no weight is larger than 127 of them.
        factors = np.abs(full).max(-1) / 127
        bits = (np.maximum(factors, 1e-30).view(np.uint32) + 0xFFFF) >> 16
        factors = (bits << 16).view(np.float32)
        self.weights = k.gpu.put(np.rint(full / factors[..., None]).astype(np.int8))
        self.factors = k.gpu.put(bits.astype(np.uint16))
        bias = np.zeros(self.outputs, np.float32)
        bias[: len(w)] = checkpoint.read(name + ".bias")
        self.bias = k.floats(bias)


class Decoder:
    """Maps of size height x width go through resnets, and grow in three places."""

    def __init__(self, kernels: Kernels, checkpoint: Checkpoint, prefix="decoder."):
        self.k = k = kernels
        c = checkpoint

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

    def _size(self, conv_or_width):
        """Constants and threadgroups for tiles of an image."""
        rows = -(-self.height * self.room // PAD_PIXELS)
        columns = conv_or_width // 64
        strip = STRIP if columns % STRIP == 0 else columns
        return [strip, rows, self.width, self.height, self.room], (columns * rows,)

    def _activate(self, channels, source, norm=None, up=1):
        """Fills codes from a map, after settling the sums of its norm."""
        k, p = self.k, self.p
        if norm:
            constants, _ = self._size(channels)
            settle = k._pipeline(k.fast, "settle", IN=channels)
            p.add(settle, [self.sums, self.norms], constants, (32,), 256, (64,))
        before = self.room
        if up > 1:
            self.width, self.height = self.width * up, self.height * up
            self.room = -(-self.width // ROWS) * ROWS
        pipeline = k._pipeline(k.fast, "activate", IN=channels, NORMED=int(bool(norm)), UP=up)
        memory = [source, self.norms, *(norm or (k.ones, k.zeros)), self.codes, self.steps]
        groups = -(-self.width // SGS), self.height, channels // 128
        p.add(pipeline, memory, [self.width, self.height, self.room, before], groups, 32 * SGS)

    def _convolve(self, c: Convolution, to, adds=False):
        k = self.k
        pipeline = k._pipeline(
            k.fast, "convolve", IN=c.inputs, OUT=c.outputs, TAPS=c.taps, ADDS=int(adds)
        )
        constants, groups = self._size(c.outputs)
        memory = [self.codes, self.steps, c.weights, c.factors, c.bias, to, self.sums]
        self.p.add(pipeline, memory, constants, groups, 32 * SGS, (16 * SGS * 8,))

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
        constants, _ = self._size(dim)
        p.add(k._pipeline(lib, "settle", IN=dim), [self.sums, self.norms], constants, (32,), 256,
              (64,))  # fmt: skip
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
        if self.size:
            for m in self.memory:
                m.free()
        self.size = height, width
        code = k.code_bytes(k.fast)
        dim = self.first.outputs
        # The largest maps and codes, while walking through the blocks.
        h, w, channels = height, width, dim
        a, b, codes = h * (w + 16) * dim, h * (w + 16) * dim, (h + 2) * (w + 18) * dim
        for resnets, up in self.blocks:
            for _, conv1, _, conv2, _ in resnets:
                size = h * (w + 16)
                a = max(a, size * max(conv1.inputs, conv2.outputs))
                b = max(b, size * conv1.outputs)
                codes = max(codes, (h + 2) * (w + 18) * max(conv1.inputs, conv2.inputs))
                channels = conv2.outputs
            if up:
                h, w = h * 2, w * 2
                a = max(a, h * (w + 16) * up.outputs)
                codes = max(codes, (h + 2) * (w + 18) * channels)
        n = padded(height * width)
        tiles = -(-h * (w + 16) // PAD_PIXELS) * 16 * 8
        self.memory = [
            gpu.memory(size)
            for size in (
                a * 2, b * 2, codes * code, codes // GROUP * 8, tiles * dim // 64,
                tiles * dim // 64, 32 * 8, n * dim * 4, 3 * n * dim * 2, n * dim * code, n * 4,
                n * dim * code, n * 4, n * dim * code, n * dim // GROUP * 8, n * dim * 4,
            )
        ]  # fmt: skip
        (self.a, self.b, self.codes, self.steps, self.sums, self.other_sums, self.norms,
         self.stream, self.heads, q, qs, key, ks, tokens, token_steps,
         self.still) = self.memory  # fmt: skip
        self.q, self.k_, self.token_codes = (q, qs), (key, ks), (tokens, token_steps)
        self.still.array(np.float32, n * dim // 2, 2)[:] = 1, 0

        self.height, self.width, self.room = height, width, -(-width // ROWS) * ROWS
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
