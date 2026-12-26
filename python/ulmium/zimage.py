"""Z-Image: the transformer that turns noise into an image, with text after the image tokens."""

import numpy as np

from .diffusion import HEADS, LAYER, PLAIN, RMS, Checkpoint, Kernels, padded, silu, turns, wave
from .gpu import Program

WIDTH = 128  # elements per head
EPS = 1e-5
MULTIPLE = 32  # both the image and the text are padded to this many tokens
LOUD = 3  # values reach 1.4e5


class Transformer:
    def __init__(self, kernels: Kernels, checkpoint: Checkpoint):
        self.k = k = kernels
        c = checkpoint
        self.dim, self.channels = c.matrix("all_x_embedder.2-1")
        self.heads = self.dim // WIDTH

        def with_bias(name):
            return k.load(c, name), k.floats(c.read(name + ".bias"))

        def dense(name):
            return c.read(name + ".weight"), c.read(name + ".bias")

        self.embed_image = with_bias("all_x_embedder.2-1")
        self.out = with_bias("all_final_layer.2-1.linear")
        self.last = dense("all_final_layer.2-1.adaLN_modulation.1")
        self.time = [dense(f"t_embedder.mlp.{i}") for i in (0, 2)]
        self.text_norm = c.read("cap_embedder.0.weight")
        self.embed_text = dense("cap_embedder.1")
        self.pads = [c.read(name).reshape(-1) for name in ("x_pad_token", "cap_pad_token")]
        self.refiners, self.text_refiners, self.layers = (
            self._blocks(c, name) for name in ("noise_refiner", "context_refiner", "layers")
        )
        k.loaded()
        self.hidden = self.layers[0]["up"].outputs
        self.memory = []

    def _blocks(self, c, name):
        k, blocks = self.k, []
        while f"{name}.{len(blocks)}.attention.to_q.weight" in c:
            at = f"{name}.{len(blocks)}."
            block = {
                x: k.load(c, at + tensor)
                for x, tensor in (
                    ("q", "attention.to_q"),
                    ("k", "attention.to_k"),
                    ("v", "attention.to_v"),
                    ("out", "attention.to_out.0"),
                    ("gate", "feed_forward.w1"),
                    ("up", "feed_forward.w3"),
                    ("down", "feed_forward.w2"),
                )
            }
            for x in "qk":
                block["norm_" + x] = k.floats(c.read(f"{at}attention.norm_{x}.weight"))
            block["norms"] = [
                c.read(f"{at}{x}.weight")
                for x in ("attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2")
            ]
            at += "adaLN_modulation.0"
            if at + ".weight" in c:
                block["modulation"] = c.read(at + ".weight"), c.read(at + ".bias")
            blocks.append(block)
        return blocks

    def start(self, text: np.ndarray, height: int, width: int, times):
        """Gets ready for an image of height x width tokens. text has a row per token.

        times are the points in time of all steps, from 0 up to 1000.
        """
        k, gpu, dim, heads = self.k, self.k.gpu, self.dim, self.heads
        for m in self.memory:
            m.free()
        self.n_image = height * width
        first = -(-self.n_image // MULTIPLE) * MULTIPLE
        n_text = -(-len(text) // MULTIPLE) * MULTIPLE
        self.first_text, self.n_text, n = first, n_text, first + n_text
        room = self.room = padded(n)
        ids = np.zeros((n, 3))
        ids[: self.n_image, 0] = n_text + 1
        ids[: self.n_image, 1] = np.repeat(np.arange(height), width)
        ids[: self.n_image, 2] = np.tile(np.arange(width), height)
        ids[first:, 0] = 1 + np.arange(n_text)

        rows = text / np.sqrt((text**2).mean(-1, keepdims=True) + EPS) * self.text_norm
        texts = np.tile(self.pads[1], (n_text, 1))
        texts[: len(text)] = rows @ self.embed_text[0].T + self.embed_text[1]

        lib = k.fast
        code = k.code_bytes(lib)
        sizes = [room * dim * 4] * 2 + [room * self.channels * 4] * 2
        sizes += [3 * heads * room * WIDTH * 2]
        sizes += [heads * room * WIDTH * code, heads * room * 4] * 2
        self.memory = [gpu.memory(size) for size in sizes]
        self.stream, self.made, self.latents, self.velocity, self.raw, q, qs, key, ks = self.memory
        self.q, self.k_ = (q, qs), (key, ks)
        self.places = k.floats(turns(ids, (32, 48, 48), 256))
        self.codes, self.inner = k.codes(n, dim, lib), k.codes(n, self.hidden, lib)
        self.latent_codes = k.codes(self.n_image, self.channels, k.exact)
        self.last_codes = k.codes(self.n_image, dim, k.exact)
        self.memory += [self.places, *self.codes, *self.inner, *self.latent_codes]
        self.memory += self.last_codes

        # The text does not depend on the time, so what refines it runs once.
        self.stream.array(np.float32, room, dim)[first:n] = texts
        self.made.array(np.float32)[:] = 0
        p = Program()
        gate = None
        for block in self.text_refiners:
            scales = [k.floats(x) for x in block["norms"]]
            self.memory += scales
            gate = self._block(p, block, scales, gate, first, n_text)
        if gate:
            self._flush(p, gate, first, n_text)
        gpu.run(p)
        self.text = self.stream.array(np.float32, room, dim)[first:n].copy()

        x = wave(times)
        for i, (w, b) in enumerate(self.time):
            x = (silu(x) if i else x) @ w.T + b
        self.programs = [self._program(t) for t in x]

    def _scales(self, block, time):
        """The four vectors of a block: a norm's weight times the modulation."""
        w, b = block["modulation"]
        m = (w @ time + b).reshape(4, self.dim)
        m = [1 + m[0], np.tanh(m[1]), 1 + m[2], np.tanh(m[3])]
        scales = [self.k.floats(x * y) for x, y in zip(block["norms"], m, strict=True)]
        self.memory += scales
        return scales

    def _flush(self, p, gate, first, count):
        """Adds what the last layer made to the stream."""
        k = self.k
        k.prepare(p, k.fast, self.dim, count, self.stream, k.ones, k.zeros, self.codes,
                  made=self.made, gate=gate, eps=EPS, first=first)  # fmt: skip

    def _block(self, p, block, scales, gate, first, count):
        """gate is that of the layer before, whose result waits in `made`. Returns the next one."""
        k, lib, dim, heads, room = self.k, self.k.fast, self.dim, self.heads, self.room
        q, key, v = (self.raw[i * heads * room * WIDTH * 2 :] for i in range(3))
        norm1, gate1, norm2, gate2 = scales
        made = self.made if gate else None
        k.prepare(p, lib, dim, count, self.stream, norm1, k.zeros, self.codes, RMS, EPS, made,
                  gate, first)  # fmt: skip
        for x, to in (("q", q), ("k", key), ("v", v)):
            k.product(p, lib, block[x], count, self.codes, to, HEADS, first=first, wait=x == "q",
                      STRIDE=WIDTH, TOKENS=room, LOUD=LOUD if x == "v" else 0)  # fmt: skip
        for x, raw, to in (("q", q, self.q), ("k", key, self.k_)):
            k.rotate(p, lib, WIDTH, heads, room, count, raw, block["norm_" + x], self.places, to,
                     eps=EPS, first=first, wait=x == "q")  # fmt: skip
        k.attention(p, lib, WIDTH, heads, count, room, self.q, self.k_, v, self.codes, dim,
                    first=first, loud=LOUD)  # fmt: skip
        k.product(p, lib, block["out"], count, self.codes, self.made, PLAIN, first=first)
        k.prepare(p, lib, dim, count, self.stream, norm2, k.zeros, self.codes, RMS, EPS, self.made,
                  gate1, first)  # fmt: skip
        k.gated_mlp(p, lib, block["gate"], block["up"], count, self.codes, self.inner, self.hidden,
                    first=first)  # fmt: skip
        k.product(p, lib, block["down"], count, self.inner, self.made, PLAIN, first=first)
        p.split()
        return gate2

    def _program(self, time):
        k, p, dim = self.k, Program(), self.dim
        linear, bias = self.embed_image
        k.prepare(p, k.exact, self.channels, self.n_image, self.latents, k.ones, k.zeros,
                  self.latent_codes)  # fmt: skip
        k.product(p, k.exact, linear, self.n_image, self.latent_codes, self.stream, PLAIN, bias)
        first, n = self.first_text, self.first_text + self.n_text
        if self.n_image < first:
            pad = k.floats(np.tile(self.pads[0], (first - self.n_image, 1)))
            self.memory.append(pad)
            k.copy(p, pad, self.stream[self.n_image * dim * 4 :], (first - self.n_image) * dim)
        gate = None
        for block in self.refiners:
            gate = self._block(p, block, self._scales(block, time), gate, 0, first)
        if gate:
            self._flush(p, gate, 0, first)
            gate = None
        for block in self.layers:
            gate = self._block(p, block, self._scales(block, time), gate, 0, n)
        w, b = self.last
        scale = k.floats(1 + w @ silu(time) + b)
        self.memory.append(scale)
        linear, bias = self.out
        k.prepare(p, k.exact, dim, self.n_image, self.stream, scale, k.zeros, self.last_codes,
                  LAYER, EPS, self.made, gate)  # fmt: skip
        k.product(p, k.exact, linear, self.n_image, self.last_codes, self.velocity, PLAIN, bias)
        return p

    def step(self, i: int, latents: np.ndarray) -> np.ndarray:
        """Returns where the latents should move at the time of step i. One row per token."""
        self.latents.array(np.float32, *latents.shape)[:] = latents
        first = self.first_text
        self.stream.array(np.float32, self.room, self.dim)[first : first + self.n_text] = self.text
        self.seconds = self.k.gpu.run(self.programs[i])
        return -self.velocity.array(np.float32, *latents.shape)
