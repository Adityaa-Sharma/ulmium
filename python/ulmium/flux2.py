"""FLUX.2 klein: the transformer that turns noise into an image, a few steps at a time."""

import numpy as np

from .diffusion import HEADS, LAYER, PLAIN, STREAM, Checkpoint, Kernels, padded, silu, turns, wave
from .gpu import Program

WIDTH = 128  # elements per head
NORM_EPS = 1e-5


class Transformer:
    def __init__(self, kernels: Kernels, checkpoint: Checkpoint):
        self.k = k = kernels
        c = checkpoint
        self.dim, self.channels = c.matrix("x_embedder")
        self.heads = self.dim // WIDTH
        self.hidden = c.matrix("transformer_blocks.0.ff.linear_out")[1]
        dim, hidden = self.dim, self.hidden
        load = lambda name: k.load(c, name)
        floats = lambda name: k.floats(c.read(name))

        self.time = [load(f"time_guidance_embed.linear_{i}") for i in (1, 2)]
        self.modulation = [
            load(name + ".linear")
            for name in (
                "double_stream_modulation_img double_stream_modulation_txt "
                "single_stream_modulation norm_out"
            ).split()
        ]
        self.embed_image, self.embed_text = load("x_embedder"), load("context_embedder")
        self.out = load("proj_out")
        self.doubles, self.singles = [], []
        while f"transformer_blocks.{len(self.doubles)}.attn.to_q.weight" in c:
            at = f"transformer_blocks.{len(self.doubles)}."
            block = {}
            for side, qkv, out, mlp, norm in (
                ("image", "to_{}", "to_out", "ff", "norm_{}"),
                ("text", "add_{}_proj", "to_add_out", "ff_context", "norm_added_{}"),
            ):
                both = load(at + mlp + ".linear_in")
                block[side] = {
                    **{x: load(at + "attn." + qkv.format(x)) for x in "qkv"},
                    **{"norm_" + x: floats(f"{at}attn.{norm.format(x)}.weight") for x in "qk"},
                    "out": load(at + "attn." + out),
                    "gate": both.rows(0, hidden),
                    "up": both.rows(hidden, hidden),
                    "down": load(at + mlp + ".linear_out"),
                }
            self.doubles.append(block)
        while f"single_transformer_blocks.{len(self.singles)}.attn.to_out.weight" in c:
            at = f"single_transformer_blocks.{len(self.singles)}.attn."
            all_ = load(at + "to_qkv_mlp_proj")
            self.singles.append({
                "qkv": all_.rows(0, 3 * dim),
                "gate": all_.rows(3 * dim, hidden),
                "up": all_.rows(3 * dim + hidden, hidden),
                "out": load(at + "to_out"),
                **{"norm_" + x: floats(f"{at}norm_{x}.weight") for x in "qk"},
            })  # fmt: skip
        k.loaded()
        self.memory = []

    def _small(self, linear, x):
        """A product for a few rows, straight from and to NumPy."""
        k, p = self.k, Program()
        n = len(x)
        memory = [k.floats(x), k.gpu.memory(padded(n) * linear.outputs * 4)]
        codes = k.codes(n, linear.inputs, k.exact)
        k.prepare(p, k.exact, linear.inputs, n, memory[0], k.ones, k.zeros, codes)
        k.product(p, k.exact, linear, n, codes, memory[1], PLAIN)
        k.gpu.run(p)
        y = memory[1].array(np.float32, n, linear.outputs).copy()
        for m in (*memory, *codes):
            m.free()
        return y

    def start(self, text: np.ndarray, height: int, width: int, times, references=()):
        """Gets ready for an image of height x width latents. text has a row per token.

        times are the points in time of all steps, from 1000 down to 0. references are latents of
        images to look at, as [height][width][channels].
        """
        k, gpu, dim, heads = self.k, self.k.gpu, self.dim, self.heads
        for m in self.memory:
            m.free()
        # The references come after the image, and only what the image becomes is computed.
        self.n_text, self.n_made = len(text), height * width
        self.n_image = self.n_made + sum(x.shape[0] * x.shape[1] for x in references)
        assert self.n_text % 16 == 0
        n = self.n = self.n_text + self.n_image
        room = padded(n)
        ids = np.zeros((n, 4))
        ids[: self.n_text, 3] = np.arange(self.n_text)
        first = self.n_text
        for i, (h, w) in enumerate([(height, width), *(x.shape[:2] for x in references)]):
            places = ids[first : first + h * w]
            places[:, 0] = i * 10
            places[:, 1], places[:, 2] = np.divmod(np.arange(h * w), w)
            first += h * w

        time = self._small(self.time[1], silu(self._small(self.time[0], wave(times))))
        parts = [self._small(m, silu(time)) for m in self.modulation]
        # Shift, scale and gate for each use. A scale of s multiplies by 1 + s.
        order = ["image1", "image2", "text1", "text2", "single"]
        three = np.concatenate(parts[:3], 1).reshape(len(times), 5, 3, dim)
        three[:, :, 1] += 1
        last = parts[3].reshape(len(times), 2, dim)
        last[:, 0] += 1
        table = k.floats(np.concatenate([three.reshape(len(times), 15, dim), last], 1))

        def row(step, i):
            return table[(step * 17 + i) * dim * 4 :]

        lib = k.fast
        code = k.code_bytes(lib)
        self.stream = gpu.memory(room * dim * 4)
        self.latents = gpu.memory(room * self.channels * 4)
        self.velocity = gpu.memory(room * self.channels * 4)
        self.text = k.floats(self._small(self.embed_text, text))
        self.places = k.floats(turns(ids, (32,) * 4, 2000))
        self.raw = gpu.memory(3 * heads * room * WIDTH * 2)
        self.q, self.k_ = (
            (gpu.memory(heads * room * WIDTH * code), gpu.memory(heads * room * 4)) for _ in "qk"
        )
        self.codes = k.codes(n, dim, lib)
        self.inner = k.codes(n, dim + self.hidden, lib)
        self.latent_codes = k.codes(self.n_image, self.channels, k.exact)
        self.last_codes = k.codes(self.n_made, dim, k.exact)
        self.memory = [table, self.stream, self.latents, self.velocity, self.text, self.places]
        self.memory += [self.raw, *self.q, *self.k_, *self.codes, *self.inner]
        self.memory += [*self.latent_codes, *self.last_codes]
        if references:
            rows = np.concatenate([x.reshape(-1, self.channels) for x in references])
            self.latents.array(np.float32, self.n_image, self.channels)[self.n_made :] = rows
        self.programs = []
        for step in range(len(times)):
            use = {name: [row(step, i * 3 + j) for j in range(3)] for i, name in enumerate(order)}
            self.programs.append(self._program(use, row(step, 15), row(step, 16)))

    def _program(self, use, last_scale, last_shift):
        k, p, lib = self.k, Program(), self.k.fast
        dim, hidden, heads = self.dim, self.hidden, self.heads
        n, n_text, n_image, room = self.n, self.n_text, self.n_image, padded(self.n)
        sides = [("image", n_text, n_image), ("text", 0, n_text)]
        q, key, v = (self.raw[i * heads * room * WIDTH * 2 :] for i in range(3))
        layout = {"STRIDE": WIDTH, "TOKENS": room}

        k.prepare(
            p, k.exact, self.channels, n_image, self.latents, k.ones, k.zeros, self.latent_codes
        )
        image = self.stream[n_text * dim * 4 :]
        k.product(p, k.exact, self.embed_image, n_image, self.latent_codes, image, PLAIN)
        for block in self.doubles:
            for i, (side, first, count) in enumerate(sides):
                shift, scale, _ = use[side + "1"]
                k.prepare(p, lib, dim, count, self.stream, scale, shift, self.codes, LAYER,
                          first=first, wait=i == 0)  # fmt: skip
            wait = True
            for side, first, count in sides:
                for x, to in (("q", q), ("k", key), ("v", v)):
                    k.product(p, lib, block[side][x], count, self.codes, to, HEADS, first=first,
                              wait=wait, **layout)  # fmt: skip
                    wait = False
            wait = True
            for side, first, count in sides:
                for x, raw, to in (("q", q, self.q), ("k", key, self.k_)):
                    k.rotate(p, lib, WIDTH, heads, room, count, raw, block[side]["norm_" + x],
                             self.places, to, eps=NORM_EPS, first=first, wait=wait)  # fmt: skip
                    wait = False
            k.attention(p, lib, WIDTH, heads, n, room, self.q, self.k_, v, self.codes, dim)
            for i, (side, first, count) in enumerate(sides):
                k.product(p, lib, block[side]["out"], count, self.codes, self.stream, STREAM,
                          use[side + "1"][2], first=first, wait=i == 0)  # fmt: skip
            for i, (side, first, count) in enumerate(sides):
                shift, scale, _ = use[side + "2"]
                k.prepare(p, lib, dim, count, self.stream, scale, shift, self.codes, LAYER,
                          first=first, wait=i == 0)  # fmt: skip
            for i, (side, first, count) in enumerate(sides):
                k.gated_mlp(p, lib, block[side]["gate"], block[side]["up"], count, self.codes,
                            self.inner, hidden, first=first, wait=i == 0)  # fmt: skip
            for i, (side, first, count) in enumerate(sides):
                k.product(p, lib, block[side]["down"], count, self.inner, self.stream, STREAM,
                          use[side + "2"][2], first=first, wait=i == 0)  # fmt: skip
            p.split()
        shift, scale, gate = use["single"]
        for block in self.singles:
            k.prepare(p, lib, dim, n, self.stream, scale, shift, self.codes, LAYER)
            k.product(p, lib, block["qkv"], n, self.codes, self.raw, HEADS, **layout)
            k.gated_mlp(p, lib, block["gate"], block["up"], n, self.codes, self.inner,
                        dim + hidden, to_first=dim // 64, wait=False)  # fmt: skip
            for i, (x, raw, to) in enumerate((("q", q, self.q), ("k", key, self.k_))):
                k.rotate(p, lib, WIDTH, heads, room, n, raw, block["norm_" + x], self.places, to,
                         eps=NORM_EPS, wait=i == 0)  # fmt: skip
            k.attention(p, lib, WIDTH, heads, n, room, self.q, self.k_, v, self.inner,
                        dim + hidden)  # fmt: skip
            k.product(p, lib, block["out"], n, self.inner, self.stream, STREAM, gate)
            p.split()
        made = self.n_made
        k.prepare(p, k.exact, dim, made, image, last_scale, last_shift, self.last_codes, LAYER)
        k.product(p, k.exact, self.out, made, self.last_codes, self.velocity, PLAIN)
        return p

    def step(self, i: int, latents: np.ndarray) -> np.ndarray:
        """Returns where the latents should move at the time of step i. One row per token."""
        self.latents.array(np.float32, *latents.shape)[:] = latents
        self.stream.array(np.float32, self.n_text, self.dim)[:] = self.text.array(
            np.float32, self.n_text, self.dim
        )
        self.seconds = self.k.gpu.run(self.programs[i])
        return self.velocity.array(np.float32, *latents.shape)
