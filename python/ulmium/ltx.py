"""LTX-2.3: the transformer that makes a video and its sound, and what prepares the text for it.

Video and audio have a stream of tokens each. Layers of the two do not depend on each other, so
operations come in pairs that the GPU can run at the same time.
"""

import numpy as np

from .diffusion import (
    HEADS,
    LAYER,
    PLAIN,
    RMS,
    STREAM,
    Checkpoint,
    Kernels,
    padded,
    silu,
    wave,
)
from .gpu import Program

N_HEADS = 32
EPS = 1e-6
THETA = 10000.0
LONGEST = 20, 2048, 2048  # seconds, and pixels each way
KINDS = "video", "audio"


def split_turns(positions, longest, width) -> np.ndarray:
    """How positions rotate pairs of elements: [token][width / 2], cosines and sines.

    The axes take turns, from slow to fast. The first pairs stay as they are if there are more.
    """
    tokens, axes = positions.shape
    pairs = width // 2
    n = width // (2 * axes)
    speed = THETA ** np.linspace(0, 1, n) * np.pi / 2
    out = np.zeros((tokens, pairs, 2), np.float32)
    out[..., 0] = 1
    for axis in range(axes):
        # Few positions differ, so this computes each only once.
        values, which = np.unique(positions[:, axis], return_inverse=True)
        angles = np.outer(values / longest[axis] * 2 - 1, speed)
        some = np.stack([np.cos(angles), np.sin(angles)], -1).astype(np.float32)
        out[:, pairs - n * axes + axis :: axes] = some[which]
    return out


class Side:
    """The memory for the tokens of the video, the audio, or the text for one of them."""

    def __init__(self, k: Kernels, lib, dim, tokens, hidden=0, turns=None, cross=None):
        self.dim, self.tokens, self.room = dim, tokens, padded(tokens)
        self.clean = 0  # tokens at the start that have no noise
        n, gpu = self.room, k.gpu
        code = k.code_bytes(lib)
        self.stream = gpu.memory(n * dim * 4)
        self.codes, self.other = k.codes(tokens, dim, lib), k.codes(tokens, dim, lib)
        self.raw = [gpu.memory(n * dim * 2) for _ in range(3)]
        self.values = self.raw[2]
        self.queries, self.keys = (
            (gpu.memory(n * dim * code), gpu.memory(n * N_HEADS * 4)) for _ in range(2)
        )
        self.gates = gpu.memory(n * 64 * 4)
        self.mixed = k.codes(tokens, dim, lib)
        self.inner = k.codes(tokens, hidden, lib) if hidden else ()
        self.turns = k.floats(turns) if turns is not None else None
        self.cross = k.floats(cross) if cross is not None else self.turns

    def free(self):
        memory = [self.stream, *self.codes, *self.other, *self.raw, *self.queries, *self.keys]
        memory += [self.gates, *self.mixed, *self.inner]
        for m in memory + [m for m in (self.turns, self.cross) if m]:
            if m.buffer is not None:
                m.free()
                m.buffer = None


class Layers:
    """Loads and lists the two kinds of layers, which the text's transformers have too."""

    def __init__(self, k: Kernels, lib, eps=EPS):
        self.k, self.lib, self.eps = k, lib, eps

    def linear(self, c: Checkpoint, name):
        return self.k.load(c, name), c.read(name + ".bias")

    def attention(self, c: Checkpoint, at, out="to_out"):
        k = self.k
        layer = {}
        for x in ("to_q", "to_k", "to_v"):
            matrix, bias = self.linear(c, f"{at}.{x}")
            layer[x] = matrix, k.floats(bias)
        layer["out"] = self.linear(c, f"{at}.{out}")
        for x in ("q_norm", "k_norm"):
            layer[x] = k.floats(c.read(f"{at}.{x}.weight"))
        # Products make 64 outputs at a time, and there are 32 gates.
        name = f"{at}.to_gate_logits"
        inputs = c.matrix(name)[1]
        weights = np.zeros((64, inputs), np.float32)
        weights[:N_HEADS] = c.rows(name, np.arange(N_HEADS))
        bias = np.zeros(64)
        bias[:N_HEADS] = c.read(name + ".bias")
        layer["gate"] = k.quantize(weights), k.floats(bias)
        return layer

    def mlp(self, c: Checkpoint, first, last):
        matrix, bias = self.linear(c, first)
        return {"up": (matrix, self.k.floats(bias)), "out": self.linear(c, last)}

    def add_attention(self, p, parts):
        """Lists layers that may run at the same time.

        A part has the layer, two sides with their codes, the turns of both, and what its result
        is multiplied by, with the same times the layer's bias.
        """
        k, lib = self.k, self.lib
        for i, (layer, side, codes, other, other_codes, *_) in enumerate(parts):
            for x, s, code, to in (
                ("to_q", side, codes, side.raw[0]),
                ("to_k", other, other_codes, other.raw[1]),
                ("to_v", other, other_codes, other.values),
            ):
                matrix, bias = layer[x]
                k.product(p, lib, matrix, s.tokens, code, to, HEADS, bias, TOKENS=s.room,
                          STRIDE=matrix.outputs // N_HEADS, wait=i == 0 and x == "to_q")  # fmt: skip
            matrix, bias = layer["gate"]
            k.product(p, lib, matrix, side.tokens, codes, side.gates, PLAIN, bias, wait=False)
        for i, (layer, side, _, other, _, turns, other_turns, *_) in enumerate(parts):
            width = layer["to_q"][0].outputs // N_HEADS
            for x, s, raw, to, turn in (
                ("q_norm", side, side.raw[0], side.queries, turns),
                ("k_norm", other, other.raw[1], other.keys, other_turns),
            ):
                k.rotate(p, lib, width, N_HEADS, s.room, s.tokens, raw, layer[x], turn, to,
                         paired=False, eps=self.eps, whole=True,
                         wait=i == 0 and x == "q_norm")  # fmt: skip
        for i, (layer, side, _, other, *_) in enumerate(parts):
            inner = layer["to_q"][0].outputs
            k.attention(p, lib, inner // N_HEADS, N_HEADS, side.tokens, side.room, side.queries,
                        other.keys, other.values, side.mixed, inner, keys=other.tokens,
                        key_stride=other.room, gates=side.gates, wait=i == 0)  # fmt: skip
        self._add(p, [(layer, side, side.mixed, *part[-2:]) for part in parts
                      for layer, side in [part[:2]]])  # fmt: skip

    def _add(self, p, parts):
        for i, (layer, side, codes, gate, more) in enumerate(parts):
            self.k.product(p, self.lib, layer["out"][0], side.tokens, codes, side.stream, STREAM,
                           gate, more, wait=i == 0, others=side.clean)  # fmt: skip

    def add_mlp(self, p, parts):
        """Lists MLPs of a layer, a side, and what its result is multiplied by as above."""
        for i, (layer, side, *_) in enumerate(parts):
            matrix, bias = layer["up"]
            self.k.gelu_mlp(p, self.lib, matrix, bias, side.tokens, side.codes, side.inner,
                            wait=i == 0)  # fmt: skip
        self._add(p, [(layer, side, side.inner, *gates) for layer, side, *gates in parts])

    def prepare(self, p, side, scale, shift, codes=None, norm=RMS, wait=True):
        self.k.prepare(p, self.lib, side.dim, side.tokens, side.stream, scale, shift,
                       codes or side.codes, norm, EPS, wait=wait, others=side.clean)  # fmt: skip


class Connector:
    """Turns what a language model has between its layers into tokens for video and for audio."""

    def __init__(self, k: Kernels, c: Checkpoint):
        self.k = k
        self.layers = layers = Layers(k, k.exact, 1e-5)
        # The names start with "connector." in some files.
        root = next(n for n in c.tensors if n.endswith("video_aggregate_embed.weight"))
        root = root[: root.index("text_embedding_projection")]
        self.parts = []
        for kind in KINDS:
            at = f"{root}{kind}_embeddings_connector."
            matrix, bias = layers.linear(
                c, f"{root}text_embedding_projection.{kind}_aggregate_embed"
            )
            blocks = []
            while f"{at}transformer_1d_blocks.{len(blocks)}.attn1.to_q.weight" in c:
                block = f"{at}transformer_1d_blocks.{len(blocks)}."
                attention = layers.attention(c, block + "attn1", "to_out.0")
                mlp = layers.mlp(c, block + "ff.net.0.proj", block + "ff.net.2")
                for layer in (attention, mlp):
                    layer["more"] = k.floats(layer["out"][1])
                blocks.append((attention, mlp))
            self.parts.append((matrix, k.floats(bias), c.read(at + "learnable_registers"), blocks))
        k.loaded()

    def __call__(self, states: np.ndarray, tokens=1024):
        """states are [layer][token][width], without padding. Returns two [tokens][width]."""
        k, gpu = self.k, self.k.gpu
        count = states.shape[1]
        scale = 1 / np.sqrt((states**2).mean(-1, keepdims=True) + EPS)
        rows = (states * scale).transpose(1, 2, 0).reshape(count, -1)
        results = []
        for matrix, bias, registers, blocks in self.parts:
            dim = matrix.outputs
            codes = k.rounded(rows * np.sqrt(dim / states.shape[-1]))
            turns = split_turns(np.arange(tokens)[:, None], (4096,), dim)
            hidden = blocks[0][1]["up"][0].outputs
            side = Side(k, k.exact, dim, tokens, hidden, turns)
            # The text comes first. Tokens that the model has learned fill the rest.
            stream = side.stream.array(np.float32, side.room, dim)
            stream[:tokens] = np.tile(registers, (tokens // len(registers), 1))
            p = Program()
            k.product(p, k.exact, matrix, count, codes, side.stream, PLAIN, bias)
            gpu.run(p)
            stream[count:tokens] = np.tile(registers, (tokens // len(registers), 1))[count:]
            p = Program()
            layers = self.layers
            for attention, mlp in blocks:
                layers.prepare(p, side, k.ones, k.zeros)
                part = attention, side, side.codes, side, side.codes, side.turns, side.turns
                layers.add_attention(p, [(*part, k.ones, attention["more"])])
                layers.prepare(p, side, k.ones, k.zeros)
                layers.add_mlp(p, [(mlp, side, k.ones, mlp["more"])])
                p.split()
            gpu.run(p)
            x = stream[:tokens] / np.sqrt((stream[:tokens] ** 2).mean(-1, keepdims=True) + EPS)
            results.append(x.copy())
            side.free()
            for m in codes:
                m.free()
        return results


class Transformer:
    def __init__(self, kernels: Kernels, checkpoint: Checkpoint):
        self.k = k = kernels
        c = checkpoint
        self.layers = layers = Layers(k, k.fast)
        self.root = root = "transformer." if "transformer.patchify_proj.weight" in c else ""
        self.sides, self.memory = None, []

        def modulation(name):
            at = f"{root}{name}."
            names = "emb.timestep_embedder.linear1", "emb.timestep_embedder.linear2", "linear"
            return [self._dense(c, at + x) for x in names]

        self.ends = []
        for prefix in ("", "audio_"):
            into, bias = layers.linear(c, f"{root}{prefix}patchify_proj")
            out, out_bias = layers.linear(c, f"{root}{prefix}proj_out")
            table = c.read(f"{root}{prefix}scale_shift_table")
            self.ends.append((into, k.floats(bias), out, k.floats(out_bias), table))
        self.times = {
            "video": modulation("adaln_single"),
            "audio": modulation("audio_adaln_single"),
            "video_text": modulation("prompt_adaln_single"),
            "audio_text": modulation("audio_prompt_adaln_single"),
            "video_cross": modulation("av_ca_video_scale_shift_adaln_single"),
            "audio_cross": modulation("av_ca_audio_scale_shift_adaln_single"),
            "video_gate": modulation("av_ca_a2v_gate_adaln_single"),
            "audio_gate": modulation("av_ca_v2a_gate_adaln_single"),
        }
        self.blocks = []
        while f"{root}transformer_blocks.{len(self.blocks)}.attn1.to_q.weight" in c:
            at = f"{root}transformer_blocks.{len(self.blocks)}."
            block = {
                "self": [layers.attention(c, at + x) for x in ("attn1", "audio_attn1")],
                "text": [layers.attention(c, at + x) for x in ("attn2", "audio_attn2")],
                "cross": [
                    layers.attention(c, at + x)
                    for x in ("audio_to_video_attn", "video_to_audio_attn")
                ],
                "mlp": [
                    layers.mlp(c, f"{at}{x}.proj_in", f"{at}{x}.proj_out")
                    for x in ("ff", "audio_ff")
                ],
                "tables": [
                    c.read(at + x) for x in ("scale_shift_table", "audio_scale_shift_table")
                ],
                "text_tables": [
                    c.read(at + x)
                    for x in ("prompt_scale_shift_table", "audio_prompt_scale_shift_table")
                ],
                "cross_tables": [c.read(f"{at}scale_shift_table_a2v_ca_{x}") for x in KINDS],
            }
            self.blocks.append(block)
        k.loaded()

    @staticmethod
    def _dense(c, name):
        return c.rows(name, np.arange(c.matrix(name)[0])), c.read(name + ".bias")

    def start(self, texts, positions, times, clean=0):
        """Gets ready for one video. Its first tokens, as many as `clean`, have no noise.

        texts and positions are for video and audio. A position has seconds, y and x, or only
        seconds. times are the noise levels of all steps, from 0 to 1.
        """
        k, lib = self.k, self.k.fast
        self.free()
        self.sides, self.texts, self.latents = [], [], []
        for i, (text, where) in enumerate(zip(texts, positions, strict=True)):
            into = self.ends[i][0]
            dim, channels, tokens = into.outputs, into.inputs, len(where)
            cross = split_turns(where[:, :1], LONGEST, self.ends[1][0].outputs)
            turns = split_turns(where, LONGEST, dim)
            hidden = self.blocks[0]["mlp"][i]["up"][0].outputs
            self.sides.append(Side(k, lib, dim, tokens, hidden, turns, cross))
            self.texts.append(Side(k, lib, dim, len(text)))
            self.texts[i].stream.array(np.float32, self.texts[i].room, dim)[: len(text)] = text
            size = padded(tokens) * channels * 4
            first = k.codes(tokens, channels, k.exact), k.codes(tokens, dim, k.exact)
            self.latents.append((k.gpu.memory(size), k.gpu.memory(size), *first))
            self.memory += [*self.latents[i][:2], *first[0], *first[1]]
        self.sides[0].clean = clean
        self.programs = [self._program(t) for t in times]

    def free(self):
        """Lets go of the memory for the last video."""
        for side in (self.sides or []) + (self.texts if self.sides else []):
            side.free()
        for m in self.memory:
            m.free()
        self.memory = []

    def _floats(self, array):
        m = self.k.floats(array)
        self.memory.append(m)
        return m

    def _modulate(self, name, count, time):
        """The vectors that depend on the time, and what they are made from."""
        x = wave(np.array([time * 1000]))[0]
        (a, a0), (b, b0), (w, w0) = self.times[name]
        x = b @ silu(a @ x + a0) + b0
        return (w @ silu(x) + w0).reshape(count, -1), x

    def _program(self, time):
        k, layers, p = self.k, self.layers, Program()
        f, sides, texts = self._floats, self.sides, self.texts
        made = {x: self._modulate(x, 9, time) for x in KINDS}
        if sides[0].clean:
            # Vectors for the video get a second row, for tokens without noise.
            still = self._modulate("video", 9, 0)
            made["video"] = [np.stack(pair, -2) for pair in zip(made["video"], still, strict=True)]

        def rows(table, i):
            return table[:, None] if i == 0 and sides[0].clean else table

        text_made = [self._modulate(x + "_text", 2, time)[0] for x in KINDS]
        cross_made = [self._modulate(x + "_cross", 4, time)[0] for x in KINDS]
        gate_made = [self._modulate(x + "_gate", 1, time)[0] for x in KINDS]
        for i, side in enumerate(sides):
            into, bias, *_ = self.ends[i]
            x, _, codes, _ = self.latents[i]
            k.prepare(p, k.exact, into.inputs, side.tokens, x, k.ones, k.zeros, codes, wait=i == 0)
        for i, side in enumerate(sides):
            into, bias, *_ = self.ends[i]
            codes = self.latents[i][2]
            k.product(p, k.exact, into, side.tokens, codes, side.stream, PLAIN, bias, wait=i == 0)

        for block in self.blocks:
            tables = [
                rows(t, i) + made[x][0]
                for i, (t, x) in enumerate(zip(block["tables"], KINDS, strict=True))
            ]
            text_tables = [t + m for t, m in zip(block["text_tables"], text_made, strict=True)]
            cross = [t[:4] + m for t, m in zip(block["cross_tables"], cross_made, strict=True)]
            ends = [t[4] + m[0] for t, m in zip(block["cross_tables"], gate_made, strict=True)]
            if sides[0].clean:
                # What passes between the two depends on the noise of the whole video.
                cross[0] = np.stack([cross[0]] * 2, 1)
                ends[0] = np.stack([ends[0]] * 2)

            def gates(kind, vectors, block=block):
                """For both sides: the vector, and it times the bias of the layer's end."""
                ends = (layer["out"][1] for layer in block[kind])
                return [(f(v), f(v * b)) for v, b in zip(vectors, ends, strict=True)]

            def ready(first, tables=tables):
                for i, (side, t) in enumerate(zip(sides, tables, strict=True)):
                    layers.prepare(p, side, f(1 + t[first + 1]), f(t[first]), wait=i == 0)

            ready(0)
            g = gates("self", [t[2] for t in tables])
            layers.add_attention(p, [
                (block["self"][i], s, s.codes, s, s.codes, s.turns, s.turns, *g[i])
                for i, s in enumerate(sides)
            ])  # fmt: skip

            ready(6)
            for s, t in zip(texts, text_tables, strict=True):
                layers.prepare(p, s, f(1 + t[1]), f(t[0]), norm=0, wait=False)
            g = gates("text", [t[8] for t in tables])
            layers.add_attention(p, [
                (block["text"][i], s, s.codes, texts[i], texts[i].codes, None, None, *g[i])
                for i, s in enumerate(sides)
            ])  # fmt: skip

            # Video asks audio, and audio asks what video was before.
            for i, (s, t) in enumerate(zip(sides, cross, strict=True)):
                asks, told = (0, 2) if i == 0 else (2, 0)
                layers.prepare(p, s, f(1 + t[asks]), f(t[asks + 1]), wait=i == 0)
                layers.prepare(p, s, f(1 + t[told]), f(t[told + 1]), s.other, wait=False)
            g = gates("cross", ends)
            layers.add_attention(p, [
                (block["cross"][i], s, s.codes, o, o.other, s.cross, o.cross, *g[i])
                for i, (s, o) in enumerate(zip(sides, sides[::-1], strict=True))
            ])  # fmt: skip

            ready(3)
            g = gates("mlp", [t[5] for t in tables])
            layers.add_mlp(p, [(block["mlp"][i], s, *g[i]) for i, s in enumerate(sides)])
            p.split()

        for i, (side, x) in enumerate(zip(sides, KINDS, strict=True)):
            shift, scale = rows(self.ends[i][4], i) + made[x][1]
            k.prepare(p, k.exact, side.dim, side.tokens, side.stream, f(1 + scale), f(shift),
                      self.latents[i][3], LAYER, EPS, wait=i == 0, others=side.clean)  # fmt: skip
        for i, side in enumerate(sides):
            _, _, out, bias, _ = self.ends[i]
            k.product(p, k.exact, out, side.tokens, self.latents[i][3], self.latents[i][1], PLAIN,
                      bias, wait=i == 0)  # fmt: skip
        return p

    def step(self, i: int, latents):
        """Returns where the latents of video and audio should move in step i."""
        for x, (to, *_) in zip(latents, self.latents, strict=True):
            to.array(np.float32, *x.shape)[:] = x
        self.seconds = self.k.gpu.run(self.programs[i])
        return [
            made.array(np.float32, *x.shape).copy()
            for x, (_, made, *_) in zip(latents, self.latents, strict=True)
        ]
