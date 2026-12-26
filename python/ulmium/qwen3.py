"""Qwen3 as the text encoder of image models: they read what is between its layers.

It always uses 16-bit activations. It is a small part of the work, and rounding them to 8 bits
changes what the image models read by more than 10 percent.
"""

import numpy as np

from .diffusion import HEADS, RMS, STREAM, Checkpoint, Kernels, padded, turns
from .gpu import Program

WIDTH = 128  # elements per head
EPS = 1e-6
THETA = 1e6


class TextEncoder:
    def __init__(self, kernels: Kernels, checkpoint: Checkpoint, layers: int, prefix=""):
        self.k = k = kernels
        self.checkpoint, self.prefix = checkpoint, prefix
        c = checkpoint
        self.layers = []
        for i in range(layers):
            at = f"{prefix}layers.{i}."
            layer = {
                x: k.load(c, f"{at}self_attn.{x}_proj") for x in "qkvo"
            } | {
                x: k.load(c, f"{at}mlp.{x}_proj") for x in ("gate", "up", "down")
            }  # fmt: skip
            for name, tensor in (
                ("norm1", "input_layernorm"),
                ("norm2", "post_attention_layernorm"),
                ("norm_q", "self_attn.q_norm"),
                ("norm_k", "self_attn.k_norm"),
            ):
                layer[name] = k.floats(c.read(f"{at}{tensor}.weight"))
            self.layers.append(layer)
        k.loaded()
        first = self.layers[0]
        self.dim, self.hidden = first["q"].inputs, first["up"].outputs
        self.heads, self.kv_heads = first["q"].outputs // WIDTH, first["k"].outputs // WIDTH

    def __call__(self, ids, count: int, wanted) -> np.ndarray:
        """Returns [len(wanted)][ids][dim], what comes out of the wanted layers (1 is the first).

        Only the first `count` ids are text. The others are padding, which nobody sees.
        """
        room = len(ids)
        k, gpu, p = self.k, self.k.gpu, Program()
        lib, dim, hidden, heads, kv = k.exact, self.dim, self.hidden, self.heads, self.kv_heads
        n = padded(room)
        code = k.code_bytes(lib)
        stream = gpu.memory(n * dim * 4)
        stream.array(np.float32, room, dim)[:] = self.checkpoint.rows(
            self.prefix + "embed_tokens", ids
        )
        places = k.floats(turns(np.arange(room)[:, None], (WIDTH,), THETA))
        sizes = [n * dim * 4] * len(wanted)
        sizes += [heads * n * WIDTH * 2, kv * n * WIDTH * 2, kv * n * WIDTH * 2]
        sizes += [heads * n * WIDTH * code, heads * n * 4, kv * n * WIDTH * code, kv * n * 4]
        memory = [gpu.memory(size) for size in sizes]
        kept = memory[: len(wanted)]
        q, key, v, qc, qs, kc, ks = memory[len(wanted) :]
        codes = k.codes(room, dim, lib)
        mixed = k.codes(room, heads * WIDTH, lib)
        inner = k.codes(room, hidden, lib)
        layout = {"STRIDE": WIDTH, "TOKENS": n}
        for i, layer in enumerate(self.layers[: max(wanted)]):
            k.prepare(p, lib, dim, room, stream, layer["norm1"], k.zeros, codes, RMS, EPS)
            for j, (x, to) in enumerate((("q", q), ("k", key), ("v", v))):
                k.product(p, lib, layer[x], room, codes, to, HEADS, wait=j == 0, **layout)
            k.rotate(p, lib, WIDTH, heads, n, room, q, layer["norm_q"], places, (qc, qs),
                     paired=False, eps=EPS)  # fmt: skip
            k.rotate(p, lib, WIDTH, kv, n, room, key, layer["norm_k"], places, (kc, ks),
                     paired=False, eps=EPS, wait=False)  # fmt: skip
            k.attention(p, lib, WIDTH, heads, room, n, (qc, qs), (kc, ks), v, mixed,
                        heads * WIDTH, share=heads // kv, causal=True, keys=count)  # fmt: skip
            k.product(p, lib, layer["o"], room, mixed, stream, STREAM)
            k.prepare(p, lib, dim, room, stream, layer["norm2"], k.zeros, codes, RMS, EPS)
            k.gated_mlp(p, lib, layer["gate"], layer["up"], room, codes, inner, hidden)
            k.product(p, lib, layer["down"], room, inner, stream, STREAM)
            if i + 1 in wanted:
                k.copy(p, stream, kept[wanted.index(i + 1)], n * dim)
            if i % 4 == 3:
                p.split()
        self.seconds = gpu.run(p)
        out = np.stack([m.array(np.float32, room, dim) for m in kept])
        for m in (stream, places, *memory, *codes, *mixed, *inner):
            m.free()
        return out
