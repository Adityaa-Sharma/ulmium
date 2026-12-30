"""Compares the Metal engine with a plain NumPy implementation on tiny random models."""

import json
import math
import os
import shutil
import sys

import numpy as np
import pytest

from ulmium import engine
from ulmium.engine import FEW, EngineError, Model, _library, inverse_frequencies, scratch_bytes
from ulmium.guess import Draft, Guesser
from ulmium.llm import LLM
from ulmium.ngrams import Ngrams
from ulmium.scheduler import Request, Scheduler

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="needs Metal")

VOCAB, DIM, HIDDEN, LAYERS, HEAD_DIM = 256, 128, 320, 2, 64
GEMMA3_SCALAR = 168  # its attention scores are divided by the root of this
SOFTCAP = 100.0  # of Gemma's logits, which come to 100 without it
CELL = 128  # elements of a head in linear attention
NEAR = 0.01  # how far a product may be from the reference


def bfloat(a):
    bits = np.asarray(a, np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def from_bfloat(a):
    return (a.astype(np.uint32) << 16).view(np.float32)


def to_int8(x, group):
    """Rounds every group of values to 127 steps either side of zero."""
    groups = x.reshape(len(x), -1, group)
    step = np.abs(groups).max(-1, keepdims=True) / 127
    return (np.rint(groups / np.where(step > 0, step, 1)) * step).reshape(x.shape)


def norm(x, weight=1):
    return x / np.sqrt((x**2).mean(-1, keepdims=True) + 1e-6) * weight


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class Checkpoint:
    """Writes a random checkpoint and keeps the dequantized weights."""

    stretch = 1.0  # how much longer YaRN makes queries and keys
    unrounded = frozenset()  # matrices whose input always keeps 16 bits
    swap = False  # whether experts that are a close call go the other way
    images = ()  # the first token and the vectors of every image
    places = None  # [token][3] in time, height and width, if they are not the positions

    def swapped(self, tokens, what="forward"):
        """What comes out if every close call between experts goes the other way, or None if that
        makes little difference. Attention passes that difference on to later tokens."""
        return

    def __init__(
        self,
        path,
        bits,
        qk_norm,
        kind,
        tied,
        group=64,
        heads=4,
        kv_heads=2,
        sharpness=1.0,
        vocab=VOCAB,
        hidden=HIDDEN,
        experts=0,
        chosen=0,
        attention=None,
        gemma=0,
        bias=False,
    ):
        """attention has KV heads, head size, window and whether the keys are also the values
        for each layer. Layers without a window share all of these, and so do the others.

        With experts, hidden is their size. In Gemma, a plain MLP runs beside them. gemma is
        the generation, 3 or 4, or 0 for other models. bias is what Qwen2 adds to queries, keys
        and values.
        """
        self.rng = np.random.default_rng(bits)
        self.qk_norm, self.bits, self.group, self.kind = qk_norm, bits, group, kind
        self.heads, self.kv_heads = heads, kv_heads
        self.experts, self.chosen, self.gemma = experts, chosen, gemma
        self.plain, self.router, self.stack = "mlp.", "mlp.gate", "mlp.switch_mlp."
        self.rotary = 1.0  # how much of a head is rotated
        if gemma:
            self.router, self.stack = "router.proj", "experts.switch_glu."
        self.attention = attention or [(kv_heads, HEAD_DIM, 0, False)] * LAYERS
        self.w, self.raw, self.middle = {}, {}, {}
        self.linear("model.embed_tokens", vocab, DIM, 1.0)
        if not tied:
            self.linear("lm_head", vocab, DIM, 1.0)
        self.vector("model.norm", DIM)
        for i, (keys, head_dim, _, shared) in enumerate(self.attention):
            p = f"model.layers.{i}."
            self.vector(p + "input_layernorm", DIM)
            self.vector(p + "post_attention_layernorm", DIM)
            self.linear(p + "self_attn.q_proj", heads * head_dim, DIM)
            self.linear(p + "self_attn.k_proj", keys * head_dim, DIM)
            if not shared:
                self.linear(p + "self_attn.v_proj", keys * head_dim, DIM)
            self.linear(p + "self_attn.o_proj", DIM, heads * head_dim)
            for name, size in zip("qkv" if bias else "", (heads, keys, keys)):
                self.vector(p + f"self_attn.{name}_proj.bias", size * head_dim, suffix="")
            mlps = []
            if experts:
                # With scores this far apart, a token's last experts get almost no weight.
                # Rounding decides which of them come in, so that must not matter much.
                self.bits = 8 if gemma else bits
                self.linear(p + self.router, experts, DIM, 6 / np.sqrt(DIM))
                self.bits = bits
                mlps.append((p + self.stack, hidden, 1 / np.sqrt(hidden), (experts,)))
            if gemma or not experts:
                mlps.append((p + "mlp.", HIDDEN if experts else hidden, None, ()))
            for mlp, size, gain, count in mlps:
                self.linear(mlp + "gate_proj", size, DIM, count=count)
                self.linear(mlp + "up_proj", size, DIM, count=count)
                self.linear(mlp + "down_proj", DIM, size, gain, count)
            if qk_norm:
                self.vector(p + "self_attn.q_norm", head_dim, sharpness)
                self.vector(p + "self_attn.k_norm", head_dim)
            if gemma:
                self.vector(p + "pre_feedforward_layernorm", DIM)
                self.vector(p + "post_feedforward_layernorm", DIM)
            if gemma and experts:
                self.vector(p + "pre_feedforward_layernorm_2", DIM)
                self.vector(p + "post_feedforward_layernorm_1", DIM)
                self.vector(p + "post_feedforward_layernorm_2", DIM)
                self.vector(p + "router.scale", DIM, np.sqrt(DIM), "")
                self.vector(p + "router.per_expert_scale", experts, suffix="")
            if gemma == 4:  # these two bytes keep what follows from being aligned to four
                self.vector(p + "layer_scalar", 1, 0.8, "")
        self.cfg = {
            "model_type": "qwen3" if qk_norm else "qwen2" if bias else "llama",
            "hidden_size": DIM,
            "intermediate_size": hidden,
            "num_hidden_layers": len(self.attention),
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": HEAD_DIM,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "max_position_embeddings": 1024,
            "tie_word_embeddings": tied,
            "quantization": {"bits": bits, "group_size": group},
        }
        if experts:
            self.cfg |= {
                "model_type": "qwen3_moe",
                "intermediate_size": 3 * hidden,  # for plain layers, which it has none of
                "moe_intermediate_size": hidden,
                "num_experts": experts,
                "num_experts_per_tok": chosen,
                "norm_topk_prob": True,
                "decoder_sparse_step": 1,
                "mlp_only_layers": [],
            }
        if attention:
            self.cfg["layer_types"] = [
                "sliding_attention" if window else "full_attention" for _, _, window, _ in attention
            ]
            for keys, head_dim, window, shared in attention:
                if window:
                    self.cfg |= {"num_key_value_heads": keys, "head_dim": head_dim}
                    self.cfg["sliding_window"] = window
                else:
                    self.cfg |= {"num_global_key_value_heads": keys, "global_head_dim": head_dim}
                    if gemma:
                        self.cfg["attention_k_eq_v"] = shared
        if gemma == 3:
            self.make_gemma3()
        elif gemma:
            self.make_gemma()
        (path / "config.json").write_text(json.dumps(self.cfg))
        self.save(path / "model.safetensors")

    def make_gemma3(self):
        """Its config leaves out a lot, as those of the real models do."""
        text = self.cfg
        quant = text.pop("quantization")
        for name in ("head_dim", "rope_theta", "rms_norm_eps", "layer_types"):
            del text[name]
        for name in ("num_global_key_value_heads", "global_head_dim", "attention_k_eq_v"):
            del text[name]
        text |= {
            "model_type": "gemma3_text",
            "sliding_window_pattern": LAYERS,  # so only the last layer sees all tokens
            "query_pre_attn_scalar": GEMMA3_SCALAR,
            "rope_scaling": {"rope_type": "linear", "factor": 8.0},
        }
        self.nest("gemma3", text, quant)

    def make_gemma(self):
        text, quant = self.cfg, self.cfg.pop("quantization")
        del text["rope_theta"]
        text |= {
            "model_type": "gemma4_text",
            "use_bidirectional_attention": "vision",
            "final_logit_softcapping": SOFTCAP,
            "rope_parameters": {
                "sliding_attention": {"rope_type": "default", "rope_theta": 1e4},
                "full_attention": {
                    "rope_type": "proportional",
                    "rope_theta": 1e6,
                    "partial_rotary_factor": 0.25,
                },
            },
        }
        if self.experts:
            text |= {
                "enable_moe_block": True,
                "intermediate_size": HIDDEN,
                "top_k_experts": text.pop("num_experts_per_tok"),
            }
            routers = [f"language_model.model.layers.{i}.{self.router}" for i in range(LAYERS)]
            quant |= {name: {"bits": 8, "group_size": self.group} for name in routers}
        self.nest("gemma4", text, quant)

    def nest(self, model_type, text, quant):
        """Makes this the text part of a model that also reads images."""
        self.cfg = {"model_type": model_type, "text_config": text, "quantization": quant}
        self.raw = {f"language_model.{name}": a for name, a in self.raw.items()}
        # Tensors of the part for images are not ours to read.
        self.raw["vision_tower.patches.weight"] = ("F32", np.zeros((3, 5), np.float32))

    def small(self, a):
        """Rounds to the checkpoint's float type. Returns stored and float32 values."""
        if self.kind == "BF16":
            stored = bfloat(a)
            return stored, from_bfloat(stored)
        stored = a.astype(np.float16)
        return stored, stored.astype(np.float32)

    def vector(self, name, size, gain=1.0, suffix=".weight"):
        values = gain * self.rng.uniform(0.5, 1.5, size)
        start = float(self.gemma == 3)  # what the checkpoint leaves out of every norm
        stored, value = self.small((values - start).astype(np.float32))
        self.raw[name + suffix] = (self.kind, stored)
        self.w[name] = start + value

    def linear(self, name, out, width, gain=None, count=()):
        """count is (experts,) for a stack of matrices, one per expert."""
        levels = 2**self.bits
        q = self.rng.integers(0, levels, (*count, out, width), dtype=np.uint8)
        spread = (gain or 2.0 / np.sqrt(width)) * self.rng.uniform(
            0.5, 1.5, (*count, out, width // self.group)
        )
        scales, s = self.small((2 * spread / levels).astype(np.float32))
        biases, b = self.small((-spread).astype(np.float32))
        self.middle[name] = b + 8 * s
        packed = q if self.bits == 8 else q[..., ::2] | (q[..., 1::2] << 4)
        self.raw[name + ".weight"] = ("U32", packed.copy().view(np.uint32))
        self.raw[name + ".scales"] = (self.kind, scales)
        self.raw[name + ".biases"] = (self.kind, biases)
        self.w[name] = np.repeat(s, self.group, axis=-1) * q + np.repeat(b, self.group, axis=-1)

    def save(self, path, offset=0):
        """The data starts at this offset from a multiple of 16 bytes."""
        header, data = {}, b""
        for name, (kind, a) in self.raw.items():
            start = len(data)
            data += a.tobytes()
            header[name] = {
                "dtype": kind,
                "shape": list(a.shape),
                "data_offsets": [start, len(data)],
            }
        text = json.dumps(header).encode()
        text += b" " * ((offset - 8 - len(text)) % 16)
        path.write_bytes(len(text).to_bytes(8, "little") + text + data)

    tied = np.False_  # tokens of the last call of route that could have got other experts

    def forward(self, tokens, rounded=None):
        w = self.w
        out = self.hidden(tokens, rounded) @ w.get("lm_head", w["model.embed_tokens"]).T
        return SOFTCAP * np.tanh(out / SOFTCAP) if self.gemma == 4 else out

    def hidden(self, tokens, rounded=None):
        """rounded marks the tokens whose activations the engine rounds to 8 bits."""
        w = self.w

        def linear(x, name, rows=slice(None), expert=...):
            if rounded is not None:
                x = np.where(np.asarray(rounded)[rows, None], to_int8(x, self.group), x)
            return x @ w[name][expert].T

        h = w["model.embed_tokens"][tokens] * (np.sqrt(DIM) if self.gemma else 1)
        for start, vectors in self.images:
            h[start : start + len(vectors)] = vectors
        self.trace = [h]  # what went into every layer, and what came out of the last
        self.settled = [np.ones(len(h), bool)]  # tokens whose experts so far were no close call
        for i in range(len(self.attention)):
            p = f"model.layers.{i}."
            a = self.attend(norm(h, w[p + "input_layernorm"]), i, linear)
            if self.gemma:
                h = self.gemma_mlps(h + norm(a, w[p + "post_attention_layernorm"]), p, linear)
                self.trace.append(h)
                self.settled.append(self.settled[-1] & ~self.tied)
                continue
            h = h + a
            h = h + self.mlps(norm(h, w[p + "post_attention_layernorm"]), p, linear)
            self.trace.append(h)
            self.settled.append(self.settled[-1] & ~self.tied)
        return norm(h, w["model.norm"])

    def attend(self, x, layer, linear):
        w, n, heads, p = self.w, len(x), self.heads, f"model.layers.{layer}.self_attn."
        kv_heads, head_dim, window, shared = self.attention[layer]

        def rope(x):
            half = int(head_dim * self.rotary) // 2
            if self.gemma == 3:
                freq = (1e4 if window else 1e6) ** (-np.arange(half) / half)
                freq /= 1 if window else 8
            elif self.gemma:
                freq = (1e4 if window else 1e6) ** (-np.arange(half) / half)
                freq[half if window else half // 4 :] = 0
            else:
                freq = inverse_frequencies(self.cfg.get("text_config", self.cfg), head_dim)[:half]
            places = np.arange(n)[:, None] if self.places is None else self.places
            angle = places[:, np.arange(half) % places.shape[1]] * freq
            cos, sin = np.cos(angle)[:, None], np.sin(angle)[:, None]
            a, b, rest = np.split(x, [half, 2 * half], axis=-1)
            return np.concatenate([a * cos - b * sin, a * sin + b * cos, rest], -1)

        def project(name):
            return linear(self.read(x, layer, name), p + name) + w.get(p + name + ".bias", 0)

        q = project("q_proj").reshape(n, heads, -1)
        k = project("k_proj").reshape(n, kv_heads, head_dim)
        v = k
        if not shared:
            v = project("v_proj").reshape(n, kv_heads, head_dim)
        if self.gemma == 4:
            v = norm(v)
        q, gate = q[..., :head_dim], q[..., head_dim:]
        if self.qk_norm:
            q, k = norm(q, w[p + "q_norm"]), norm(k, w[p + "k_norm"])
        q, k = rope(q), rope(k)
        k, v = (np.repeat(a, heads // kv_heads, axis=1) for a in (k, v))
        scale = {0: head_dim, 3: GEMMA3_SCALAR, 4: 1}[self.gemma] ** -0.5 * self.stretch**2
        score = np.einsum("ihd,jhd->hij", q, k) * scale
        behind = np.arange(n)[:, None] - np.arange(n)
        ahead = behind < 0
        # The tokens of an image see all of it, but only in layers with a window. transformers
        # says so in create_masks_for_vision_model, while mlx-vlm lets them in all layers.
        for start, vectors in self.images if window or self.gemma == 3 else ():
            ahead[(part := slice(start, start + len(vectors))), part] = False
        hidden = ahead | (behind >= (window or n)) | self.unseen(x, layer, linear)
        score[:, hidden] = -np.inf
        # In gpt-oss, a head's sink has a share of the softmax too, but no value.
        sink = w[p + "sinks"][:, None, None] if p + "sinks" in w else np.full((1, 1, 1), -np.inf)
        top = np.maximum(score.max(-1, keepdims=True), sink)
        score = np.exp(score - top)
        score /= score.sum(-1, keepdims=True) + np.exp(sink - top)
        a = np.einsum("hij,jhd->ihd", score, v)
        if gate.size:
            a = a * sigmoid(gate)
        return linear(a.reshape(n, -1), p + "o_proj") + w.get(p + "o_proj.bias", 0)

    def read(self, x, layer, name):
        """What this matrix of a layer's attention is multiplied by."""
        return x

    def unseen(self, x, layer, linear):
        return False

    def add_inputs(self, h, layer, linear):
        return h

    def gemma_mlps(self, h, layer, linear):
        w = self.w
        out = self.mlp(norm(h, w[layer + "pre_feedforward_layernorm"]), layer, linear)
        if self.experts:
            x = norm(h, w[layer + "pre_feedforward_layernorm_2"])
            router_x = norm(h, w[layer + "router.scale"]) / np.sqrt(DIM)
            mixed = self.mixture(x, router_x, layer, linear)
            out = norm(out, w[layer + "post_feedforward_layernorm_1"])
            out = out + norm(mixed, w[layer + "post_feedforward_layernorm_2"])
        h = h + norm(out, w[layer + "post_feedforward_layernorm"])
        h = self.add_inputs(h, layer, linear)
        return h * w[layer + "layer_scalar"] if self.gemma == 4 else h

    def mlps(self, x, layer, linear):
        return self.mixture(x, x, layer, linear) if self.experts else self.mlp(x, layer, linear)

    def mlp(self, x, layer, linear):
        """linear(x, name, rows, expert) multiplies these rows of the step by a matrix."""
        return self.gated(x, slice(None), layer + self.plain, linear)

    def gated(self, x, rows, prefix, linear, expert=...):
        g = linear(x[rows], prefix + "gate_proj", rows, expert)
        u = linear(x[rows], prefix + "up_proj", rows, expert)
        if self.gemma:  # GELU
            g = g * (1 + np.tanh(np.sqrt(2 / np.pi) * (g + 0.044715 * g**3))) / 2
        else:
            g = g / (1 + np.exp(-g))
        _, inner = self.small(g * u)  # the engine stores 16 bits
        return linear(inner, prefix + "down_proj", rows, expert)

    def mixture(self, x, router_x, layer, linear):
        best, shares = self.route(router_x, layer)
        out = np.zeros_like(x)
        for expert in np.unique(best):
            rows, k = np.nonzero(best == expert)
            y = self.gated(x, rows, layer + self.stack, linear, expert)
            out[rows] += shares[rows, k][:, None] * y
        return out

    def route(self, x, layer):
        """The best experts of every token and how much each counts. Never in 8 bits."""
        _, score = self.small(x @ self.w[layer + self.router].T)  # the engine stores 16 bits
        score = score + self.w.get(layer + self.router + ".bias", 0)
        order = np.argsort(-score, axis=1, kind="stable")
        best = order[:, : self.chosen]
        # With the last one chosen and the next this close, rounding may swap them.
        last, following = np.take_along_axis(score, order[:, self.chosen - 1 :][:, :2], 1).T
        step = 2.0 ** (-7 if self.kind == "BF16" else -10) * np.abs(last)
        self.tied = last - following < 2 * step
        if self.swap:
            best = best.copy()
            best[self.tied, -1] = order[self.tied, self.chosen]
        shares = np.exp(np.take_along_axis(score, best, 1) - score.max(1, keepdims=True))
        shares /= shares.sum(1, keepdims=True)
        if self.gemma:
            shares *= self.w[layer + "router.per_expert_scale"][best]
        return best, shares


class SmallGemma(Checkpoint):
    """Gemma 4 E2B and E4B: every layer also has inputs of its own, which come straight from the
    tokens. The last layers read the KV cache of the last one of their kind before them."""

    def __init__(self, path, attention, shared, wide=1, size=64, heads=4, scale=0.1, kind="F16"):
        self.shared, self.wide, self.size, self.seen = shared, wide, size, {}
        super().__init__(
            path,
            4,
            True,
            kind,
            True,
            64,
            heads,
            2,
            scale,
            hidden=HIDDEN,
            attention=attention,
            gemma=4,
        )

    def make_gemma(self):
        layers = len(self.attention)
        self.sources = list(range(layers))
        own = layers - self.shared
        for i, attention in enumerate(self.attention):
            p = f"model.layers.{i}."
            self.linear(p + "per_layer_input_gate", self.size, DIM)
            self.linear(p + "per_layer_projection", DIM, self.size)
            self.vector(p + "post_per_layer_input_norm", DIM)
            if i < own:
                continue
            self.sources[i] = max(k for k in range(own) if self.attention[k] == attention)
            for name in ("k_proj", "v_proj", "k_norm"):
                self.w[p + "self_attn." + name] = self.w[
                    f"model.layers.{self.sources[i]}.self_attn.{name}"
                ]
                for key in [k for k in self.raw if k.startswith(p + "self_attn." + name)]:
                    del self.raw[key]
            self.linear(p + "mlp.gate_proj", self.wide * HIDDEN, DIM)
            self.linear(p + "mlp.up_proj", self.wide * HIDDEN, DIM)
            self.linear(p + "mlp.down_proj", DIM, self.wide * HIDDEN)
        self.linear("model.embed_tokens_per_layer", VOCAB, layers * self.size, 1.0)
        self.linear("model.per_layer_model_projection", layers * self.size, DIM)
        self.vector("model.per_layer_projection_norm", self.size)
        self.cfg |= {
            "hidden_size_per_layer_input": self.size,
            "vocab_size_per_layer_input": VOCAB,
            "num_kv_shared_layers": self.shared,
            "use_double_wide_mlp": self.wide == 2,
        }
        super().make_gemma()

    def hidden(self, tokens, rounded=None):
        w, shape = self.w, (len(tokens), len(self.attention), self.size)
        h = w["model.embed_tokens"][tokens]
        for start, vectors in self.images:
            h[start : start + len(vectors)] = vectors / np.sqrt(DIM)
        made = h @ w["model.per_layer_model_projection"].T
        own = w["model.embed_tokens_per_layer"][tokens].reshape(shape) * np.sqrt(self.size)
        self.inputs = own + norm(made.reshape(shape), w["model.per_layer_projection_norm"])
        self.inputs /= np.sqrt(2)
        return super().hidden(tokens, rounded)

    def read(self, x, layer, name):
        self.seen[layer] = x
        return self.seen[self.sources[layer]] if name in ("k_proj", "v_proj") else x

    def add_inputs(self, h, layer, linear):
        """The engine never rounds these to 8 bits."""
        gate = h @ self.w[layer + "per_layer_input_gate"].T
        gate = gate * (1 + np.tanh(np.sqrt(2 / np.pi) * (gate + 0.044715 * gate**3))) / 2
        made = gate * self.inputs[:, int(layer.split(".")[2])]
        made = made @ self.w[layer + "per_layer_projection"].T
        return h + norm(made, self.w[layer + "post_per_layer_input_norm"])


class Hybrid(Checkpoint):
    """Qwen3.5 and later models: most layers have linear attention, and the others a gate."""

    sigmoid = False  # whether linear attention has that gate, or SiLU

    def __init__(
        self, path, kind="F16", values=8, keys=4, full=1, heads=2, experts=0, layers=LAYERS
    ):
        """The layer called full has ordinary attention. With experts, every token also goes
        through a shared one."""
        self.rng = np.random.default_rng(0)
        self.qk_norm, self.bits, self.group, self.kind = True, 4, 64, kind
        self.heads, self.values, self.keys, self.rotary = heads, values, keys, 0.25
        self.experts, self.chosen, self.gemma = experts, 8, 0
        self.plain = "mlp.shared_expert." if experts else "mlp."
        self.router, self.stack = "mlp.gate", "mlp.switch_mlp."
        self.attention = [(1, 256, 0, False) if i == full else None for i in range(layers)]
        self.w, self.raw, self.middle = {}, {}, {}
        self.linear("model.embed_tokens", VOCAB, DIM, 1.0)
        self.linear("lm_head", VOCAB, DIM, 1.0)
        self.vector("model.norm", DIM)
        for i in range(layers):
            p = f"model.layers.{i}."
            self.vector(p + "input_layernorm", DIM)
            self.vector(p + "post_attention_layernorm", DIM)
            if i == full:
                self.linear(p + "self_attn.q_proj", 2 * heads * 256, DIM)
                self.linear(p + "self_attn.k_proj", 256, DIM)
                self.linear(p + "self_attn.v_proj", 256, DIM)
                self.linear(p + "self_attn.o_proj", DIM, heads * 256)
                self.vector(p + "self_attn.q_norm", 256)
                self.vector(p + "self_attn.k_norm", 256)
            else:
                self.make_linear_attention(p + "linear_attn.")
            if experts:
                self.bits = 8
                self.linear(p + "mlp.gate", experts, DIM, 6 / np.sqrt(DIM))
                self.linear(p + "mlp.shared_expert_gate", 1, DIM)
                self.bits = 4
            mlps = [(self.plain, 192, ())] + [(self.stack, 64, (experts,))] * (experts > 0)
            for mlp, size, count in mlps:
                self.linear(p + mlp + "gate_proj", size, DIM, count=count)
                self.linear(p + mlp + "up_proj", size, DIM, count=count)
                self.linear(p + mlp + "down_proj", DIM, size, count=count)
        text = {
            "model_type": "qwen3_5_text",
            "hidden_size": DIM,
            "num_hidden_layers": layers,
            "layer_types": ["full_attention" if a else "linear_attention" for a in self.attention],
            "num_attention_heads": heads,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 100000.0,
                "partial_rotary_factor": self.rotary,
            },
            "linear_num_value_heads": values,
            "linear_num_key_heads": keys,
            "linear_value_head_dim": CELL,
            "linear_key_head_dim": CELL,
            "linear_conv_kernel_dim": 4,
            "vocab_size": VOCAB,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 1024,
            "tie_word_embeddings": False,
        }
        quant = {"bits": 4, "group_size": 64}
        if experts:
            text |= {
                "model_type": "qwen3_5_moe_text",
                "num_experts": experts,
                "num_experts_per_tok": self.chosen,
                "moe_intermediate_size": 64,
                "shared_expert_intermediate_size": 192,
            }
            for name in ("gate", "shared_expert_gate"):
                for i in range(layers):
                    name_in_file = f"language_model.model.layers.{i}.mlp.{name}"
                    quant[name_in_file] = {"bits": 8, "group_size": 64}
        else:
            text["intermediate_size"] = 192
        self.nest(text["model_type"].removesuffix("_text"), text, quant)
        (path / "config.json").write_text(json.dumps(self.cfg))
        self.save(path / "model.safetensors")

    def make_linear_attention(self, p):
        inputs = (2 * self.keys + self.values) * CELL
        self.linear(p + "in_proj_qkv", inputs, DIM)
        self.linear(p + "in_proj_z", self.values * CELL, DIM)
        self.linear(p + "in_proj_a", self.values, DIM)
        self.linear(p + "in_proj_b", self.values, DIM)
        self.linear(p + "out_proj", DIM, self.values * CELL)
        self.vector(p + "norm", CELL)
        for name, values in {
            "conv1d.weight": self.rng.normal(size=(inputs, 4, 1)) * 0.6,
            "dt_bias": self.rng.uniform(-7, -1, self.values),
        }.items():
            stored, self.w[p + name] = self.small(values.astype(np.float32))
            self.raw[p + name] = (self.kind, stored)
        speed = np.log(self.rng.uniform(1, 16, self.values)).astype(np.float32)
        self.w[p + "A_log"], self.raw[p + "A_log"] = speed, ("F32", speed)

    def attend(self, x, layer, linear):
        """Linear attention, one token after the other."""
        if self.attention[layer]:
            return super().attend(x, layer, linear)
        w, n, p = self.w, len(x), f"model.layers.{layer}.linear_attn."
        inputs = linear(x, p + "in_proj_qkv")
        padded = np.concatenate([np.zeros((3, inputs.shape[1])), inputs])
        mixed = sum(padded[i : n + i] * w[p + "conv1d.weight"][:, i, 0] for i in range(4))
        mixed = (mixed * sigmoid(mixed)).reshape(n, -1, CELL)
        q, k, v = np.split(mixed, [self.keys, 2 * self.keys], axis=1)
        q, k = (a / np.sqrt((a**2).sum(-1, keepdims=True) + 1e-6) for a in (q, k))
        q, k = (np.repeat(a, self.values // self.keys, axis=1) for a in (q / np.sqrt(CELL), k))
        # The matrices of these two are never read in 8 bits.
        forget = np.log1p(np.exp(x @ w[p + "in_proj_a"].T + w[p + "dt_bias"]))
        fade = np.exp(-np.exp(w[p + "A_log"]) * forget)
        rate = sigmoid(x @ w[p + "in_proj_b"].T)
        state, y = np.zeros((self.values, CELL, CELL)), np.zeros((n, self.values, CELL))
        for t in range(n):
            state *= fade[t][:, None, None]
            wrong = v[t][..., None] - state @ k[t][..., None]
            state += rate[t][:, None, None] * wrong * k[t][:, None]
            y[t] = (state @ q[t][..., None])[..., 0]
        z = linear(x, p + "in_proj_z").reshape(y.shape)
        y = norm(y, w[p + "norm"]) * sigmoid(z) * (1 if self.sigmoid else z)
        return linear(y.reshape(n, -1), p + "out_proj")

    def mlps(self, x, layer, linear):
        out = super().mlps(x, layer, linear)
        if self.experts:
            share = sigmoid(x @ self.w[layer + "mlp.shared_expert_gate"].T)
            out = out + share * self.mlp(x, layer, linear)
        return out


class GptOss(Checkpoint):
    """Experts of tiny floats, biases everywhere, attention sinks, YaRN and a clamped SwiGLU."""

    # The values of the 16 codes of a weight.
    TINY = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)

    def __init__(self, path, bits=8, kind="BF16", heads=8, window=33, sink=1.0, large=1.0):
        """large is how far the experts go beyond the limits of their SwiGLU."""
        self.rng = np.random.default_rng(12)
        self.qk_norm, self.bits, self.group, self.kind = False, bits, 64, kind
        self.heads, self.rotary, self.gemma = heads, 1.0, 0
        self.experts, self.chosen = 32, 4
        self.plain, self.router, self.stack = "mlp.", "mlp.router", "mlp.experts."
        self.attention = [(2, 64, 0 if i % 2 else window, False) for i in range(LAYERS)]
        self.stretch = 0.1 * np.log(32) + 1
        self.w, self.raw, self.middle = {}, {}, {}
        self.linear("model.embed_tokens", VOCAB, DIM, 1.0)
        self.linear("lm_head", VOCAB, DIM, 1.0)
        self.vector("model.norm", DIM)
        for i in range(LAYERS):
            p = f"model.layers.{i}."
            self.vector(p + "input_layernorm", DIM)
            self.vector(p + "post_attention_layernorm", DIM)
            for name, out in [("q", heads * 64), ("k", 128), ("v", 128), ("o", DIM)]:
                width = heads * 64 if name == "o" else DIM
                name = p + f"self_attn.{name}_proj"
                # YaRN makes the scores larger. If attention is too sharp, it blows up rounding.
                self.linear(name, out, width, (0.8 if name[-6] in "qk" else 2) / np.sqrt(width))
                self.bias(name, out, 0.2)
            self.bias(p + "self_attn", heads, sink, ".sinks")
            self.linear(p + "mlp.router", 32, DIM, 6 / np.sqrt(DIM))
            self.bias(p + "mlp.router", 32, 1.0)
            for name, out, width, gain in [
                ("gate", 192, DIM, large),
                ("up", 192, DIM, large),
                ("down", DIM, 192, 0.25),
            ]:
                name = p + f"mlp.experts.{name}_proj"
                self.tiny(name, out, width, gain)
                self.bias(name, (32, out), 0.1 if out == DIM else 0.3)
        self.cfg = {
            "model_type": "gpt_oss",
            "hidden_size": DIM,
            "intermediate_size": 192,
            "num_hidden_layers": LAYERS,
            "layer_types": [
                "full_attention" if i % 2 else "sliding_attention" for i in range(LAYERS)
            ],
            "sliding_window": window,
            "num_attention_heads": heads,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "num_local_experts": 32,
            "num_experts_per_tok": 4,
            "attention_bias": True,
            "swiglu_limit": 7.0,
            "rope_theta": 150000,
            "rope_scaling": {
                "rope_type": "yarn",
                "factor": 32.0,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "original_max_position_embeddings": 4096,
                "truncate": False,
            },
            "vocab_size": VOCAB,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 131072,
            "tie_word_embeddings": False,
        }
        others = [name.removesuffix(".biases") for name in self.raw if name.endswith(".biases")]
        self.cfg["quantization"] = {"group_size": 32, "bits": 4, "mode": "mxfp4"} | {
            name: {"group_size": 64, "bits": bits, "mode": "affine"} for name in others
        }
        (path / "config.json").write_text(json.dumps(self.cfg))
        self.save(path / "model.safetensors")

    def bias(self, name, size, gain, suffix=".bias"):
        values = gain * self.rng.normal(size=size)
        stored, self.w[name + suffix] = self.small(values.astype(np.float32))
        self.raw[name + suffix] = (self.kind, stored)

    def tiny(self, name, out, width, large):
        """A matrix per expert, with a power of two for every 32 weights."""
        codes = self.rng.integers(0, 16, (32, out, width), dtype=np.uint8)
        middle = round(np.log2(large / 3 / np.sqrt(width)))
        power = self.rng.integers(middle - 1, middle + 2, (32, out, width // 32))
        packed = codes[..., ::2] | (codes[..., 1::2] << 4)
        self.raw[name + ".weight"] = ("U32", packed.copy().view(np.uint32))
        self.raw[name + ".scales"] = ("U8", (power + 127).astype(np.uint8))
        self.w[name] = self.TINY[codes] * np.repeat(2.0**power, 32, axis=-1).astype(np.float32)

    def swapped(self, tokens, what="forward"):
        """The last expert of a token often counts for a lot here."""
        self.swap = True
        out = getattr(self, what)(tokens)
        self.swap = False
        return out

    def gated(self, x, rows, prefix, linear, expert=...):
        g, u = (
            linear(x[rows], prefix + name, rows, expert) + self.w[prefix + name + ".bias"][expert]
            for name in ("gate_proj", "up_proj")
        )
        g = np.minimum(g, 7)
        _, inner = self.small((np.clip(u, -7, 7) + 1) * g * sigmoid(np.maximum(1.702 * g, -80)))
        name = prefix + "down_proj"
        return linear(inner, name, rows, expert) + self.w[name + ".bias"][expert]


class Qwen4(Hybrid):
    """Every token has four streams, one layer looks the last tokens up in tables, and full
    attention only reads the groups of tokens that a smaller one picks."""

    STREAMS, LOW, sigmoid = 4, 64, True

    def __init__(self, path, kind="BF16", full=1, looks=1, budget=256, layers=LAYERS):
        self.rng = np.random.default_rng(3)
        self.qk_norm, self.bits, self.group, self.kind = True, 4, 64, kind
        self.heads, self.values, self.keys, self.rotary = 4, 8, 4, 0.25
        self.experts, self.chosen, self.gemma, self.budget = 16, 8, 0, budget
        self.plain, self.router, self.stack = "mlp.shared_expert.", "mlp.gate", "mlp.switch_mlp."
        self.attention = [(1, 256, 0, False) if i == full else None for i in range(layers)]
        self.w, self.raw, self.middle = {}, {}, {}
        self.linear("model.embed_tokens", VOCAB, DIM, 1.0)
        self.linear("lm_head", VOCAB, DIM, 1.0)
        self.make_mixer("model.hyper_connection_mixer.", 0)
        wide = self.STREAMS * DIM
        for i in range(layers):
            p = f"model.layers.{i}."
            self.make_mixer(p + "attn_hyper_connection.", self.STREAMS)
            self.make_mixer(p + "mlp_hyper_connection.", self.STREAMS)
            if i == full:
                p += "self_attn."
                self.linear(p + "q_proj", 2 * self.heads * 256, DIM)
                self.linear(p + "k_proj", 256, DIM)
                self.linear(p + "v_proj", 256, DIM)
                self.linear(p + "o_proj", DIM, self.heads * 256)
                self.vector(p + "q_norm", 256)
                self.vector(p + "k_norm", 256)
                self.linear(p + "indexer.index_qk_proj", 5 * 128, DIM)
                self.vector(p + "indexer.q_layernorm", 128)
                self.vector(p + "indexer.k_layernorm", 128)
            else:
                self.make_linear_attention(p + "linear_attn.")
            p = f"model.layers.{i}.mlp."
            weights = self.rng.normal(size=(self.experts, DIM)) * 3 / np.sqrt(DIM)
            stored, self.w[p + "gate"] = self.small(weights.astype(np.float32))
            self.raw[p + "gate.weight"] = (kind, stored)
            self.linear(p + "shared_expert_gate", 1, DIM)
            for mlp, size, count in [("shared_expert.", 192, ()), ("switch_mlp.", 64, (16,))]:
                self.linear(p + mlp + "gate_proj", size, DIM, count=count)
                self.linear(p + mlp + "up_proj", size, DIM, count=count)
                self.linear(p + mlp + "down_proj", DIM, size, count=count)
        text = {
            "model_type": "qwen4_moe_text",
            "hidden_size": DIM,
            "num_hidden_layers": layers,
            "layer_types": ["full_attention" if a else "linear_attention" for a in self.attention],
            "num_attention_heads": self.heads,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 100000.0,
                "partial_rotary_factor": self.rotary,
            },
            "linear_num_value_heads": self.values,
            "linear_num_key_heads": self.keys,
            "linear_value_head_dim": CELL,
            "linear_key_head_dim": CELL,
            "linear_conv_kernel_dim": 4,
            "num_experts": self.experts,
            "num_experts_per_tok": self.chosen,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 192,
            "output_gate_type": "sigmoid",
            "hc_count": self.STREAMS,
            "hc_lowrank": self.LOW,
            "indexer_budget": budget,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 4,
            "ple_layer_ids": [looks + 1],
            "ple_embed_dim": 256,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "ngram_vocab_size_base": 500,
            "eos_token_id": 7,
            "vocab_size": VOCAB,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 1024,
            "tie_word_embeddings": False,
        }
        self.ngrams, self.looks = Ngrams(text), looks
        p = f"model.layers.{looks}.ple."
        for i, rows in enumerate(self.ngrams.tables):
            self.linear(p + f"ple_embedding.ngram_embedding.{i}", rows, 64)
        self.linear(p + "key_proj", wide, 256)
        self.linear(p + "value_proj", DIM, 256)
        for name in ("query", "key", "conv"):
            self.vector(p + f"norm_{name}", wide)
        stored, self.w[p + "conv1d"] = self.small(self.rng.normal(size=(wide, 4, 1)) * 0.6)
        self.raw[p + "conv1d.weight"] = (kind, stored)
        # Only the text part was converted, so the names have no prefix.
        self.cfg = {"model_type": "qwen4_moe", "text_config": text}
        self.cfg["quantization"] = {"bits": 4, "group_size": 64}
        (path / "config.json").write_text(json.dumps(self.cfg))
        self.save(path / "model.safetensors")

    def make_mixer(self, p, shares):
        wide = self.STREAMS * DIM
        self.vector(p + "hc_norm", wide)
        self.linear(p + "input_mix_weight_down", self.LOW + shares, wide)
        self.linear(p + "input_mix_weight_up", wide, self.LOW)

    def norm_streams(self, h, name):
        return norm(h, self.w[name].reshape(self.STREAMS, DIM))

    def mix(self, h, p):
        """Returns the input of a part of a layer, and how much of its result each stream gets.
        Neither is ever made in 8 bits."""
        x = self.norm_streams(h, p + "hc_norm")
        down = x.reshape(len(x), -1) @ self.w[p + "input_mix_weight_down"].T / self.STREAMS
        low, shares = down[:, : self.LOW], 2 * sigmoid(down[:, self.LOW :])
        up = (low * sigmoid(low)) @ self.w[p + "input_mix_weight_up"].T
        return (sigmoid(up).reshape(x.shape) * x).mean(1), shares[..., None]

    def look_up(self, h, tokens, linear):
        p, w, n = f"model.layers.{self.looks}.ple.", self.w, len(h)
        rows = self.ngrams.rows(tokens)
        found = [w[p + f"ple_embedding.ngram_embedding.{i}"][r] for i, r in enumerate(rows.T)]
        found = np.concatenate(found, -1)
        key = self.norm_streams(linear(found, p + "key_proj").reshape(h.shape), p + "norm_key")
        gate = (key * self.norm_streams(h, p + "norm_query")).sum(-1, keepdims=True) / np.sqrt(DIM)
        gate = np.sign(gate) * np.sqrt(np.maximum(np.abs(gate), 1e-6))
        made = sigmoid(gate) * linear(found, p + "value_proj")[:, None]
        x = self.norm_streams(made, p + "norm_conv").reshape(n, -1)
        padded = np.concatenate([np.zeros((9, x.shape[1])), x])
        mixed = sum(padded[3 * i : n + 3 * i] * w[p + "conv1d"][:, i, 0] for i in range(4))
        return h + made + (mixed * sigmoid(mixed)).reshape(h.shape)

    def unseen(self, x, layer, linear):
        """The tokens that full attention leaves out."""
        p, n = f"model.layers.{layer}.self_attn.indexer.", len(x)
        made = linear(x, p + "index_qk_proj").reshape(n, 5, 128)
        groups = np.arange(n // 4)
        k = made[: n // 4 * 4, 4].reshape(-1, 4, 128).mean(1)
        places = np.arange(n)[:, None] if self.places is None else self.places
        q = self.turn(norm(made[:, :4], self.w[p + "q_layernorm"]), places)
        k = self.turn(norm(k, self.w[p + "k_layernorm"])[:, None], places[groups * 4])[:, 0]
        score = np.maximum(np.einsum("ihd,gd->ihg", q, k), 0).sum(1)
        out = np.zeros((n, n), bool)
        for t in range(n):
            whole = (t + 1) // 4
            order, most = np.argsort(-score[t, :whole], kind="stable"), self.budget // 4
            for g in order[most:]:
                out[t, 4 * g : 4 * g + 4] = True
            if whole > most:
                last, following = score[t, order[most - 1 : most + 1]]
                self.unsure[t] = last - following < 0.005 * last
        return out

    def forward(self, tokens, rounded=None):
        """Has no numbers for tokens where rounding may decide which group is the last to come in.
        Only the last layer picks groups, so the other tokens do not depend on that."""
        self.unsure = np.zeros(len(tokens), bool)
        out = super().forward(tokens, rounded)
        assert self.unsure.mean() < 0.25
        out[self.unsure] = np.nan
        return out

    def turn(self, x, places):
        half = int(256 * self.rotary) // 2
        angle = (
            places[:, np.arange(half) % places.shape[1]]
            * inverse_frequencies(self.cfg["text_config"], 256)[:half]
        )
        cos, sin = np.cos(angle)[:, None], np.sin(angle)[:, None]
        a, b, rest = np.split(x, [half, 2 * half], axis=-1)
        return np.concatenate([a * cos - b * sin, a * sin + b * cos, rest], -1)

    def hidden(self, tokens, rounded=None):
        w = self.w

        def linear(x, name, rows=slice(None), expert=...):
            if rounded is not None:
                x = np.where(np.asarray(rounded)[rows, None], to_int8(x, self.group), x)
            return x @ w[name][expert].T

        h = w["model.embed_tokens"][tokens]
        for start, vectors in self.images:
            h[start : start + len(vectors)] = vectors
        h = np.repeat(h[:, None], self.STREAMS, 1)
        self.unsure = np.zeros(len(h), bool)
        self.trace, self.settled = [h.reshape(len(h), -1)], [np.ones(len(h), bool)]
        for i in range(len(self.attention)):
            p = f"model.layers.{i}."
            if i == self.looks:
                h = self.look_up(h, tokens, linear)
            x, shares = self.mix(h, p + "attn_hyper_connection.")
            h = h + self.attend(x, i, linear)[:, None] * shares
            x, shares = self.mix(h, p + "mlp_hyper_connection.")
            h = h + self.mlps(x, p, linear)[:, None] * shares
            self.trace.append(h.reshape(len(h), -1))
            self.settled.append(self.settled[-1] & ~self.tied)
        return self.mix(h, "model.hyper_connection_mixer.")[0]


QWEN2 = (6, 2, 1.0, VOCAB, HIDDEN, 0, 0, None, 0, True)
CASES = {
    "qwen3-4bit": (4, True, "BF16", True, 64),
    "qwen3-8bit": (8, True, "BF16", True, 64),
    "llama-4bit-f16": (4, False, "F16", False, 64),
    "llama-4bit-group32": (4, False, "BF16", False, 32),
    "qwen2-4bit": (4, False, "F16", True, 64, *QWEN2),
    "qwen2-8bit": (8, False, "BF16", False, 64, *QWEN2),
    # Query heads per KV head: 1, 3, 5 and 6. The last take two threadgroups per KV head.
    "qwen3-4-4-heads": (4, True, "BF16", True, 64, 4, 4),
    "qwen3-6-2-heads": (4, True, "BF16", True, 64, 6, 2),
    "qwen3-10-2-heads": (4, True, "BF16", True, 64, 10, 2),
    "qwen3-12-2-heads": (4, True, "BF16", True, 64, 12, 2),
    # Attention scores that rise far above those of the first KV block. Not in bfloat,
    # which is too coarse for scores this large.
    "qwen3-sharp-f16": (4, True, "F16", True, 64, 4, 2, 8.0),
    # Enough groups for as many simdgroups per tile as in real models.
    "qwen3-wide": (4, True, "BF16", True, 64, 4, 2, 1.0, VOCAB, 1600),
    # Mixtures of 16 experts with 8 per token, of 128 with 8, and of 16 with 4. Steps give
    # some experts several tiles of tokens and others none.
    "mixture-4bit": (4, True, "BF16", False, 64, 4, 2, 1.0, VOCAB, 192, 16, 8),
    "mixture-128-experts": (4, True, "F16", False, 64, 4, 2, 1.0, VOCAB, 128, 128, 8),
    "mixture-8bit": (8, True, "F16", False, 64, 4, 2, 1.0, VOCAB, 192, 16, 4),
}


def two_kinds(attention, gemma=0, heads=4, sharpness=1.0, kind="BF16", mlp=(HIDDEN, 0, 0)):
    """mlp has its hidden size, the experts and how many of them each token uses."""
    return (4, True, kind, True, 64, heads, 2, sharpness, VOCAB, *mlp, attention, gemma)


def rename(path, checkpoint, kind):
    """Gives a model another type."""
    text = checkpoint.cfg["text_config"] | {"model_type": kind + "_text"}
    checkpoint.cfg |= {"model_type": kind, "text_config": text}
    (path / "config.json").write_text(json.dumps(checkpoint.cfg))
    return checkpoint


# Windows shorter than a KV block of 32, of one more, and longer than every prompt, next to
# layers without one. Then Gemma 4, whose heads of 256 and 512 elements take several
# simdgroups. Its scores are not scaled down, so its queries are smaller here. Most are in
# half, as bfloat rounds too coarsely where these random weights nearly cancel out. In Gemma 3,
# both kinds of layers have the same heads.
CASES |= {
    "window-7": two_kinds([(2, 64, 7, False), (2, 64, 0, False)]),
    "window-33": two_kinds([(2, 64, 0, False), (1, 128, 33, False)]),
    "window-32-4-heads": two_kinds([(1, 128, 32, False)] * 2),
    "window-1": two_kinds([(4, 64, 1, False), (2, 128, 0, False)]),
    "window-300": two_kinds([(2, 128, 300, False), (2, 64, 0, False)]),
    "heads-256": two_kinds([(4, 256, 0, False)] * 2),
    "heads-512": two_kinds([(1, 512, 0, False)] * 2),
    "gemma-window-20": two_kinds([(2, 256, 20, False), (1, 512, 0, True)], 4, 4, 0.1, "F16"),
    "gemma-window-33": two_kinds([(4, 256, 33, False), (2, 512, 0, True)], 4, sharpness=0.1),
    "gemma-window-300": two_kinds([(2, 256, 300, False), (2, 512, 0, True)], 4, 4, 0.1, "F16"),
    "gemma-window-40-sharp": two_kinds([(2, 256, 40, False), (2, 512, 0, True)], 4, 8, 0.5, "F16"),
    "gemma-mixture": two_kinds(
        [(2, 256, 20, False), (1, 512, 0, True)], 4, 4, 0.1, "BF16", (128, 16, 8)
    ),
    "gemma-128-experts": two_kinds(
        [(1, 512, 0, True), (2, 256, 40, False)], 4, 4, 0.1, "F16", (64, 128, 8)
    ),
    "gemma-small": lambda path: SmallGemma(
        path, [(1, 256, 20, False), (1, 512, 0, False)] * 2 + [(1, 256, 20, False)], 2, wide=2
    ),
    "gemma-small-bfloat": lambda path: SmallGemma(
        path, [(2, 256, 40, False), (2, 512, 0, False)] * 2, 2, size=256, heads=8, kind="BF16"
    ),
    "gemma-unified": lambda path: rename(
        path, Checkpoint(path, *CASES["gemma-window-20"]), "gemma4_unified"
    ),
    "gpt-oss": GptOss,
    "gpt-oss-f16": lambda path: GptOss(path, 4, "F16", heads=4, window=20, sink=4.0),
    "gpt-oss-clamped": lambda path: GptOss(path, kind="F16", window=300, large=8.0),
    "gemma3-window-20": two_kinds([(2, 256, 20, False), (2, 256, 0, False)], 3, kind="F16"),
    "gemma3-window-33": two_kinds([(4, 256, 33, False), (4, 256, 0, False)], 3),
    "gemma3-window-300": two_kinds([(1, 256, 300, False), (1, 256, 0, False)], 3, 8, 3.0, "F16"),
}


# One, two and three states per key. 32 heads get another kernel for how much they forget.
HYBRIDS = {
    "hybrid": {},
    "hybrid-bfloat": {"kind": "BF16", "full": 0, "heads": 8},
    "hybrid-8-keys": {"keys": 8, "heads": 6},
    "hybrid-24-heads": {"values": 24, "keys": 8},
    "hybrid-32-heads": {"values": 32, "keys": 16},
    "hybrid-mixture": {"experts": 16},
    "qwen4": {},
    "qwen4-looks-first": {"looks": 0, "full": 0, "kind": "F16"},
    # In bfloat, rounding decides too often which group is the last to come in.
    "qwen4-chooses": {"budget": 32, "kind": "F16"},
}


def make(path, case):
    if case.startswith("qwen4"):
        return Qwen4(path, **HYBRIDS[case])
    if case in HYBRIDS:
        return Hybrid(path, **HYBRIDS[case])
    if callable(CASES[case]):
        return CASES[case](path)
    return Checkpoint(path, *CASES[case])


@pytest.fixture(params=["int8", "tensor", "simd"])
def path(request):
    """Runs a test on the neural accelerators, with activations rounded to 8 bits in
    large steps and without, and on the path for older GPUs."""
    return {"tensor": request.param != "simd", "int8": request.param == "int8"}


def rounded(model, n):
    """Which rows of a step with n tokens the engine rounds to 8 bits, if any."""
    return np.full(n, n > 32) if model.uses_int8 else None


@pytest.fixture(params=[*CASES, *HYBRIDS])
def loaded(request, tmp_path, path):
    checkpoint = make(tmp_path, request.param)
    model = Model(tmp_path, max_context=256, max_seqs=8, max_tokens=128, kv_gb=0.05, **path)
    if path["tensor"] and not model.has_accelerators:
        model.close()
        pytest.skip("this GPU or macOS version has no neural accelerators")
    assert model.uses_tensor == path["tensor"], "the neural accelerator kernels did not build"
    fits = (
        checkpoint.bits == 4 and checkpoint.group in (32, 64) and not isinstance(checkpoint, GptOss)
    )
    assert model.uses_int8 == (path["int8"] and fits), "the 8-bit kernels are off"
    yield checkpoint, model
    model.close()


def distance(got, want):
    return np.abs(got - want).max() / np.abs(want).max()


def close(got, want, near=None):
    """near is the reference with 8-bit activations, or with other experts where rounding may
    pick those (see Checkpoint.swapped). With 8 bits, values halfway between two integers
    may round either way, so it cannot be matched closely. But the engine must not be much
    further from the exact reference than it is. test_multiply compares the rounding itself.
    """
    if np.isnan(want).any() or (near is not None and np.isnan(near).any()):
        return  # see Qwen4.forward
    allowed = 0.03 if near is None else 0.03 + 2 * distance(near, want)
    error = distance(got, want)
    assert error < allowed, f"relative error {error:.4f}, allowed {allowed:.4f}"


def matrices(checkpoint):
    """What ulm_multiply calls the matrices of a layer. test_mlp covers the experts."""
    names = {a: f"self_attn.{a}_proj" for a in "qkvo"}
    if checkpoint.attention[0] is None:
        names = {"inputs": "qkv", "head_gate": "z", "fade": "a", "rate": "b"}
        names = {a: f"linear_attn.in_proj_{name}" for a, name in names.items()}
        names["o"] = "linear_attn.out_proj"
    names |= {a: f"{checkpoint.plain}{a}_proj" for a in ("gate", "up", "down")}
    names["router"] = checkpoint.router
    names |= {"input_gate": "per_layer_input_gate", "input_up": "per_layer_projection"}
    return {a: name for a, name in names.items() if f"model.layers.0.{name}" in checkpoint.w}


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 7, 8, 9, 16, 20, 32, 63, 64, 65, 100, 128])
def test_multiply(loaded, n):
    """Every matrix on its own. The input is the same to the last bit, so 8-bit rounding
    must match the reference, which keeps the sum of every group exact like the engine."""
    checkpoint, model = loaded
    rng = np.random.default_rng(n)
    for name, full in matrices(checkpoint).items():
        w = checkpoint.w[f"model.layers.0.{full}"]
        x = rng.normal(size=(n, w.shape[1])) * rng.choice([0.01, 1, 30], (n, w.shape[1]))
        x[0, : min(64, w.shape[1] // 2)] = 0
        stored, x = checkpoint.small(x.astype(np.float32))
        got = run(model, checkpoint.kind, name, stored, len(w))
        want = x @ w.T
        exact = name in ("gate", "up", "router", "fade", "rate")  # see test_mlp for the first two
        exact = exact or name in ("input_gate", "input_up")
        exact = exact or f"model.layers.0.{full}" in checkpoint.unrounded
        rows = None if exact else rounded(model, n)
        if rows is not None and rows.any():
            # The rounding error only meets the part of a weight above the 8th level.
            middle = np.repeat(
                checkpoint.middle[f"model.layers.0.{full}"], checkpoint.group, axis=1
            )
            want = want + ((to_int8(x, checkpoint.group) - x) * rows[:, None]) @ (w - middle).T
        error = np.abs(got - want).max(1) / np.abs(want).max(1)
        assert error.max() < NEAR, f"{name}: relative error {error.max():.4f}"


def run(model, kind, name, x, out):
    y = np.zeros((len(x), out), np.uint16)
    model._check(
        model._lib.ulm_multiply(model._handle, name.encode(), x.tobytes(), len(x), y.ctypes.data)
    )
    return from_bfloat(y) if kind == "BF16" else y.view(np.float16)


@pytest.mark.parametrize("n", [1, 2, 4, 16, 32, 63, 64, 65, 100, 128])
def test_mlp(loaded, n):
    checkpoint, model = loaded
    x = np.random.default_rng(n).normal(size=(n, DIM))
    _, x = checkpoint.small(x.astype(np.float32))
    # Leave out values halfway between two integers, which may round either way.
    groups = x.reshape(n, -1, checkpoint.group)
    codes = groups * 127 / np.abs(groups).max(-1, keepdims=True)
    x[(np.abs(codes % 1 - 0.5) < 1e-4).reshape(x.shape)] = 0
    stored, x = checkpoint.small(x)
    mask = rounded(model, n)

    # The engine rounds with exact sums, which adds back the error's share of the bias.
    def linear(x, name, rows, expert):
        w = checkpoint.w[name][expert].T
        if mask is None or name in checkpoint.unrounded:
            return x @ w
        near = np.where(mask[rows, None], to_int8(x, checkpoint.group), x)
        middle = np.repeat(checkpoint.middle[name][expert], checkpoint.group, axis=-1).T
        return x @ w + (near - x) @ (w - middle)

    wants = {}
    if f"model.layers.0.{checkpoint.plain}up_proj" in checkpoint.w:
        wants["mlp"] = checkpoint.mlp(x, "model.layers.0.", linear)
    if checkpoint.experts:
        wants["experts"] = checkpoint.mixture(x, x, "model.layers.0.", linear)
    for name, want in wants.items():
        got = run(model, checkpoint.kind, name, stored, DIM)
        error = np.abs(got - want).max(1) / np.abs(want).max(1)
        if name == "experts":
            error[checkpoint.tied] = 0  # rounding may pick another one
        assert error.max() < NEAR, f"{name}: relative error {error.max():.4f}"


def table(model, *blocks):
    t = np.zeros((1, model.config.max_blocks), np.int32)
    t[0, : len(blocks)] = blocks
    return t


@pytest.mark.parametrize("chunk", [1, 4, 5, 8, 14, 15, 33, 45, 100])
def test_logits(loaded, chunk):
    """Every way of splitting a prompt into steps gives the reference logits."""
    checkpoint, model = loaded
    tokens = np.random.default_rng(1).integers(0, VOCAB, 100)
    want = checkpoint.forward(tokens)
    masks = [rounded(model, len(tokens[i : i + chunk])) for i in range(0, 100, chunk)]
    near = checkpoint.swapped(tokens)
    if masks[0] is not None:
        near = checkpoint.forward(tokens, np.concatenate(masks))
    blocks = table(model, 5, 2, 9, 0)  # out of order on purpose
    for start in range(0, 100, chunk):
        part = tokens[start : start + chunk]
        pos = np.arange(start, start + len(part))
        slot = model.submit(part, pos, np.zeros(len(part)), blocks, [len(part) - 1], [0], [0])
        out, _ = model.wait(slot, 1)
        got = model.logits(slot, 0)
        close(got, want[pos[-1]], None if near is None else near[pos[-1]])
        assert out[0] == got.argmax()


@pytest.mark.parametrize("n", [3, 40, 60])
def test_any_row_can_be_read(loaded, n):
    """Logits and hidden states of a few tokens in the middle of two texts, in any order, and
    after a step of which nothing is read. The last layers may leave out the other tokens."""
    checkpoint, model = loaded
    texts = np.random.default_rng(n).integers(0, VOCAB, (2, n + 9))
    blocks = np.concatenate([table(model, 5, 2, 9), table(model, 1, 7, 3)])
    states = [(0, -1, 0, 0), (1, -1, 0, 0)] if model.config.states else None
    wants = [(checkpoint.forward(t), checkpoint.hidden(t)) for t in texts]
    nears = [(checkpoint.swapped(t), checkpoint.swapped(t, "hidden")) for t in texts]
    if model.uses_int8:
        mask = np.concatenate([rounded(model, 2 * n), rounded(model, 18)])
        mask = np.concatenate([mask[:n], mask[2 * n : 2 * n + 9]])
        nears = [(checkpoint.forward(t, mask), checkpoint.hidden(t, mask)) for t in texts]
    for start, size, outs, kept in [
        (0, n, [], []),
        (n, 9, [16, 2, 9], [9, 8, 1, 17]),
        (0, n, [n + 1, 0], [2]),
        (n, 9, [], [4]),
        (0, n, [2 * n - 1], []),
    ]:
        pos = np.tile(np.arange(start, start + size), 2)
        seq = np.repeat([0, 1], size)
        zeros = [0] * len(outs)
        slot = model.submit(
            texts[seq, pos], pos, seq, blocks, outs, zeros, zeros, hidden_rows=kept, states=states
        )
        out, _ = model.wait(slot, len(outs))
        for what, rows in enumerate((outs, kept)):
            for i, row in enumerate(rows):
                got = model.logits(slot, i) if what == 0 else model.hidden(slot, len(kept))[i]
                near = nears[seq[row]][what]
                close(
                    got, wants[seq[row]][what][pos[row]], None if near is None else near[pos[row]]
                )
                assert what or out[i] == got.argmax()


GEMMA = [case for case in CASES if case.startswith(("gemma-", "gemma3-"))]


@pytest.mark.parametrize("cuts", [(), (10, 47), (3, 60, 61, 70), (47, 90), (9, 48, 53, 80)])
@pytest.mark.parametrize("case", GEMMA)
def test_images(tmp_path, path, case, cuts):
    """Vectors take the place of tokens, which then also see what follows in their image."""
    checkpoint = make(tmp_path, case)
    model = Model(tmp_path, max_context=256, max_seqs=8, max_tokens=128, kv_gb=0.05, **path)
    assert model.uses_tensor or not path["tensor"] or not model.has_accelerators
    rng = np.random.default_rng(3)
    tokens = rng.integers(0, VOCAB, 100)
    size = np.sqrt((checkpoint.w["model.embed_tokens"] ** 2).mean() * DIM)
    checkpoint.images = [(a, rng.normal(0, size, (n, DIM))) for a, n in [(10, 37), (61, 9)]]
    seen, vectors = np.arange(100), np.zeros((100, DIM))
    for start, image in checkpoint.images:
        seen[start : start + len(image)] = start + len(image) - 1
        vectors[start : start + len(image)] = image
    given = np.array([i for a, image in checkpoint.images for i in range(a, a + len(image))])
    # What the token of an image is called must not matter.
    tokens[given] = 0
    spans = list(zip((0, *cuts), (*cuts, 100)))
    want = checkpoint.forward(tokens)
    masks = [rounded(model, end - start) for start, end in spans]
    near = None if masks[0] is None else checkpoint.forward(tokens, np.concatenate(masks))
    for start, end in spans:
        pos = np.arange(start, end)
        rows = given[(given >= start) & (given < end)]
        images = rows - start, model.stored(vectors[rows]), seen[pos]
        # Another sequence in the same step, which has no images
        n = min(5, 128 - len(pos))
        # The first tokens of images see the most that others do not.
        firsts = [a + i for a, _ in checkpoint.images for i in (0, 3) if start <= a < end]
        read = [*firsts, end - 1]
        slot = model.submit(
            [*tokens[pos], *tokens[:n]], [*pos, *range(n)], [0] * len(pos) + [1] * n,
            np.concatenate([table(model, 5, 2, 9, 0), table(model, 7)]), [i - start for i in read],
            [0] * len(read), [0] * len(read),
            given=(images[0], images[1], [*images[2], *range(n)]),
        )  # fmt: skip
        model.wait(slot, len(read))
        for row, i in enumerate(read):
            close(model.logits(slot, row), want[i], None if near is None else near[i])
    # Text steps after that are what they always were.
    text = rng.integers(0, VOCAB, 40)
    slot = model.submit(text, range(40), [0] * 40, table(model, 3, 4), [39], [0], [0])
    model.wait(slot, 1)
    checkpoint.images = ()
    near = None if masks[0] is None else checkpoint.forward(text, rounded(model, 40))[-1]
    close(model.logits(slot, 0), checkpoint.forward(text)[-1], near)
    model.close()


@pytest.mark.parametrize("cuts", [(), (10, 47), (3, 60, 61, 70), (48, 90)])
@pytest.mark.parametrize("case", [*HYBRIDS, "qwen3-4bit"])
def test_places(tmp_path, path, case, cuts):
    """Tokens of images have places in height and width, and the text after them goes on there."""
    checkpoint = make(tmp_path, case)
    model = Model(tmp_path, max_context=256, max_seqs=8, max_tokens=128, kv_gb=0.05, **path)
    rng = np.random.default_rng(4)
    tokens = rng.integers(0, VOCAB, 100)
    size = np.sqrt((checkpoint.w["model.embed_tokens"] ** 2).mean() * DIM)
    vectors = rng.normal(0, size, (40, DIM))
    checkpoint.images = [(12, vectors)]
    y, x = np.divmod(np.arange(40), 8)
    image = 12 + np.stack([0 * x, y, x], 1)
    after = np.arange(20, 68)[:, None].repeat(3, 1)
    places = np.concatenate([np.arange(12)[:, None].repeat(3, 1), image, after])
    checkpoint.places = places
    spans = list(zip((0, *cuts), (*cuts, 100)))
    want = checkpoint.forward(tokens)
    masks = [rounded(model, end - start) for start, end in spans]
    near = None if masks[0] is None else checkpoint.forward(tokens, np.concatenate(masks))
    checkpoint.places = None
    assert np.nanmax(np.abs(checkpoint.forward(tokens) - want)) > 0.01  # they matter
    checkpoint.images = ()
    text = rng.integers(0, VOCAB, 40)
    alone = checkpoint.forward(text)
    for start, end in spans:
        pos = np.arange(start, end)
        rows = pos[(pos >= 12) & (pos < 52)]
        # Another sequence in the same step, which has no images
        n = min(5, 128 - len(pos))
        slot = model.submit(
            [*tokens[pos], *text[:n]], [*pos, *range(n)], [0] * len(pos) + [1] * n,
            np.concatenate([table(model, 5, 2, 9, 0), table(model, 7)]),
            [len(pos) - 1, len(pos) + n - 1], [0] * 2, [0] * 2,
            given=(rows - start, model.stored(vectors[rows - 12]), None),
            places=[*places[pos], *([i] * 3 for i in range(n))],
            group_places=[*places[pos // 4 * 4], *([i // 4 * 4] * 3 for i in range(n))],
        )  # fmt: skip
        model.wait(slot, 2)
        close(model.logits(slot, 0), want[end - 1], None if near is None else near[end - 1])
        if near is None:
            close(model.logits(slot, 1), alone[n - 1])
    # Places that are the positions change nothing at all.
    out = []
    pos = np.arange(40)[:, None].repeat(3, 1)
    for more in ({}, {"places": pos, "group_places": pos // 4 * 4}):
        slot = model.submit(text, range(40), [0] * 40, table(model, 3, 4), [39], [0], [0], **more)
        model.wait(slot, 1)
        out.append(model.logits(slot, 0).copy())
    np.testing.assert_array_equal(*out)
    model.close()


@pytest.mark.parametrize("name", ["model.vision_tower.a.weight", "vision_tower.a.weight"])
def test_vision_towers_are_left_out(tmp_path, name):
    """Files of Qwen4 have both parts under names that start the same way."""
    make(tmp_path, "qwen4")
    whole = Model(tmp_path, max_context=256, max_seqs=8, max_tokens=128, kv_gb=0.05)
    text = json.dumps({name: {"dtype": "F32", "shape": [64], "data_offsets": [0, 256]}}).encode()
    data = len(text).to_bytes(8, "little") + text + bytes(256)
    (tmp_path / "model-2.safetensors").write_bytes(data)
    model = Model(tmp_path, max_context=256, max_seqs=8, max_tokens=128, kv_gb=0.05)
    out = []
    for m in (whole, model):
        slot = m.submit(range(40), range(40), [0] * 40, table(m, 3, 4), [39], [0], [0])
        m.wait(slot, 1)
        out.append(m.logits(slot, 0).copy())
        m.close()
    np.testing.assert_array_equal(*out)


def test_models_without_places(tmp_path):
    make(tmp_path, "gemma-small")
    model = Model(tmp_path, max_context=256, max_seqs=8, max_tokens=128, kv_gb=0.05)
    with pytest.raises(EngineError, match="no places"):
        model.submit([1], [0], [0], table(model, 0), [0], [0], [0], places=[[0, 0, 0]])
    model.close()


def test_bad_images_are_refused(tmp_path):
    make(tmp_path, "gemma-window-20")
    model = Model(tmp_path, max_context=256, max_seqs=8, max_tokens=128, kv_gb=0.05)
    vectors = model.stored(np.zeros((1, DIM)))

    def step(rows, ends, seq=(0, 0, 0)):
        tables = np.concatenate([table(model, 0), table(model, 1)])
        given = rows, vectors[[0] * len(rows)], ends
        return model.submit([0] * 3, [0, 1, 2], seq, tables, [2], [0], [0], given=given)

    for rows, ends in [([3], [0, 1, 2]), ([-1], [0, 1, 2]), ([0], [0, 0, 2]), ([0], [0, 3, 3]),
                       ([0], [0, 1, 3]), ([0], [2, 1, 2])]:  # fmt: skip
        with pytest.raises(RuntimeError):
            step(rows, ends)
    with pytest.raises(RuntimeError):
        step([0], [1, 1, 2], seq=[0, 1, 1])
    model.wait(step([0], [2, 2, 2]), 1)
    model.close()


@pytest.mark.parametrize("lengths", [(3, 40, 17), (3, 99, 26)], ids=["short", "full"])
def test_sequences_do_not_mix(loaded, lengths):
    checkpoint, model = loaded
    rng = np.random.default_rng(2)
    prompts = [rng.integers(0, VOCAB, n) for n in lengths]
    blocks = [(4, 1), (7, 3, 10, 2), (0, 6)]
    tables = np.concatenate([table(model, *b) for b in blocks])
    ends = np.cumsum([len(p) for p in prompts])
    slot = model.submit(
        np.concatenate(prompts),
        np.concatenate([np.arange(len(p)) for p in prompts]),
        np.repeat(np.arange(3), [len(p) for p in prompts]),
        tables,
        ends - 1,
        [0] * 3,
        [0] * 3,
    )
    model.wait(slot, 3)
    mask = rounded(model, ends[-1])
    for i, prompt in enumerate(prompts):
        part = slice(ends[i] - len(prompt), ends[i])
        near = checkpoint.swapped(prompt)
        if mask is not None:
            near = checkpoint.forward(prompt, mask[part])
        close(
            model.logits(slot, i),
            checkpoint.forward(prompt)[-1],
            None if near is None else near[-1],
        )


def test_sequences_come_and_go(loaded):
    """Sequences start and end while others go on, with one token per step or with many, and
    take over the KV blocks and states of those that have ended."""
    checkpoint, model = loaded
    rng = np.random.default_rng(7)
    prompts = [rng.integers(0, VOCAB, n) for n in (3, 60, 17, 40, 1, 33, 64)]
    masks, got = [[] for _ in prompts], [{} for _ in prompts]
    waiting, places = list(range(len(prompts))), {0: None, 1: None, 2: None}
    tables = np.concatenate([table(model, *b) for b in ((4, 1), (7, 3), (0, 6))])
    states = [5, 0, 3]
    while waiting or any(i is not None for i in places.values()):
        parts, most = [], rng.choice([1, 1, 3, 40])
        for place, i in places.items():
            if i is None and waiting:
                i = places[place] = waiting.pop(0)
            if i is not None and rng.random() < 0.8:
                start = len(masks[i])
                pos = np.arange(start, min(start + rng.integers(1, most + 1), len(prompts[i])))
                parts.append((place, i, pos))
        if not parts:
            continue
        counts = [len(pos) for _, _, pos in parts]
        rows = np.cumsum(counts) - 1
        slot = model.submit(
            np.concatenate([prompts[i][pos] for _, i, pos in parts]),
            np.concatenate([pos for _, _, pos in parts]),
            np.repeat(np.arange(len(parts)), counts),
            tables[[place for place, _, _ in parts]],
            rows,
            [0] * len(parts),
            [0] * len(parts),
            states=[(states[place], -1, 0, 0) for place, _, _ in parts],
        )
        model.wait(slot, len(parts))
        for k, (place, i, pos) in enumerate(parts):
            masks[i] += [model.uses_int8 and rows[-1] >= 32] * len(pos)
            got[i][pos[-1]] = model.logits(slot, k)
            if pos[-1] == len(prompts[i]) - 1:
                places[place] = None
    for prompt, mask, logits in zip(prompts, masks, got):
        want = checkpoint.forward(prompt)
        near = checkpoint.swapped(prompt)
        if any(mask):
            near = checkpoint.forward(prompt, np.array(mask))
        for i, row in logits.items():
            close(row, want[i], None if near is None else near[i])


@pytest.mark.parametrize("count", [4, 5, 9])
def test_long_sequences_take_turns(tmp_path, count):
    """With many long sequences, attention for their next tokens goes in several parts."""
    checkpoint = Checkpoint(tmp_path, *CASES["qwen3-12-2-heads"])
    model = Model(tmp_path, max_context=1024, max_seqs=9, max_tokens=128, kv_gb=0.1, int8=False)
    rng = np.random.default_rng(10)
    texts = [rng.integers(0, VOCAB, 550 + i) for i in range(count)]
    tables = np.concatenate([table(model, *range(i * 18, i * 18 + 18)) for i in range(count)])
    for i, text in enumerate(texts):
        for start in range(0, len(text) - 1, 128):
            pos = np.arange(start, min(start + 128, len(text) - 1))
            model.wait(model.submit(text[pos], pos, 0 * pos, tables[i : i + 1], [], [], []), 0)
    rows = np.arange(count)
    last = [len(text) - 1 for text in texts]
    slot = model.submit([t[-1] for t in texts], last, rows, tables, rows, 0 * rows, 0 * rows)
    model.wait(slot, count)
    for i, text in enumerate(texts):
        close(model.logits(slot, i), checkpoint.forward(text)[-1])
    model.close()


@pytest.mark.parametrize("window", [None, 20])
@pytest.mark.parametrize("nested", [False, True], ids=["mistral", "mistral3"])
def test_mistral(tmp_path, nested, window):
    """The first ones have a window in every layer, and later ones a part for images."""
    attention = [(2, HEAD_DIM, window or 0, False)] * LAYERS
    checkpoint = Checkpoint(tmp_path, 4, False, "BF16", False, attention=attention)
    text = checkpoint.cfg
    for name in ("layer_types", "sliding_window", "num_global_key_value_heads", "global_head_dim"):
        text.pop(name, None)
    text |= {"model_type": "mistral", "num_key_value_heads": 2, "sliding_window": window}
    if nested:
        checkpoint.nest("mistral3", text, text.pop("quantization"))
        checkpoint.save(tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text(json.dumps(checkpoint.cfg))
    model = Model(tmp_path, max_context=128, max_seqs=1, kv_gb=0.01, int8=False)
    tokens = np.random.default_rng(1).integers(0, VOCAB, 100)
    rows = np.arange(100)
    slot = model.submit(tokens, rows, 0 * rows, table(model, 2, 0, 3, 1), [99], [0], [0])
    model.wait(slot, 1)
    close(model.logits(slot, 0), checkpoint.forward(tokens)[-1])
    model.close()


@pytest.mark.parametrize("value", [0.0, 1e-38, np.inf, np.nan])
def test_int8_extremes(tmp_path, value):
    """Rounding neither divides by zero nor hides a value that is not finite."""
    checkpoint = Checkpoint(tmp_path, 4, True, "BF16", True)
    name = "model.layers.1.input_layernorm.weight"
    weight = checkpoint.w[name[:-7]].copy()
    weight[:64] = value
    checkpoint.raw[name] = ("BF16", bfloat(weight))
    checkpoint.w[name[:-7]] = weight
    checkpoint.save(tmp_path / "model.safetensors")
    model = Model(tmp_path, max_context=64, max_seqs=8, max_tokens=64, kv_gb=0.05)
    if not model.has_accelerators:
        model.close()
        pytest.skip("this GPU or macOS version has no neural accelerators")
    tokens = np.random.default_rng(5).integers(0, VOCAB, 64)
    slot = model.submit(tokens, np.arange(64), np.zeros(64), table(model, 0, 1), [63], [0], [0])
    model.wait(slot, 1)
    got = model.logits(slot, 0)
    if np.isfinite(value):
        near = checkpoint.forward(tokens, rounded(model, 64))[-1]
        close(got, checkpoint.forward(tokens)[-1], near)
    else:
        assert not np.isfinite(got).any()
    model.close()


@pytest.mark.parametrize("offset", [1, 4])
@pytest.mark.parametrize("case", ["qwen3-4bit", "mixture-4bit", "hybrid-mixture", "qwen4"])
def test_unaligned_file(tmp_path, case, offset):
    """The GPU can read tensors in place from a multiple of 4 bytes, but not from others."""
    checkpoint = make(tmp_path, case)
    checkpoint.save(tmp_path / "model.safetensors", offset)
    model = Model(tmp_path, max_context=256, max_seqs=8, max_tokens=128, kv_gb=0.05)
    check_steps(checkpoint, model, (1, 45, 100))
    model.close()


@pytest.mark.parametrize(
    "case", ["qwen3-sharp-f16", "gemma-window-40-sharp", "gemma-small", "hybrid", "qwen4"]
)
def test_unused_rows_decide_nothing(tmp_path, case):
    """The prompt kernel's tiles have 16 rows. Those past the last token hold what an earlier
    step left, and the same step must give the same bits whatever that is."""
    make(tmp_path, case)
    model = Model(tmp_path, max_context=256, max_seqs=8, max_tokens=128, kv_gb=0.05)

    def step(n, seed):
        tokens, rows = np.random.default_rng(seed).integers(0, VOCAB, n), np.arange(n)
        slot = model.submit(tokens, rows, 0 * rows, table(model, *range(4)), [], [], [], rows)
        model.wait(slot, 0)
        return model.hidden(slot, n).tobytes()

    for n in (41, 59, 75, 85, 106, 120):
        results = set()
        for seed in range(20):
            step(128, seed)
            results.add(step(n, 100))
        assert len(results) == 1, f"{len(results)} different results for {n} tokens"
    model.close()


def test_little_memory(tmp_path, monkeypatch, capfd):
    """A model that nearly fills the GPU's memory loads with less, and says so."""
    checkpoint = Checkpoint(tmp_path, *CASES["qwen3-4bit"])
    options = {"max_context": 1024, "max_seqs": 8, "max_tokens": 64}
    big = Model(tmp_path, **options)
    assert big.max_context == 1024 and not capfd.readouterr().err
    c, block = big.config, 4 * LAYERS * 2 * HEAD_DIM * 32
    needed = scratch_bytes(c) + (tmp_path / "model.safetensors").stat().st_size
    big.close()

    def load(kv_blocks, **more):
        library = _library()
        budget = math.ceil((needed + kv_blocks * block) / 0.9) + 2
        monkeypatch.setattr(library, "ulm_memory_budget", lambda: budget)
        monkeypatch.setattr("ulmium.engine._library", lambda: library)
        return Model(tmp_path, **options | more)

    model = load(10.5)
    assert model.max_context == 320 and not model.uses_int8
    error = capfd.readouterr().err
    assert "memory for 320 tokens of context, not 1024" in error
    assert "using the 16-bit ones" in error
    check_steps(checkpoint, model, (45, 100))
    model.close()
    with pytest.raises(EngineError, match="too large"):
        load(5)


def test_narrow_keys(tmp_path, monkeypatch):
    """Keys and values of 32 numbers per token do not fit the 8-bit product. They share
    their input with the queries, which would."""
    monkeypatch.setattr(sys.modules[__name__], "HEAD_DIM", 32)
    checkpoint = Checkpoint(tmp_path, 4, True, "BF16", True, kv_heads=1)
    model = Model(tmp_path, max_context=64, max_seqs=8, max_tokens=64, kv_gb=0.05)
    tokens = np.random.default_rng(6).integers(0, VOCAB, 64)
    slot = model.submit(tokens, np.arange(64), np.zeros(64), table(model, 0, 1), [63], [0], [0])
    model.wait(slot, 1)
    close(model.logits(slot, 0), checkpoint.forward(tokens)[-1])
    model.close()


def unit(v):
    return v / np.linalg.norm(v)


def record_rounding(model, monkeypatch):
    """Returns a dict that fills with the rounded rows of every sequence, by its tokens."""
    submit, running, seen = model.submit, {}, {}

    def spy(tokens, pos, seq, tables, *rest, **options):
        mask = rounded(model, len(tokens))
        for i, (token, at, s) in enumerate(zip(tokens, pos, seq)):
            first = int(tables[int(s)][0])
            if at == 0:
                running[first] = ([], [])
            running[first][0].append(int(token))
            running[first][1].append(mask is not None and mask[i])
            seen[tuple(running[first][0])] = list(running[first][1])
        return submit(tokens, pos, seq, tables, *rest, **options)

    monkeypatch.setattr(model, "submit", spy)
    return seen


def test_growing_cache(loaded):
    """The KV cache grows between steps that are still running, twice, and keeps its contents."""
    _, model = loaded
    rng, outputs = np.random.default_rng(6), []
    prompts = [rng.integers(0, VOCAB, n).tolist() for n in (5, 33, 90)]
    for grows in (False, True):
        scheduler = Scheduler(model)
        requests = [Request(p, 12) for p in prompts]
        for r in requests:
            scheduler.add(r)
        steps = 0
        while scheduler.busy:
            scheduler.step()
            steps += 1
            if grows and steps in (2, 6):
                model.grow(2 * model.config.blocks)
                scheduler.pool.grow(model.config.blocks)
        outputs.append([r.output for r in requests])
        # The new blocks are the first to be used, by texts that nothing knows yet.
        if grows:
            last = Request([1, *prompts[2]], 5)
            scheduler.add(last)
            scheduler.step()
            assert last.blocks[0] >= model.config.blocks // 2
            while scheduler.busy:
                scheduler.step()
    assert outputs[0] == outputs[1]
    with pytest.raises(EngineError):
        model.grow(model.config.blocks)


@pytest.mark.parametrize("n", [1, 9, 128, 200])
def test_hidden_states(loaded, n):
    """What comes out of every layer, for texts of one step and of two."""
    checkpoint, model = loaded
    llm = LLM.__new__(LLM)  # without a tokenizer
    llm.model, llm.scheduler = model, Scheduler(model)
    tokens = np.random.default_rng(n).integers(0, VOCAB, n)
    if model.config.states:
        with pytest.raises(ValueError):
            llm.hidden_states(tokens.tolist())
        return
    got, near = llm.hidden_states(tokens.tolist()), [None] * (model.config.layers + 1)
    if checkpoint.swapped(tokens, "hidden") is not None:
        near = checkpoint.trace
    if model.uses_int8:
        checkpoint.hidden(tokens, np.arange(n) // 128 * 128 + 32 < n)  # steps of 33 or more
        near = checkpoint.trace
    checkpoint.hidden(tokens)
    assert got.shape == (model.config.layers + 1, n, DIM)
    for i, (want, rows) in enumerate(zip(checkpoint.trace, checkpoint.settled)):
        if rows.any():
            close(got[i][rows], want[rows], None if near[i] is None else near[i][rows])
    # Nothing is left behind for the next request.
    assert llm.scheduler.pool.free == model.config.blocks
    request = Request(tokens.tolist(), 1)
    llm.run([request])
    assert len(request.output) == 1


def test_embeddings(loaded, monkeypatch):
    """Texts that share steps, or need several, and one that also generates."""
    checkpoint, model = loaded
    seen = record_rounding(model, monkeypatch)
    rng = np.random.default_rng(4)
    prompts = [rng.integers(0, VOCAB, n).tolist() for n in (*range(1, 41), 100, 256)]
    requests = [Request(p, embed=DIM) for p in prompts]
    chat = Request(prompts[20], 5)
    scheduler = Scheduler(model)
    for r in [*requests[:20], chat, *requests[20:]]:
        scheduler.add(r)
    while scheduler.busy:
        scheduler.step()
    for r in requests:
        prompt = np.array(r.prompt)
        near = checkpoint.swapped(prompt, "hidden")
        near = None if near is None else unit(near[-1])
        if model.uses_int8:
            near = unit(checkpoint.hidden(prompt, seen[tuple(r.prompt)])[-1])
        close(r.vector, unit(checkpoint.hidden(prompt)[-1]), near)
    alone = Request(prompts[20], 5)
    scheduler.add(alone)
    while scheduler.busy:
        scheduler.step()
    if model.uses_int8:
        # Which tokens share a step decides which are rounded, so the outputs may differ.
        # But every token must be a best one, as far as rounding lets the engine tell.
        tokens = np.array(chat.prompt + chat.output)
        mask = np.zeros(len(tokens), bool)
        mask[: len(chat.prompt)] = seen[tuple(chat.prompt)]
        want, near = checkpoint.forward(tokens), checkpoint.forward(tokens, mask)
        for i, token in enumerate(chat.output, len(chat.prompt) - 1):
            off = (0.03 + 2 * distance(near[i], want[i])) * np.abs(want[i]).max()
            assert want[i][token] > want[i].max() - 2 * off
    else:
        assert chat.output == alone.output
    assert scheduler.pool.free == model.config.blocks


def test_width_of_gpt_oss(tmp_path, path, monkeypatch):
    """gpt-oss-20b has 45 groups of weights in a row, and so many heads. Few widths are odd."""
    monkeypatch.setitem(globals(), "DIM", 2880)
    checkpoint = GptOss(tmp_path, kind="F16", heads=64)
    model = Model(tmp_path, max_context=64, max_seqs=8, max_tokens=64, kv_gb=0.05, **path)
    tokens = np.random.default_rng(3).integers(0, VOCAB, 50)
    want, near = checkpoint.forward(tokens), checkpoint.swapped(tokens)
    blocks, start = table(model, 0, 1), 0
    for n in (40, 1, 5, 4):  # every kind of step
        pos = np.arange(start, start + n)
        slot = model.submit(tokens[pos], pos, np.zeros(n), blocks, [n - 1], [0], [0])
        model.wait(slot, 1)
        start += n
        close(model.logits(slot, 0), want[start - 1], near[start - 1])
    model.close()


def test_odd_vocabulary_can_only_embed(tmp_path, path):
    """Qwen3-Embedding has 151669 tokens, which the output kernels cannot handle."""
    checkpoint = Checkpoint(tmp_path, 4, True, "BF16", True, vocab=VOCAB + 5)
    model = Model(tmp_path, max_context=64, max_seqs=8, max_tokens=64, kv_gb=0.05, **path)
    prompt = [VOCAB + 4, 3, 7]
    scheduler = Scheduler(model)
    with pytest.raises(ValueError, match="only makes embeddings"):
        scheduler.add(Request(prompt))
    with pytest.raises(RuntimeError, match="cannot generate"):
        model.submit([3], [0], [0], table(model, 0), [0], [0], [0])
    r = Request(prompt, embed=16)
    scheduler.add(r)
    while scheduler.busy:
        scheduler.step()
    close(r.vector, unit(checkpoint.hidden(np.array(prompt))[-1][:16]))
    model.close()


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("tied", [True, False])
def test_scores(tmp_path, path, tied, bits):
    """P(yes) against no, for texts with a common start and an odd vocabulary."""
    checkpoint = Checkpoint(tmp_path, bits, True, "BF16", tied, vocab=VOCAB + 5)
    yes, no = VOCAB + 4, 9
    options = {"max_context": 256, "max_seqs": 8, "max_tokens": 128, "kv_gb": 0.05}
    model = Model(tmp_path, answers=(yes, no), **options, **path)
    rng = np.random.default_rng(5)
    start = rng.integers(0, VOCAB, 70).tolist()
    prompts = [start + rng.integers(0, VOCAB, n).tolist() for n in (1, 5, 40, 100, 186)]
    requests = [Request(p, rank=True) for p in prompts]
    scheduler = Scheduler(model)
    for r in requests:
        scheduler.add(r)
    while scheduler.busy:
        scheduler.step()
    w = checkpoint.w.get("lm_head", checkpoint.w["model.embed_tokens"])
    np.testing.assert_allclose(model.verdict, w[yes] - w[no], atol=1e-6)
    for r in requests:
        hidden = checkpoint.hidden(np.array(r.prompt))[-1]
        got = np.log(r.score / (1 - r.score))
        off = 0.1 if model.uses_int8 else 0.03
        assert abs(got - hidden @ (w[yes] - w[no])) < off * np.linalg.norm(hidden) * np.linalg.norm(
            model.verdict
        )
    model.close()


def test_scheduler_matches_single_step_runs(loaded):
    _, model = loaded
    rng = np.random.default_rng(3)
    prompts = [rng.integers(0, VOCAB, n).tolist() for n in (5, 60, 33)]

    def run(in_flight):
        scheduler = Scheduler(model, in_flight)
        requests = [Request(p, 20) for p in prompts]
        for r in requests:
            scheduler.add(r)
        while scheduler.busy:
            scheduler.step()
        return [r.output for r in requests]

    assert run(1) == run(2) == run(3)


class Picky:
    """Stands in for a guide. It refuses every third token, others each time."""

    done = False

    def __init__(self):
        self.taken = 0

    def allows(self, token):
        return (token + self.taken) % 3 > 0

    def mask(self):
        return self.allows(np.arange(VOCAB))

    def take(self, token):
        assert self.allows(token)
        self.taken += 1


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_refused_tokens_are_taken_back(loaded, temperature):
    """What was already computed for them must leave no trace, next to a request without a guide."""
    _, model = loaded
    rng = np.random.default_rng(3)
    prompts = [rng.integers(0, VOCAB, n).tolist() for n in (5, 60, 33)]

    def run(in_flight):
        scheduler = Scheduler(model, in_flight)
        requests = [Request(p, 60, temperature=temperature, seed=7) for p in prompts]
        for r in requests[:2]:
            r.guide = Picky()
        for r in requests:
            scheduler.add(r)
        while scheduler.busy:
            scheduler.step()
        return [r.output for r in requests]

    want = run(1)
    assert [len(w) for w in want] == [60] * 3
    assert run(2) == want


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_guesses_change_nothing(loaded, tmp_path, path, temperature):
    """The draft is the same model, so nearly all of its guesses are right. Those from the text
    are mostly wrong here."""
    _, model = loaded
    if model.config.states:
        pytest.skip("test_guesses_change_no_state does this without a draft model")
    draft = Model(tmp_path, max_context=256, max_seqs=1, max_tokens=128, **path)
    prompts = [np.random.default_rng(4).integers(0, VOCAB, n).tolist() for n in (5, 100)]

    def run(guesser):
        scheduler = Scheduler(model, guesser=guesser)
        requests = [Request(p, 60, temperature=temperature, seed=7) for p in prompts]
        for r in requests:
            scheduler.add(r)
            while scheduler.busy:
                scheduler.step()
        return [r.output for r in requests], scheduler

    try:
        want = run(None)[0]
        guesser = Guesser(Draft(draft))
        guesser.repeats.guess = lambda *_: []
        got, scheduler = run(guesser)
        assert got == want and scheduler.accepted > 0.8 * scheduler.guessed > 0
        got, scheduler = run(Guesser(Draft(draft), 5))
        assert got == want and scheduler.accepted > 0
        got, scheduler = run(Guesser(Draft(draft), 7))  # rounds differently, so answers may differ
        assert [len(g) for g in got] == [len(w) for w in want] and scheduler.accepted > 0
    finally:
        draft.close()


@pytest.mark.parametrize(
    "case",
    [
        *("qwen3-4bit", "qwen3-8bit", "llama-4bit-f16", "qwen3-wide", "hybrid", "hybrid-24-heads"),
        *("mixture-4bit", "mixture-128-experts", "mixture-8bit", "hybrid-mixture", "gemma-mixture"),
        *("qwen4", "qwen4-chooses", "gpt-oss", "gemma-small", "gemma-small-bfloat"),
    ],
)
def test_small_steps_round_the_same(tmp_path, path, case):
    """Up to 6 tokens of a sequence in a step give the same numbers as one at a time, or 8 if
    its config is exact, and so do those of 2 or 3 sequences. Else guesses could change an
    answer. More sequences may take a faster way, which rounds differently."""
    make(tmp_path, case)
    model = Model(tmp_path, max_context=128, max_seqs=8, max_tokens=128, kv_gb=0.05, **path)
    tokens = np.random.default_rng(5).integers(0, VOCAB, (4, 41))

    def step(owns, size, at):
        """The next tokens of some sequences, each with a state and blocks of its own."""
        n = len(owns) * size
        slot = model.submit(
            np.concatenate([tokens[own % 4, at : at + size] for own in owns]),
            np.tile(np.arange(at, at + size), len(owns)),
            np.repeat(np.arange(len(owns)), size),
            np.concatenate([table(model, 2 * own, 2 * own + 1) for own in owns]),
            range(max(0, n - 8), n),
            [0] * min(n, 8),
            [0] * min(n, 8),
            states=[(own, -1, 0, 0) for own in owns] if model.config.states else None,
        )
        model.wait(slot, min(n, 8))
        return [model.logits(slot, row).copy() for row in range(min(n, 8))]

    for size in range(1, 9 if model.config.exact else 7):
        for own in range(8):
            step([own], 17, 0)
        want = [[step([own], 1, at)[0] for at in range(17, 41)] for own in range(4)]
        for at in range(17, 41 - size + 1, size):  # one sequence
            for i, got in enumerate(step([4], size, at)):
                assert np.array_equal(got, want[0][at - 17 + i]), f"{size} tokens, at {at + i}"
        step([4], 17, 0)
        for at in range(17, 41 if size < 4 else 17):  # several
            for own, got in enumerate(step(range(4, 4 + size), 1, at)):
                assert np.array_equal(got, want[own][at - 17]), f"{size} sequences, at {at}"
    model.close()


@pytest.mark.parametrize("temperature", [0.0, 1.0])
@pytest.mark.parametrize("case", HYBRIDS)
def test_guesses_change_no_state(tmp_path, path, case, temperature):
    """Every third guess is wrong."""
    make(tmp_path, case)
    model = Model(tmp_path, max_context=256, max_seqs=8, max_tokens=128, kv_gb=0.05, **path)
    prompts = [np.random.default_rng(4).integers(0, VOCAB, n).tolist() for n in (5, 100)]

    class Known:
        ahead, made = 0, 0

        def guess(self, request, seeds, most):
            answer = next(w for p, w in zip(prompts, want) if p == request.prompt)
            at = len(request.output)
            guesses = answer[at : at + min(most, 3)]
            for i in range(len(guesses)):
                self.made += 1
                guesses[i] = (guesses[i] + (self.made % 3 == 0)) % VOCAB
            return guesses

    def run(guesser):
        scheduler = Scheduler(model, guesser=guesser)
        requests = [Request(p, 60, temperature=temperature, seed=7) for p in prompts]
        for r in requests:
            scheduler.add(r)
            while scheduler.busy:
                scheduler.step()
        return [r.output for r in requests], scheduler

    want = run(None)[0]
    got, scheduler = run(Known())
    assert got == want and 0.3 * scheduler.guessed < scheduler.accepted < scheduler.guessed
    model.close()


def test_gpu_sampling_follows_the_softmax(loaded):
    _, model = loaded
    counts = np.zeros(VOCAB)
    rounds, temperature = 500, 4.0
    for i in range(rounds):
        slot = model.submit(
            [3], [0], [0], table(model, 0), [0] * 8, [temperature] * 8, range(i * 8, i * 8 + 8)
        )
        out, _ = model.wait(slot, 8)
        np.add.at(counts, out, 1)
        logits = model.logits(slot, 0) / temperature
    p = np.exp(logits - logits.max())
    p /= p.sum()
    total = rounds * 8
    assert np.all(np.abs(counts / total - p) < 5 * np.sqrt(p * (1 - p) / total) + 2 / total)


def test_gpu_sampling_noise_is_finite(loaded):
    """These seeds give one token the largest random number there is.

    Rounded to 1, it would make the noise infinite and that token would always win.
    """
    _, model = loaded
    seeds = [41295, 79618, 114227, 131032, 184542, 212073, 440000, 466968]
    temperature = 1e-4
    slot = model.submit([3], [0], [0], table(model, 0), [0] * 8, [temperature] * 8, seeds)
    out, _ = model.wait(slot, 8)
    logits = model.logits(slot, 0)
    assert np.all(logits[out] >= logits.max() - 20 * temperature)


def test_bad_step_is_refused(loaded):
    _, model = loaded
    for tokens, pos, blocks in [([VOCAB], [0], [0]), ([0], [100000], [0]), ([0], [0], [10**6])]:
        with pytest.raises(RuntimeError):
            model.submit(tokens, pos, [0], table(model, *blocks), [0], [0], [0])
    with pytest.raises(RuntimeError):
        model.submit([0], [0], [0], table(model, 0), [], [], [], hidden_rows=[1])


def test_bad_states_are_refused(tmp_path):
    make(tmp_path, "hybrid")
    model = Model(tmp_path, max_context=256, max_seqs=3, max_tokens=128, kv_gb=0.05)
    assert model.config.states >= 3
    two = np.concatenate([table(model, 0), table(model, 1)])
    good = [[1, 2, 3], [0, 1, 0], [0, 0, 1], two, [], [], []]
    model.wait(model.submit(*good, states=[(2, -1, 0, 0), (0, 1, 0, 0)]), 0)
    for own in (100, -1, 1):
        with pytest.raises(RuntimeError, match="needs a state of its own"):
            model.submit(*good, states=[(1, -1, 0, 0), (own, -1, 0, 0)])
    for keep_in in (100, -1, 0, 1):
        with pytest.raises(RuntimeError, match="cannot keep"):
            model.submit(*good, states=[(0, -1, 0, 0), (1, -1, 1, keep_in)])
    for source in (100, 0, 1):
        with pytest.raises(RuntimeError, match="cannot copy"):
            model.submit(*good, states=[(0, -1, 0, 0), (1, source, 0, 0)])
    with pytest.raises(RuntimeError, match="skips a position"):
        model.submit([1, 2, 3], [0, 2, 0], *good[2:])
    with pytest.raises(RuntimeError, match="do not follow each other"):
        model.submit([1, 2, 3], [0, 0, 1], [0, 1, 0], *good[3:])
    model.close()


@pytest.mark.parametrize("keep_at", [1, 2, 3, 4, 32, 33, 34, 64])
@pytest.mark.parametrize("case", ["hybrid-bfloat", "hybrid-24-heads", "qwen4", "qwen4-chooses"])
def test_kept_states(tmp_path, path, case, keep_at):
    """Two sequences go on from a state that a third one passed, which goes on as well."""
    checkpoint = make(tmp_path, case)
    model = Model(tmp_path, max_context=256, max_seqs=8, max_tokens=128, kv_gb=0.05, **path)
    rng = np.random.default_rng(8)
    first, others = rng.integers(0, VOCAB, 70), rng.integers(0, VOCAB, (2, 40))

    def step(sequences, states):
        """sequences has the tokens, first position and KV blocks of each."""
        counts = [len(tokens) for tokens, _, _ in sequences]
        slot = model.submit(
            np.concatenate([tokens for tokens, _, _ in sequences]),
            np.concatenate([np.arange(start, start + len(t)) for t, start, _ in sequences]),
            np.repeat(np.arange(len(sequences)), counts),
            np.concatenate([table(model, *blocks) for _, _, blocks in sequences]),
            np.cumsum(counts) - 1,
            [0] * len(sequences),
            [0] * len(sequences),
            states=states,
        )
        model.wait(slot, len(sequences))
        return [model.logits(slot, i) for i in range(len(sequences))]

    def check(got, tokens, large):
        want, near = checkpoint.forward(tokens)[-1], None
        if model.uses_int8 and large:
            near = checkpoint.forward(tokens, np.ones(len(tokens), bool))[-1]
        close(got, want, near)

    # The kept state needs inputs from the step before when it is kept soon after a start.
    if keep_at > 1:
        step([(first[: keep_at - 1], 0, (0, 1, 2))], [(4, -1, 0, 0)])
    rest = first[keep_at - 1 :]
    got = step([(rest, keep_at - 1, (0, 1, 2))], [(4, -1, keep_at, 6)])[0]
    check(got, first, True)
    # Both write their own KV after the common start, so each has blocks of its own there.
    # Those are filled again by a run of the same start.
    sequences = []
    for i, tokens in enumerate(others):
        blocks = (3 + 4 * i, 4 + 4 * i, 5 + 4 * i, 6 + 4 * i)
        step([(first[:keep_at], 0, blocks)], [(i, -1, 0, 0)])
        sequences.append((tokens, keep_at, blocks))
    got = step([(t[:1], start, b) for t, start, b in sequences], [(5, 6, 0, 0), (2, 6, 0, 0)])
    for logits, tokens in zip(got, others):
        check(logits, np.concatenate([first[:keep_at], tokens[:1]]), True)
    got = step([(t[1:], start + 1, b) for t, start, b in sequences], [(5, -1, 0, 0), (2, -1, 0, 0)])
    for logits, tokens in zip(got, others):
        check(logits, np.concatenate([first[:keep_at], tokens]), True)
    model.close()


@pytest.mark.parametrize("case", ["hybrid-bfloat", "hybrid-24-heads", "qwen4", "qwen4-chooses"])
def test_states_are_written_late(tmp_path, path, case):
    """Single tokens only note what they change, and everything after them must see it."""
    checkpoint = make(tmp_path, case)
    model = Model(tmp_path, max_context=256, max_seqs=2, max_tokens=128, kv_gb=0.05, **path)
    tokens = np.random.default_rng(10).integers(0, VOCAB, (2, 64))
    done = [0, 0]
    # The second sequence starts later, so the two have different numbers of notes.
    steps = [(3, 0)] + [(1, 0)] * 3 + [(1, 2)] + [(1, 1)] * 18 + [(1, 4)] + [(1, 1)] * 5 + [(6, 1)]
    for counts in steps + [(1, 1)] * 9:
        runs = [np.arange(at, at + count) for at, count in zip(done, counts)]
        going = [i for i in range(2) if counts[i]]
        slot = model.submit(
            np.concatenate([tokens[i, runs[i]] for i in going]),
            np.concatenate([runs[i] for i in going]),
            np.repeat(np.arange(len(going)), [counts[i] for i in going]),
            np.concatenate([table(model, 2 * i, 2 * i + 1) for i in going]),
            np.cumsum([counts[i] for i in going]) - 1,
            [0] * len(going),
            [0] * len(going),
            states=[(i, -1, 0, 0) for i in going],
        )
        model.wait(slot, len(going))
        done = [at + count for at, count in zip(done, counts)]
        for row, i in enumerate(going):
            close(model.logits(slot, row), checkpoint.forward(tokens[i, : done[i]])[-1])
    model.close()


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("case", ["hybrid", "hybrid-bfloat", "hybrid-24-heads", "qwen4-chooses"])
def test_states_take_back_guesses(tmp_path, path, case, seed):
    """Steps with wrong guesses at their end must leave nothing behind.

    With up to 4 tokens in a step, all numbers are the same as with single tokens.
    """
    checkpoint = make(tmp_path, case)
    model = Model(tmp_path, max_context=256, max_seqs=8, max_tokens=128, kv_gb=0.05, **path)
    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, VOCAB, 70)
    start, most = int(rng.integers(1, 9)), 4 if seed < 3 else FEW

    def step(own, tokens, at):
        n = len(tokens)
        slot = model.submit(
            tokens,
            np.arange(at, at + n),
            [0] * n,
            table(model, 3 * own, 3 * own + 1, 3 * own + 2),
            range(n),
            [0] * n,
            [0] * n,
            states=[(own, -1, 0, 0)],
        )
        model.wait(slot, n)
        return [model.logits(slot, row).copy() for row in range(n)]

    for own in range(2):
        step(own, tokens[:start], 0)
    want = [step(0, tokens[at : at + 1], at)[0] for at in range(start, len(tokens))]
    at = start
    while at < len(tokens):
        n = min(int(rng.integers(1, most + 1)), len(tokens) - at)
        right = int(rng.integers(1, n + 1))
        guessed = tokens[at : at + n].copy()
        guessed[right:] = rng.integers(0, VOCAB, n - right)
        for got in step(1, guessed, at)[:right]:
            if most == 4:
                assert np.array_equal(got, want[at - start])
            else:
                close(got, checkpoint.forward(tokens[: at + 1])[-1])
            at += 1
    model.close()


def test_tables_that_cannot_be_read(tmp_path):
    """A step fails if its rows are gone from the file, and later ones work again."""
    checkpoint = make(tmp_path, "qwen4")
    kept, tables = tmp_path / "model.safetensors", tmp_path / "model-tables.safetensors"
    whole = checkpoint.raw
    checkpoint.raw = {k: v for k, v in whole.items() if ".ngram_embedding." in k}
    checkpoint.save(tables)
    checkpoint.raw = {k: v for k, v in whole.items() if ".ngram_embedding." not in k}
    checkpoint.save(kept)
    model = Model(tmp_path, max_context=128, max_seqs=2, max_tokens=64, kv_gb=0.05, int8=False)
    tokens, data = np.random.default_rng(6).integers(0, VOCAB, 20), tables.read_bytes()

    def step():
        slot = model.submit(tokens, range(20), [0] * 20, table(model, 0), [19], [0], [0])
        model.wait(slot, 1)
        return model.logits(slot, 0)

    os.truncate(tables, 100)
    with pytest.raises(EngineError, match="cannot read the lookup tables"):
        step()
    tables.write_bytes(data)  # into the same file
    close(step(), checkpoint.forward(tokens)[-1])
    model.close()


def test_a_chat_goes_on_from_a_kept_state(tmp_path):
    make(tmp_path, "hybrid")
    model = Model(tmp_path, max_context=256, max_seqs=2, max_tokens=128, kv_gb=0.05, int8=False)
    rng = np.random.default_rng(9)
    prompt = rng.integers(0, VOCAB, 170).tolist()

    def answer(scheduler, prompt):
        request = Request(prompt, 20)
        scheduler.add(request)
        while scheduler.busy:
            scheduler.step()
        return request

    scheduler = Scheduler(model)
    turn = prompt + answer(scheduler, prompt).output + [1, 2, 3]
    second = answer(scheduler, turn)
    assert second.cached_tokens == 160
    assert second.output == answer(Scheduler(model), turn).output
    model.close()


def change_kernels(tmp_path, monkeypatch, change):
    """Makes the engine load a changed copy of its kernels."""
    package = tmp_path / "package"
    package.mkdir()
    shutil.copy(engine.HERE / "libengine.dylib", package)
    source = change((engine.HERE / "kernels.metal").read_text())
    (package / "kernels.metal").write_text(source)
    monkeypatch.setattr(engine, "HERE", package)


def test_broken_accelerator_kernels_are_reported(tmp_path, monkeypatch, capfd):
    """The engine falls back to the older kernels, but says so."""
    Checkpoint(tmp_path, *CASES["qwen3-4bit"])
    change_kernels(tmp_path, monkeypatch, lambda s: s + "\n#if TENSOR\n#error broken\n#endif\n")
    model = Model(tmp_path, max_context=256, max_seqs=8, max_tokens=128, kv_gb=0.05)
    supported = model.has_accelerators
    assert not model.uses_tensor
    model.close()
    if not supported:
        pytest.skip("this GPU or macOS version has no neural accelerators")
    assert "broken" in capfd.readouterr().err


def test_another_register_layout_is_reported(tmp_path, monkeypatch, capfd):
    """If a macOS update moves the accelerators' registers, prompts must stay right."""
    # Models this narrow normally use qmm_direct, so this is the only test of qmm_tensor8
    # and qmm_tensor16. The wide MLP has enough groups for all the simdgroups of a tile.
    checkpoint = Checkpoint(tmp_path, *CASES["qwen3-wide"])

    def move(source):
        expected = "i / (rows / 2) * 16"
        assert source.count(expected) == 1
        return source.replace(expected, "i / (rows / 2) * 8")

    change_kernels(tmp_path, monkeypatch, move)
    model = Model(tmp_path, max_context=256, max_seqs=8, max_tokens=128, kv_gb=0.05)
    if not model.has_accelerators:
        model.close()
        pytest.skip("this GPU or macOS version has no neural accelerators")
    error = capfd.readouterr().err
    assert "the prompt attention kernels do not match" in error
    assert "the 8-bit prompt kernels do not match" in error
    assert "the small-batch kernels do not match" in error
    assert model.uses_tensor and not model.uses_int8
    check_steps(checkpoint, model, (5, 18, 45, 100))
    model.close()


@pytest.mark.parametrize("case", ["qwen3-4bit", "hybrid"])
def test_fewer_threads_are_enough(tmp_path, monkeypatch, capfd, case):
    """Another GPU may allow a kernel fewer threads than it was written for."""
    checkpoint = make(tmp_path, case)

    def limit(source):
        names = "qmm_tensor qmm_direct qmm_int8 mlp_int8 prompt_attention delta_few"
        for name in names.split():
            kernel = f"kernel void {name}("
            assert source.count(kernel) == 1
            source = source.replace(kernel, f"[[max_total_threads_per_threadgroup(32)]] {kernel}")
        return source

    change_kernels(tmp_path, monkeypatch, limit)
    model = Model(tmp_path, max_context=256, max_seqs=8, max_tokens=128, kv_gb=0.05)
    if not model.has_accelerators:
        model.close()
        pytest.skip("this GPU or macOS version has no neural accelerators")
    error = capfd.readouterr().err
    assert "too few threads for the prompt attention kernels" in error
    assert "too few threads for the 8-bit prompt kernels" in error
    assert model.uses_tensor and not model.uses_int8
    check_steps(checkpoint, model, (40, 41, 44, 52, 67, 100))
    model.close()


def check_steps(checkpoint, model, ends):
    """Compares a prompt that is split at these positions with the exact reference."""
    tokens = np.random.default_rng(1).integers(0, VOCAB, ends[-1])
    want = checkpoint.forward(tokens)
    blocks = table(model, 5, 2, 9, 0)
    for start, end in zip((0, *ends), ends):
        pos = np.arange(start, end)
        last = [len(pos) - 1]
        slot = model.submit(tokens[pos], pos, np.zeros(len(pos)), blocks, last, [0], [0])
        model.wait(slot, 1)
        close(model.logits(slot, 0), want[end - 1])
