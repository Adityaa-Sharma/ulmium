"""Compares the Metal engine with a plain NumPy implementation on tiny random models."""

import json
import math
import shutil
import sys

import numpy as np
import pytest

from ulmium import engine
from ulmium.engine import EngineError, Model, _library, inverse_frequencies, scratch_bytes
from ulmium.scheduler import Request, Scheduler

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="needs Metal")

VOCAB, DIM, HIDDEN, LAYERS, HEAD_DIM = 256, 128, 320, 2, 64
SOFTCAP = 100.0  # of Gemma's logits, which come to 100 without it


def bfloat(a):
    bits = np.asarray(a, np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def from_bfloat(a):
    return (a.astype(np.uint32) << 16).view(np.float32)


def to_int8(x):
    """Rounds every group of 64 values to 127 steps either side of zero."""
    groups = x.reshape(len(x), -1, 64)
    step = np.abs(groups).max(-1, keepdims=True) / 127
    return (np.rint(groups / np.where(step > 0, step, 1)) * step).reshape(x.shape)


def norm(x, weight=1):
    return x / np.sqrt((x**2).mean(-1, keepdims=True) + 1e-6) * weight


class Checkpoint:
    """Writes a random checkpoint and keeps the dequantized weights."""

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
        gemma=False,
    ):
        """attention has KV heads, head size, window and whether the keys are also the values
        for each layer. Layers without a window share all of these, and so do the others.

        With experts, hidden is their size. In Gemma, a plain MLP runs beside them.
        """
        self.rng = np.random.default_rng(bits)
        self.qk_norm, self.bits, self.group, self.kind = qk_norm, bits, group, kind
        self.heads, self.kv_heads = heads, kv_heads
        self.experts, self.chosen, self.gemma = experts, chosen, gemma
        self.router, self.stack = "mlp.gate", "mlp.switch_mlp."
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
            if gemma:  # these two bytes keep what follows from being aligned to four
                self.vector(p + "layer_scalar", 1, 0.8, "")
        self.cfg = {
            "model_type": "qwen3" if qk_norm else "llama",
            "hidden_size": DIM,
            "intermediate_size": hidden,
            "num_hidden_layers": LAYERS,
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
        if gemma:
            self.make_gemma()
        (path / "config.json").write_text(json.dumps(self.cfg))
        self.save(path / "model.safetensors")

    def make_gemma(self):
        text, quant = self.cfg, self.cfg.pop("quantization")
        del text["rope_theta"]
        text |= {
            "model_type": "gemma4_text",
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
        self.cfg = {"model_type": "gemma4", "text_config": text, "quantization": quant}
        # The tensors of the part for images are not ours to read.
        self.raw = {f"language_model.{name}": a for name, a in self.raw.items()}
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
        stored, value = self.small(values.astype(np.float32))
        self.raw[name + suffix] = (self.kind, stored)
        self.w[name] = value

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

    def forward(self, tokens, rounded=None):
        w = self.w
        out = self.hidden(tokens, rounded) @ w.get("lm_head", w["model.embed_tokens"]).T
        return SOFTCAP * np.tanh(out / SOFTCAP) if self.gemma else out

    def hidden(self, tokens, rounded=None):
        """rounded marks the tokens whose activations the engine rounds to 8 bits."""
        w, n, heads = self.w, len(tokens), self.heads

        def rope(x, window):
            half = x.shape[-1] // 2
            if self.gemma:
                freq = (1e4 if window else 1e6) ** (-np.arange(half) / half)
                freq[half if window else half // 4 :] = 0
            else:
                freq = inverse_frequencies(self.cfg, 2 * half)
            angle = np.arange(n)[:, None] * freq
            cos, sin = np.cos(angle)[:, None], np.sin(angle)[:, None]
            a, b = x[..., :half], x[..., half:]
            return np.concatenate([a * cos - b * sin, a * sin + b * cos], -1)

        def linear(x, name, rows=slice(None), expert=...):
            if rounded is not None:
                x = np.where(np.asarray(rounded)[rows, None], to_int8(x), x)
            return x @ w[name][expert].T

        h = w["model.embed_tokens"][tokens] * (np.sqrt(DIM) if self.gemma else 1)
        for i, (kv_heads, head_dim, window, shared) in enumerate(self.attention):
            p = f"model.layers.{i}."
            x = norm(h, w[p + "input_layernorm"])
            q = linear(x, p + "self_attn.q_proj").reshape(n, heads, head_dim)
            k = linear(x, p + "self_attn.k_proj").reshape(n, kv_heads, head_dim)
            v = k
            if not shared:
                v = linear(x, p + "self_attn.v_proj").reshape(n, kv_heads, head_dim)
            if self.gemma:
                v = norm(v)
            if self.qk_norm:
                q = norm(q, w[p + "self_attn.q_norm"])
                k = norm(k, w[p + "self_attn.k_norm"])
            q, k = rope(q, window), rope(k, window)
            k, v = (np.repeat(a, heads // kv_heads, axis=1) for a in (k, v))
            score = np.einsum("ihd,jhd->hij", q, k) / (1 if self.gemma else np.sqrt(head_dim))
            behind = np.arange(n)[:, None] - np.arange(n)
            score[:, (behind < 0) | (behind >= (window or n))] = -np.inf
            score = np.exp(score - score.max(-1, keepdims=True))
            score /= score.sum(-1, keepdims=True)
            a = np.einsum("hij,jhd->ihd", score, v).reshape(n, -1)
            a = linear(a, p + "self_attn.o_proj")
            if self.gemma:
                h = self.gemma_mlps(h + norm(a, w[p + "post_attention_layernorm"]), p, linear)
                continue
            h = h + a
            x = norm(h, w[p + "post_attention_layernorm"])
            h = h + (self.mixture(x, x, p, linear) if self.experts else self.mlp(x, p, linear))
        return norm(h, w["model.norm"])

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
        return h * w[layer + "layer_scalar"]

    def mlp(self, x, layer, linear):
        """linear(x, name, rows, expert) multiplies these rows of the step by a matrix."""
        return self.gated(x, slice(None), layer + "mlp.", linear)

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
        best = np.argsort(-score, axis=1, kind="stable")[:, : self.chosen]
        shares = np.exp(np.take_along_axis(score, best, 1) - score.max(1, keepdims=True))
        shares /= shares.sum(1, keepdims=True)
        if self.gemma:
            shares *= self.w[layer + "router.per_expert_scale"][best]
        return best, shares


CASES = {
    "qwen3-4bit": (4, True, "BF16", True, 64),
    "qwen3-8bit": (8, True, "BF16", True, 64),
    "llama-4bit-f16": (4, False, "F16", False, 64),
    "llama-4bit-group32": (4, False, "BF16", False, 32),
    # Query heads per KV head: 1, 3 and 6. The last take two threadgroups per KV head.
    "qwen3-4-4-heads": (4, True, "BF16", True, 64, 4, 4),
    "qwen3-6-2-heads": (4, True, "BF16", True, 64, 6, 2),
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


def two_kinds(attention, gemma=False, heads=4, sharpness=1.0, kind="BF16", mlp=(HIDDEN, 0, 0)):
    """mlp has its hidden size, the experts and how many of them each token uses."""
    return (4, True, kind, True, 64, heads, 2, sharpness, VOCAB, *mlp, attention, gemma)


# Windows shorter than a KV block of 32, of one more, and longer than every prompt, next to
# layers without one. Then Gemma 4, whose heads of 256 and 512 elements take several
# simdgroups. Its scores are not scaled down, so its queries are smaller here. Most are in
# half, as bfloat rounds too coarsely where these random weights nearly cancel out.
CASES |= {
    "window-7": two_kinds([(2, 64, 7, False), (2, 64, 0, False)]),
    "window-33": two_kinds([(2, 64, 0, False), (1, 128, 33, False)]),
    "window-32-4-heads": two_kinds([(1, 128, 32, False)] * 2),
    "window-1": two_kinds([(4, 64, 1, False), (2, 128, 0, False)]),
    "window-300": two_kinds([(2, 128, 300, False), (2, 64, 0, False)]),
    "heads-256": two_kinds([(4, 256, 0, False)] * 2),
    "heads-512": two_kinds([(1, 512, 0, False)] * 2),
    "gemma-window-20": two_kinds([(2, 256, 20, False), (1, 512, 0, True)], True, 4, 0.1, "F16"),
    "gemma-window-33": two_kinds([(4, 256, 33, False), (2, 512, 0, True)], True, sharpness=0.1),
    "gemma-window-300": two_kinds([(2, 256, 300, False), (2, 512, 0, True)], True, 4, 0.1, "F16"),
    "gemma-window-40-sharp": two_kinds(
        [(2, 256, 40, False), (2, 512, 0, True)], True, 8, 0.5, "F16"
    ),
    "gemma-mixture": two_kinds(
        [(2, 256, 20, False), (1, 512, 0, True)], True, 4, 0.1, "BF16", (128, 16, 8)
    ),
    "gemma-128-experts": two_kinds(
        [(1, 512, 0, True), (2, 256, 40, False)], True, 4, 0.1, "F16", (64, 128, 8)
    ),
}


@pytest.fixture(params=["int8", "tensor", "simd"])
def path(request):
    """Runs a test on the neural accelerators, with activations rounded to 8 bits in
    large steps and without, and on the path for older GPUs."""
    return {"tensor": request.param != "simd", "int8": request.param == "int8"}


def rounded(model, n):
    """Which rows of a step with n tokens the engine rounds to 8 bits, if any."""
    return np.full(n, n > 32) if model.uses_int8 else None


@pytest.fixture(params=CASES.values(), ids=CASES.keys())
def loaded(request, tmp_path, path):
    checkpoint = Checkpoint(tmp_path, *request.param)
    model = Model(tmp_path, max_context=256, max_seqs=8, max_tokens=128, kv_gb=0.05, **path)
    if path["tensor"] and not model.has_accelerators:
        model.close()
        pytest.skip("this GPU or macOS version has no neural accelerators")
    assert model.uses_tensor == path["tensor"], "the neural accelerator kernels did not build"
    fits = checkpoint.bits == 4 and checkpoint.group == 64
    assert model.uses_int8 == (path["int8"] and fits), "the 8-bit kernels are off"
    yield checkpoint, model
    model.close()


def distance(got, want):
    return np.abs(got - want).max() / np.abs(want).max()


def close(got, want, near=None):
    """near is the reference with 8-bit activations. Values halfway between two integers
    may round either way, so it cannot be matched closely. But the engine must not be much
    further from the exact reference than it is. test_multiply compares the rounding itself.
    """
    allowed = 0.03 if near is None else 0.03 + 2 * distance(near, want)
    error = distance(got, want)
    assert error < allowed, f"relative error {error:.4f}, allowed {allowed:.4f}"


def matrices(checkpoint):
    """What ulm_multiply calls the matrices of a layer. test_mlp covers the experts."""
    names = {a: f"self_attn.{a}_proj" for a in "qkvo"}
    names |= {a: f"mlp.{a}_proj" for a in ("gate", "up", "down")} | {"router": checkpoint.router}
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
        x[0, :64] = 0
        stored, x = checkpoint.small(x.astype(np.float32))
        got = run(model, checkpoint.kind, name, stored, len(w))
        want = x @ w.T
        exact = name in ("gate", "up", "router")  # see test_mlp for the first two
        rows = None if exact else rounded(model, n)
        if rows is not None and rows.any():
            # The rounding error only meets the part of a weight above the 8th level.
            middle = np.repeat(checkpoint.middle[f"model.layers.0.{full}"], 64, axis=1)
            want = want + ((to_int8(x) - x) * rows[:, None]) @ (w - middle).T
        error = np.abs(got - want).max(1) / np.abs(want).max(1)
        assert error.max() < 0.01, f"{name}: relative error {error.max():.4f}"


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
    groups = x.reshape(n, -1, 64)
    codes = groups * 127 / np.abs(groups).max(-1, keepdims=True)
    x[(np.abs(codes % 1 - 0.5) < 1e-4).reshape(x.shape)] = 0
    stored, x = checkpoint.small(x)
    mask = rounded(model, n)

    # The engine rounds with exact sums, which adds back the error's share of the bias.
    def linear(x, name, rows, expert):
        w = checkpoint.w[name][expert].T
        if mask is None:
            return x @ w
        near = np.where(mask[rows, None], to_int8(x), x)
        middle = np.repeat(checkpoint.middle[name][expert], checkpoint.group, axis=-1).T
        return x @ w + (near - x) @ (w - middle)

    wants = {}
    if checkpoint.gemma or not checkpoint.experts:
        wants["mlp"] = checkpoint.mlp(x, "model.layers.0.", linear)
    if checkpoint.experts:
        wants["experts"] = checkpoint.mixture(x, x, "model.layers.0.", linear)
    for name, want in wants.items():
        got = run(model, checkpoint.kind, name, stored, DIM)
        error = np.abs(got - want).max(1) / np.abs(want).max(1)
        assert error.max() < 0.01, f"{name}: relative error {error.max():.4f}"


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
    near = None if masks[0] is None else checkpoint.forward(tokens, np.concatenate(masks))
    blocks = table(model, 5, 2, 9, 0)  # out of order on purpose
    for start in range(0, 100, chunk):
        part = tokens[start : start + chunk]
        pos = np.arange(start, start + len(part))
        slot = model.submit(part, pos, np.zeros(len(part)), blocks, [len(part) - 1], [0], [0])
        out, _ = model.wait(slot, 1)
        got = model.logits(slot, 0)
        close(got, want[pos[-1]], None if near is None else near[pos[-1]])
        assert out[0] == got.argmax()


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
        near = None if mask is None else checkpoint.forward(prompt, mask[part])[-1]
        close(model.logits(slot, i), checkpoint.forward(prompt)[-1], near)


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
@pytest.mark.parametrize("case", ["qwen3-4bit", "mixture-4bit"])
def test_unaligned_file(tmp_path, case, offset):
    """The GPU can read tensors in place from a multiple of 4 bytes, but not from others."""
    checkpoint = Checkpoint(tmp_path, *CASES[case])
    checkpoint.save(tmp_path / "model.safetensors", offset)
    model = Model(tmp_path, max_context=256, max_seqs=8, max_tokens=128, kv_gb=0.05)
    check_steps(checkpoint, model, (1, 45, 100))
    model.close()


@pytest.mark.parametrize("case", ["qwen3-sharp-f16", "gemma-window-40-sharp"])
def test_unused_rows_decide_nothing(tmp_path, case):
    """The prompt kernel's tiles have 16 rows. Those past the last token hold what an earlier
    step left, and the same step must give the same bits whatever that is."""
    Checkpoint(tmp_path, *CASES[case])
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
        prompt, near = np.array(r.prompt), None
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


def test_fewer_threads_are_enough(tmp_path, monkeypatch, capfd):
    """Another GPU may allow a kernel fewer threads than it was written for."""
    checkpoint = Checkpoint(tmp_path, *CASES["qwen3-4bit"])

    def limit(source):
        for name in ("qmm_tensor", "qmm_direct", "qmm_int8", "mlp_int8", "prompt_attention"):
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
    check_steps(checkpoint, model, (40, 43, 51, 67, 100))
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
