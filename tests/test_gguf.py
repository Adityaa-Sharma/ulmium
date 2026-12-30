"""Writes tiny GGUF files of every type and architecture, and reads them again."""

import json
import struct
import sys

import numpy as np
import pytest
from tokenizers import Tokenizer

import test_metal as reference
from ulmium import gguf
from ulmium.engine import EngineError, Model, inverse_frequencies
from ulmium.llm import LLM
from ulmium.text import Text

needs_metal = pytest.mark.skipif(sys.platform != "darwin", reason="needs Metal")

F32, F16, BF16 = gguf.F32, gguf.F16, gguf.BF16
TYPES = {name: getattr(gguf, name) for name in ("F32", "F16", "BF16", "Q4_0", "Q4_1", "Q5_0")}
TYPES |= {name: getattr(gguf, name) for name in ("Q5_1", "Q8_0", "Q4_K", "Q5_K", "Q6_K")}
# What llama.cpp uses instead for rows that these do not fit.
NARROW = {gguf.Q4_K: gguf.Q5_0, gguf.Q5_K: gguf.Q5_1, gguf.Q6_K: gguf.Q8_0}


# Writing files


def write(path, settings, tensors, align=32, version=3):
    """tensors has the type, the shape with the inputs first, and the bytes of each."""

    def string(text):
        return struct.pack("<Q", len(text.encode())) + text.encode()

    def value(x):
        if isinstance(x, bool):
            return 7, struct.pack("<?", x)
        if isinstance(x, int):
            return 5, struct.pack("<i", x)
        if isinstance(x, float):
            return 6, struct.pack("<f", x)
        if isinstance(x, str):
            return 8, string(x)
        values = [value(item) for item in x]
        start = struct.pack("<IQ", values[0][0] if values else 8, len(x))
        return 9, start + b"".join(data for _, data in values)

    out = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(settings))
    for name, x in settings.items():
        kind, data = value(x)
        out += string(name) + struct.pack("<I", kind) + data
    at = 0
    for name, (kind, shape, data) in tensors.items():
        out += string(name) + struct.pack(f"<I{len(shape)}Q", len(shape), *shape)
        out += struct.pack("<IQ", kind, at)
        at += -(-len(data) // align) * align
    out += bytes(-len(out) % align)
    for _, _, data in tensors.values():
        out += data + bytes(-len(data) % align)
    path.write_bytes(out)
    return path


def half(a):
    return np.asarray(a, np.float16)


def nibbles(codes):
    """The first half of the codes is in the low bits."""
    low, high = np.split(codes, 2, axis=-1)
    return low | high << 4


def packed(*parts):
    """Joins parts of [blocks, ...] values into [blocks, bytes]."""
    return np.concatenate([p.reshape(len(p), -1).copy().view(np.uint8) for p in parts], 1)


def quantize(x, kind):
    """Returns blocks of bytes, the values that they stand for, and which value the code in the
    middle of 4 bits has for every 32 of them."""
    size = gguf.BLOCKS[kind][0]
    if kind in (F32, F16, BF16):
        stored = {F32: x.astype(np.float32), F16: half(x), BF16: reference.bfloat(x)}[kind]
        value = reference.from_bfloat(stored) if kind == BF16 else stored.astype(np.float32)
        return stored.reshape(-1, 1).view(np.uint8), value, 0
    x = x.reshape(-1, size)
    if size == 32:
        levels = {gguf.Q4_0: 16, gguf.Q4_1: 16, gguf.Q8_0: 256}.get(kind, 32)
        if kind in (gguf.Q4_1, gguf.Q5_1):
            bias = half(x.min(1, keepdims=True))
            scale = half((x.max(1, keepdims=True) - bias) / (levels - 1))
        else:
            scale = half(np.abs(x).max(1, keepdims=True) / (levels / 2 - 1))
            bias = -levels / 2 * scale.astype(np.float32)
        codes = np.clip(np.rint((x - bias) / scale), 0, levels - 1).astype(np.uint8)
        value = codes * scale.astype(np.float32) + bias
        start = [scale] if kind not in (gguf.Q4_1, gguf.Q5_1) else [scale, bias]
        if kind == gguf.Q8_0:
            return packed(scale, (codes ^ 128)), value, 0
        if levels == 32:
            start.append(np.packbits(codes >> 4, axis=1, bitorder="little"))
        return packed(*start, nibbles(codes & 15)), value, bias + 8 * scale.astype(np.float32)
    if kind == gguf.Q6_K:
        x = x.reshape(-1, 16, 16)
        largest = np.abs(x).max(2)
        unit = half(largest.max(1) / 31 / 127)
        scales = np.rint(largest / 31 / unit[:, None]).astype(np.int8)
        step = (unit[:, None] * scales.astype(np.float32))[..., None]
        codes = np.clip(np.rint(x / step) + 32, 0, 63).astype(np.uint8)
        value = (codes - 32.0) * step
        halves = codes.reshape(-1, 2, 128)
        low = np.stack([nibbles(h & 15) for h in halves.swapaxes(0, 1)], 1)
        high = (halves >> 4).reshape(-1, 2, 4, 32)
        high = high[:, :, 0] | high[:, :, 1] << 2 | high[:, :, 2] << 4 | high[:, :, 3] << 6
        return packed(low, high, scales, unit), value, 0
    levels = 16 if kind == gguf.Q4_K else 32
    x = x.reshape(-1, 8, 32)
    least = np.maximum(-x.min(2), 0)
    spread = (x.max(2) + least) / (levels - 1)
    unit, unit_least = half(spread.max(1) / 63), half(least.max(1) / 63)
    s = np.rint(spread / unit[:, None]).astype(np.uint8)
    m = np.rint(least / unit_least[:, None]).astype(np.uint8)
    step = (unit[:, None] * s.astype(np.float32))[..., None]
    bias = -(unit_least[:, None] * m.astype(np.float32))[..., None]
    codes = np.clip(np.rint((x - bias) / np.where(step > 0, step, 1)), 0, levels - 1)
    codes = codes.astype(np.uint8)
    value = codes * step + bias
    sizes = packed(
        s[:, :4] | (s[:, 4:] >> 4) << 6,
        m[:, :4] | (m[:, 4:] >> 4) << 6,
        (s[:, 4:] & 15) | (m[:, 4:] & 15) << 4,
    )
    pairs = codes.reshape(-1, 4, 64)
    low = np.stack([nibbles(p & 15) for p in pairs.swapaxes(0, 1)], 1)
    if levels == 16:
        return packed(unit, unit_least, sizes, low), value, bias + 8 * step
    high = np.zeros((len(x), 32), np.uint8)
    for i in range(8):
        high |= (codes[:, i] >> 4) << i
    return packed(unit, unit_least, sizes, high, low), value, 0


MLP = {"gate_proj": "ffn_gate", "up_proj": "ffn_up", "down_proj": "ffn_down"}


class Writer:
    """Turns a random checkpoint into a GGUF file, as the converter of llama.cpp does it. The
    checkpoint gets the weights as they are after quantization."""

    def __init__(self, checkpoint, kind, others=None):
        """others has the types of the matrices whose names in the file end in its keys."""
        self.c, self.kind, self.others = checkpoint, kind, others or {}
        self.cfg = checkpoint.cfg.get("text_config", checkpoint.cfg)
        self.settings, self.tensors = {}, {}
        self.four_bits = self.all_weights = 0
        name = self.cfg["model_type"].removesuffix("_text")
        self.arch = {"qwen3_moe": "qwen3moe", "qwen3_5": "qwen35", "qwen3_5_moe": "qwen35moe"}.get(
            name, name
        )
        self.make_settings()
        self.matrix("model.embed_tokens", "token_embd")
        if "lm_head" in checkpoint.w:
            self.matrix("lm_head", "output")
        self.vector("model.norm", "output_norm.weight")
        for i in range(len(checkpoint.attention)):
            self.make_layer(f"model.layers.{i}.", f"blk.{i}.", i)
        checkpoint.kind, checkpoint.group = "BF16", 32  # what the engine computes in
        checkpoint.bits = 4 if self.four_bits * 2 > self.all_weights else 8

    def make_settings(self):
        c, cfg = self.c, self.cfg
        dim = reference.DIM
        settings = {
            "block_count": len(c.attention),
            "context_length": 1024,
            "embedding_length": dim,
            "feed_forward_length": cfg.get("intermediate_size"),
            "attention.head_count": c.heads,
            "attention.layer_norm_rms_epsilon": 1e-6,
            "rope.freq_base": cfg.get("rope_theta", 1e6 if c.gemma else 1e5),
        }
        full = next(a for a in c.attention if a and not a[2])
        settings |= {"attention.head_count_kv": full[0], "attention.key_length": full[1]}
        if c.experts:
            settings |= {
                "expert_count": c.experts,
                "expert_used_count": c.chosen,
                "expert_feed_forward_length": cfg["moe_intermediate_size"],
            }
        if isinstance(c, reference.Hybrid):
            settings |= {
                "ssm.state_size": reference.CELL,
                "ssm.group_count": c.keys,
                "ssm.time_step_rank": c.values,
                "ssm.conv_kernel": 4,
                "rope.dimension_count": int(full[1] * c.rotary),
                "expert_shared_feed_forward_length": cfg.get("shared_expert_intermediate_size"),
            }
        if c.gemma:
            window = next(a for a in c.attention if a[2])
            settings |= {"attention.sliding_window": window[2], "rope.freq_base_swa": 1e4}
        if c.gemma == 3:
            settings |= {"rope.scaling.type": "linear", "rope.scaling.factor": 8.0}
        if c.gemma == 4:
            settings |= {
                "attention.sliding_window_pattern": [a[2] > 0 for a in c.attention],
                "attention.head_count_kv": [a[0] for a in c.attention],
                "attention.key_length_swa": window[1],
                "final_logit_softcapping": reference.SOFTCAP,
            }
            by = np.full(full[1] // 2, 1e30, np.float32)
            by[: len(by) // 4] = 1  # only these elements of a head turn
            self.tensors["rope_freqs.weight"] = (F32, by.shape, by.tobytes())
        self.settings = {f"{self.arch}.{k}": v for k, v in settings.items() if v is not None}
        self.settings["general.architecture"] = self.arch

    def vector(self, name, theirs, move=None):
        if name in self.c.w:
            stored = np.asarray(self.c.w[name], np.float32).reshape(-1)
            stored = stored if move is None else stored[move]
            self.tensors[theirs] = (F32, stored.shape, stored.tobytes())

    def matrix(self, name, theirs, rows=None, columns=None, with_=None):
        """rows and columns tell which of ours each one in the file is."""
        w = self.c.w[name]
        flat = np.arange(w.shape[-1]) if columns is None else columns
        x = w.reshape(-1, w.shape[-1])[:, flat]
        order = np.arange(len(x)) if rows is None else rows
        kind = next((k for end, k in self.others.items() if theirs.endswith(end)), self.kind)
        if x.shape[1] % gguf.BLOCKS[kind][0]:
            kind = NARROW[kind]
        data, value, middle = quantize(x[order], kind)
        self.all_weights += x.size
        if kind in gguf.FOUR_BITS:
            self.four_bits += x.size
            middle = np.broadcast_to(
                np.asarray(middle, np.float32).reshape(-1, 1), (x.size // 32, 1)
            )
            middle = np.repeat(middle, 32).reshape(x.shape)[np.argsort(order)][:, np.argsort(flat)]
            self.c.middle[name] = middle.reshape(w.shape)[..., ::32]
        else:
            self.c.unrounded |= {name}
        value = value.reshape(x.shape)[np.argsort(order)][:, np.argsort(flat)]
        self.c.w[name] = value.reshape(w.shape)
        self.tensors[theirs + ".weight"] = (kind, w.shape[::-1], data.tobytes())

    def make_layer(self, p, own, i):
        c = self.c
        norms = {"input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm"}
        if self.arch.startswith("qwen35"):
            norms["post_attention_layernorm"] = "post_attention_norm"
        if c.gemma:
            norms |= {
                "post_attention_layernorm": "post_attention_norm",
                "pre_feedforward_layernorm": "ffn_norm",
                "post_feedforward_layernorm": "post_ffw_norm",
                "post_feedforward_layernorm_1": "post_ffw_norm_1",
                "post_feedforward_layernorm_2": "post_ffw_norm_2",
                "pre_feedforward_layernorm_2": "pre_ffw_norm_2",
                "layer_scalar": "layer_output_scale",
            }
        norms |= {"self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm"}
        for name, theirs in norms.items():
            self.vector(p + name, own + theirs + ".weight")
        if c.attention[i] is None:
            self.make_linear_attention(p + "linear_attn.", own)
        else:
            names = {"q": "attn_q", "k": "attn_k", "v": "attn_v", "o": "attn_output"}
            for name, theirs in names.items():
                ours = p + f"self_attn.{name}_proj"
                if ours not in c.w:
                    continue
                rows = None
                if self.arch == "llama" and name in "qk":  # neighbours turn together
                    heads = c.heads if name == "q" else c.kv_heads
                    rows = np.arange(len(c.w[ours])).reshape(heads, 2, -1).swapaxes(1, 2)
                    rows = rows.reshape(-1)
                self.matrix(ours, own + theirs, rows)
                self.vector(ours + ".bias", own + theirs + ".bias")
        for name, theirs in MLP.items():
            if p + c.plain + name in c.w:
                end = "_shexp" if c.plain == "mlp.shared_expert." else ""
                self.matrix(p + c.plain + name, own + theirs + end)
        if any(p + c.plain + name in c.unrounded for name in MLP):  # one kernel makes both
            c.unrounded |= {p + c.plain + "gate_proj", p + c.plain + "up_proj"}
        if not c.experts:
            return
        self.matrix(p + c.router, own + "ffn_gate_inp")
        if p + "mlp.shared_expert_gate" in c.w:
            self.matrix(p + "mlp.shared_expert_gate", own + "ffn_gate_inp_shexp")
        self.vector(p + "router.scale", own + "ffn_gate_inp.scale")
        self.vector(p + "router.per_expert_scale", own + "ffn_down_exps.scale")
        self.matrix(p + c.stack + "down_proj", own + "ffn_down_exps")
        if c.gemma:  # one matrix for each expert, with the gate first
            both = [c.w[p + c.stack + name] for name in ("gate_proj", "up_proj")]
            c.w["both"] = np.concatenate(both, 1)
            self.matrix("both", own + "ffn_gate_up_exps")
            for kept in (c.w, c.middle):
                both = np.split(kept.pop("both"), 2, axis=1)
                kept[p + c.stack + "gate_proj"], kept[p + c.stack + "up_proj"] = both
        else:
            self.matrix(p + c.stack + "gate_proj", own + "ffn_gate_exps")
            self.matrix(p + c.stack + "up_proj", own + "ffn_up_exps")

    def make_linear_attention(self, p, own):
        """The first value heads of all keys come first, then all second ones."""
        c, cell = self.c, reference.CELL
        heads = np.arange(c.values).reshape(c.keys, -1).T.reshape(-1)
        cells = np.arange(c.values * cell).reshape(c.values, cell)[heads].reshape(-1)
        before = 2 * c.keys * cell
        rows = np.concatenate([np.arange(before), before + cells])
        self.matrix(p + "in_proj_qkv", own + "attn_qkv", rows)
        self.matrix(p + "in_proj_z", own + "attn_gate", cells)
        self.matrix(p + "in_proj_a", own + "ssm_alpha", heads)
        self.matrix(p + "in_proj_b", own + "ssm_beta", heads)
        self.matrix(p + "out_proj", own + "ssm_out", columns=cells)
        self.vector(p + "norm", own + "ssm_norm.weight")
        self.vector(p + "dt_bias", own + "ssm_dt.bias", heads)
        speed = -np.exp(c.w[p + "A_log"][heads])
        self.tensors[own + "ssm_a"] = (F32, speed.shape, speed.tobytes())
        taps = c.w[p + "conv1d.weight"][rows, :, 0].astype(np.float32)
        self.tensors[own + "ssm_conv1d.weight"] = (F32, (4, 1, len(taps)), taps.tobytes())


# Reading weights

QWEN3 = (4, True, "F16", True)
MIXTURE = (4, True, "F16", False, 64, 4, 2, 1.0, 256, 256, 16, 8)
CASES = {name: (QWEN3, kind, {}) for name, kind in TYPES.items()}
CASES |= {
    "llama": ((4, False, "F16", False), gguf.Q4_K, {}),
    "qwen2": ((4, False, "F16", False, 64, 4, 2, 1.0, 256, 512, 0, 0, None, 0, True), 2, {}),
    # What Q4_K_M and similar mixes do: some matrices have more bits than the others.
    "mixed": (QWEN3, gguf.Q4_K, {"ffn_down": gguf.Q6_K, "attn_v": gguf.Q5_K, "token_embd": 8}),
    # Q4_0 files of some publishers have a few matrices in Q4_1.
    "some-biases": (QWEN3, gguf.Q4_0, {"0.ffn_down": gguf.Q4_1, "1.ffn_up": gguf.Q4_1}),
    "mostly-8-bits": (QWEN3, gguf.Q8_0, {"ffn_up": gguf.Q4_0, "token_embd": gguf.Q4_K}),
    "mixture": (MIXTURE, gguf.Q4_K, {"ffn_gate_inp": F16}),
    "mixture-some-biases": (MIXTURE, gguf.Q4_0, {"0.ffn_down_exps": 3, "1.ffn_up_exps": 3}),
    "mixture-8bit": (MIXTURE, gguf.Q8_0, {}),
    "mixture-mixed": (MIXTURE, gguf.Q4_K, {"ffn_gate_exps": gguf.Q5_K, "ffn_gate_inp": F32}),
    "mixture-other-down": (MIXTURE, gguf.Q4_K, {"ffn_down_exps": gguf.Q8_0}),
    "gemma3": ([(2, 256, 20, False)] * 5 + [(2, 256, 0, False)], gguf.Q4_0, {}),
    "gemma4": ([(4, 256, 33, False), (2, 512, 0, True)], gguf.Q4_K, {}),
    "gemma4-mixture": ([(2, 256, 20, False), (1, 512, 0, True)], gguf.Q4_0, {"gate_inp": F16}),
    "hybrid": ({}, gguf.Q4_K, {}),
    "hybrid-24-heads": ({"values": 24, "keys": 8}, gguf.Q4_0, {}),
    "hybrid-mixture": ({"experts": 16}, gguf.Q4_K, {"ffn_gate_inp": F16, "ssm_alpha": F32}),
}


def make(path, case, monkeypatch):
    """The larger types need rows of 256 weights."""
    monkeypatch.setattr(reference, "DIM", 256)
    monkeypatch.setattr(reference, "HIDDEN", 512)
    options, kind, others = CASES[case]
    if case.startswith("hybrid"):
        made = reference.Hybrid(path, **options)
    elif case.startswith("gemma"):
        monkeypatch.setattr(reference, "LAYERS", len(options))
        monkeypatch.setattr(reference, "GEMMA3_SCALAR", 256)
        gemma, experts = int(case[5]), 16 if "mixture" in case else 0
        mlp = (128, experts, 8) if experts else (512, 0, 0)
        sharpness = 0.1 if gemma == 4 else 1.0
        made = reference.Checkpoint(
            path, *reference.two_kinds(options, gemma, sharpness=sharpness, mlp=mlp)
        )
    else:
        made = reference.Checkpoint(path, *options)
    writer = Writer(made, kind, others)
    return made, writer


@pytest.fixture(params=["int8", "tensor", "simd"])
def on(request):
    return {"tensor": request.param != "simd", "int8": request.param == "int8"}


def load(file, on, **options):
    model = Model(file, max_context=256, max_seqs=8, max_tokens=128, kv_gb=0.05, **on, **options)
    if on["tensor"] and not model.has_accelerators:
        model.close()
        pytest.skip("this GPU or macOS version has no neural accelerators")
    return model


@pytest.fixture(params=CASES)
def loaded(request, tmp_path, on, monkeypatch):
    checkpoint, writer = make(tmp_path, request.param, monkeypatch)
    model = load(write(tmp_path / "model.gguf", writer.settings, writer.tensors), on)
    # Prompts are read in 8 bits if most weights have 4, and those of all experts.
    experts = [name for name in checkpoint.unrounded if checkpoint.experts and ".switch_" in name]
    assert model.uses_int8 == (on["int8"] and checkpoint.bits == 4 and not experts)
    yield checkpoint, model
    model.close()


@needs_metal
def test_matrices(loaded, monkeypatch):
    # The engine rounds the scales, and all weights of some types. The share of an expert is an
    # exponential of its score, which makes that larger.
    monkeypatch.setattr(reference, "NEAR", 0.07 if loaded[0].experts else 0.02)
    for n in (1, 4, 33, 128):
        reference.test_multiply(loaded, n)
        reference.test_mlp(loaded, n)


@needs_metal
@pytest.mark.parametrize("chunk", [1, 7, 45, 100])
def test_logits(loaded, chunk):
    reference.test_logits(loaded, chunk)


@needs_metal
def test_answers(tmp_path, on, monkeypatch):
    """From a file to text, with its tokenizer, a draft model and a schema."""
    _, writer = make(tmp_path, "llama", monkeypatch)
    write(tmp_path / "model.gguf", writer.settings | BYTES, writer.tensors)
    options = {"max_context": 256, "max_seqs": 8, "max_tokens": 128, "kv_gb": 0.05, **on}
    path = str(tmp_path / "model.gguf")
    plain, helped = LLM(path, **options), LLM(path, draft=path, **options)
    prompts = ["Hello", "How are you?"]
    want = plain.generate(prompts, max_tokens=20)
    assert helped.generate(prompts[:1], max_tokens=20) == want[:1]
    assert plain.generate(prompts[:1], {"type": "boolean"}, max_tokens=9)[0] in ("true", "false")
    with pytest.raises(ValueError, match="images and sound need an MLX checkpoint"):
        plain.chat([{"role": "user", "content": [{"type": "image", "image": b""}]}])
    with pytest.raises(EngineError, match="ranking documents needs an MLX checkpoint"):
        LLM(path, rerank=True, **options)


@needs_metal
def test_split_model(tmp_path, monkeypatch):
    checkpoint, writer = make(tmp_path, "mixed", monkeypatch)
    names = list(writer.tensors)
    for i in range(3):
        some = {name: writer.tensors[name] for name in names[i::3]}
        file = write(tmp_path / f"m-0000{i + 1}-of-00003.gguf", writer.settings, some)
    model = load(file, {"tensor": False})
    reference.test_logits((checkpoint, model), 45)
    model.close()


# Settings and tokens. These run without a GPU.

LETTERS = [*range(33, 127), *range(161, 173), *range(174, 256)]
LETTERS = {b: chr(b) for b in LETTERS}  # how GPT-2 writes the bytes, in their order
LETTERS |= {b: chr(256 + i) for i, b in enumerate(b for b in range(256) if b not in LETTERS)}
BYTES = {  # every byte but the last, which is in no text, is a token
    "tokenizer.ggml.model": "gpt2",
    "tokenizer.ggml.pre": "qwen2",
    "tokenizer.ggml.tokens": [LETTERS[b] for b in range(255)] + ["<|im_end|>"],
    "tokenizer.ggml.token_type": [1] * 255 + [3],
    "tokenizer.ggml.merges": [],
    "tokenizer.ggml.eos_token_id": 255,
}


def tiny(path, arch="qwen3", tensors=(), **settings):
    """A file with the settings that every model has."""
    base = {
        "general.architecture": arch,
        f"{arch}.block_count": 1,
        f"{arch}.context_length": 4096,
        f"{arch}.embedding_length": 256,
        f"{arch}.feed_forward_length": 512,
        f"{arch}.attention.head_count": 4,
        f"{arch}.attention.layer_norm_rms_epsilon": 1e-6,
    }
    settings = {name.replace("__", "."): value for name, value in settings.items()}
    embedding = {"token_embd.weight": (gguf.Q4_0, (256, 32), bytes(256 * 32 // 32 * 18))}
    return write(path, base | BYTES | settings, embedding | dict(tensors))


def test_settings(tmp_path):
    cfg = gguf.File(tiny(tmp_path / "a.gguf")).config()
    assert (cfg["model_type"], cfg["head_dim"], cfg["num_key_value_heads"]) == ("qwen3", 64, 4)
    assert cfg["vocab_size"] == 32 and cfg["tie_word_embeddings"]
    assert cfg["rope_parameters"] == {"rope_theta": 10000.0, "rope_type": "default"}
    yarn = {
        "qwen3__rope__scaling__type": "yarn",
        "qwen3__rope__scaling__factor": 4.0,
        "qwen3__rope__scaling__original_context_length": 1024,
    }
    rope = gguf.File(tiny(tmp_path / "b.gguf", **yarn)).config()["rope_parameters"]
    assert rope["rope_type"] == "yarn" and rope["original_max_position_embeddings"] == 1024


def test_divided_rope(tmp_path):
    by = np.linspace(1, 8, 32, dtype=np.float32)
    file = tiny(tmp_path / "a.gguf", "llama", {"rope_freqs.weight": (F32, (32,), by.tobytes())})
    cfg = gguf.File(file).config()
    want = 10000.0 ** (-np.arange(32) / 32) / by
    np.testing.assert_allclose(inverse_frequencies(cfg, 64), want, rtol=1e-6)


@pytest.mark.parametrize("version, align", [(2, 32), (3, 64)])
def test_where_tensors_are(tmp_path, version, align):
    a, b = np.arange(5, dtype=np.float32), np.arange(3, dtype=np.float16)
    settings = {"general.architecture": "llama", "general.alignment": align}
    tensors = {"a": (F32, (5,), a.tobytes()), "b": (F16, (3,), b.tobytes())}
    file = gguf.File(write(tmp_path / "a.gguf", settings, tensors, align, version))
    assert (file.vector("a") == a).all() and (file.vector("b") == b).all()


def test_files_that_cannot_be_used(tmp_path):
    path = tiny(tmp_path / "a.gguf")
    whole = path.read_bytes()
    for size in (10, 200, len(whole) // 2, len(whole) - 40):
        path.write_bytes(whole[:size])
        with pytest.raises(EngineError, match="damaged"):
            gguf.File(path)
    path.write_bytes(b"PK" + whole)
    with pytest.raises(EngineError, match="not a GGUF file"):
        gguf.File(path)
    with pytest.raises(EngineError, match="'mamba' are not supported yet, only llama, qwen2"):
        gguf.File(tiny(path, "mamba"))
    small = tiny(path, "gemma4", gemma4__attention__shared_kv_layers=20)
    with pytest.raises(EngineError, match="E2B and E4B need an MLX checkpoint"):
        gguf.File(small).config()
    three_bits = {"token_embd.weight": (11, (256, 32), bytes(256 * 32 // 256 * 110))}
    file = gguf.File(tiny(path, tensors=three_bits))
    file.tensors["output_norm.weight"] = None
    with pytest.raises(EngineError, match="token_embd.weight is in Q3_K, which is not supported"):
        file.weights()


def test_missing_part(tmp_path):
    path = tiny(tmp_path / "m-00001-of-00002.gguf")
    with pytest.raises(EngineError, match="has no m-00002-of-00002.gguf"):
        gguf.File(path)


def test_choose():
    names = ["README.md", "m-Q4_0.gguf", "m-Q4_K_M.gguf", "m-UD-Q4_K_M.gguf", "mmproj-F16.gguf"]
    names += ["big/m-Q8_0-00002-of-00002.gguf", "big/m-Q8_0-00001-of-00002.gguf"]
    assert gguf.choose(names) == ["m-Q4_K_M.gguf"]
    assert gguf.choose(names, "q4_0") == ["m-Q4_0.gguf"]
    assert gguf.choose(names, "UD-Q4_K_M") == ["m-UD-Q4_K_M.gguf"]
    assert gguf.choose(names, "Q8_0") == sorted(names[-2:])
    assert gguf.choose(["mmproj-F16.gguf", "only-Q6_K.gguf"]) == ["only-Q6_K.gguf"]
    with pytest.raises(EngineError, match="no single model matches 'Q5_0'.*m-Q4_0, m-Q4_K_M"):
        gguf.choose(names, "Q5_0")
    with pytest.raises(EngineError, match="no models"):
        gguf.choose(["README.md"])


def test_byte_tokens(tmp_path):
    more = ["h", "e", "l", "o", "he", "ll", "hell", "\u0120", "<|im_end|>", "<think>"]
    settings = {
        "tokenizer__ggml__tokens": more,
        "tokenizer__ggml__token_type": [1] * 8 + [3, 4],
        "tokenizer__ggml__merges": ["h e", "l l", "he ll"],
        "tokenizer__ggml__eos_token_id": 8,
        "tokenizer__chat_template": "{{ messages[0].content }}",
    }
    text = Text(tiny(tmp_path / "a.gguf", **settings))
    assert text.encode("hello<|im_end|> <think>") == [6, 3, 8, 7, 9]
    assert text.tokenizer.decode([6, 3, 8, 9]) == "hello<think>"
    assert text.stop_ids == {8} and text.template is not None
    settings["tokenizer__ggml__pre"] = "tekken"
    with pytest.raises(EngineError, match="'tekken' is not supported yet, only qwen2"):
        Text(tiny(tmp_path / "a.gguf", **settings))


def test_pieces_with_scores(tmp_path):
    """SentencePiece joins the best pair first, wherever it is: here "an", then "ban"."""
    pieces = ["\u2581", "b", "a", "n", "an", "ba", "ban", "\u2581ban"]
    settings = {
        "tokenizer__ggml__model": "llama",
        "tokenizer__ggml__tokens": ["<unk>", "<s>", "</s>"]
        + [f"<0x{b:02X}>" for b in range(256)]
        + pieces,
        "tokenizer__ggml__token_type": [2, 3, 3] + [6] * 256 + [1] * 8,
        "tokenizer__ggml__scores": [0.0] * 259 + [-9.0] * 4 + [-1.0, -2.0, -3.0, -4.0],
        "tokenizer__ggml__bos_token_id": 1,
        "tokenizer__ggml__eos_token_id": 2,
        "tokenizer__ggml__unknown_token_id": 0,
    }
    made, _, ends = gguf.File(tiny(tmp_path / "a.gguf", **settings)).tokenizer()
    tokenizer = Tokenizer.from_str(made).compile()
    assert tokenizer.encode("ban ba!").ids == [1, 266, 259, 264, 3 + ord("!")]
    assert tokenizer.decode([1, 266, 259, 264, 3 + ord("!")]) == "ban ba!"
    assert ends == {2}
    merges = json.loads(made)["model"]["merges"]
    assert merges == [["a", "n"], ["b", "a"], ["b", "an"], ["ba", "n"], ["\u2581", "ban"]]
