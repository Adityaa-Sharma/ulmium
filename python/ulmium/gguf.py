"""Reads GGUF files, the format of llama.cpp, as if they were checkpoints of MLX.

A GGUF file has everything in one place: the settings of the model, its tokens and its weights.
The names and some shapes differ, and the engine packs weights in another order, see Matrix.
"""

import json
import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .errors import EngineError

GROUP = 32  # weights that share a scale, once they are in the engine
CELL = 128  # the size of a head in linear attention

F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, BF16 = 0, 1, 2, 3, 6, 7, 8, 12, 13, 14, 30
BLOCKS = {  # the weights in a block of each type, and its bytes
    F32: (1, 4),
    F16: (1, 2),
    BF16: (1, 2),
    Q4_0: (32, 18),
    Q4_1: (32, 20),
    Q5_0: (32, 22),
    Q5_1: (32, 24),
    Q8_0: (32, 34),
    Q4_K: (256, 144),
    Q5_K: (256, 176),
    Q6_K: (256, 210),
}
FOUR_BITS = (Q4_0, Q4_1, Q4_K)
WITH_BIASES = (Q4_1, Q4_K, Q5_1, Q5_K)  # the others only have scales
OTHER_TYPES = {10: "Q2_K", 11: "Q3_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S"}
OTHER_TYPES |= {20: "IQ4_NL", 21: "IQ3_S", 22: "IQ3_M", 23: "IQ4_XS", 28: "F64", 29: "IQ1_M"}
OTHER_TYPES |= {34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4"}

TABLES = ("_proj", ".in_proj_qkv", ".in_proj_z")  # matrices that read prompts in 8 bits

NUMBERS = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}
STRING, ARRAY = 8, 9

ARCHITECTURES = {
    "llama": "llama",  # and Mistral
    "qwen2": "qwen2",
    "qwen3": "qwen3",
    "qwen3moe": "qwen3_moe",
    "qwen35": "qwen3_5_text",
    "qwen35moe": "qwen3_5_moe_text",
    "gemma3": "gemma3_text",
    "gemma4": "gemma4_text",
}


@dataclass
class Tensor:
    file: int
    offset: int  # in the file
    type: int
    shape: tuple[int, ...]  # the inputs of a matrix come first


@dataclass
class Matrix:
    """How the engine makes a matrix from one in a file.

    rows and columns say where each row, and each GROUP of columns, was in the file. None is for
    those that did not move.
    """

    tensor: Tensor
    bits: int
    rows: np.ndarray | None = None
    columns: np.ndarray | None = None
    symmetric: bool = False  # whether it needs no biases

    @property
    def shape(self) -> tuple[int, int]:
        rows = math.prod(self.tensor.shape[1:]) if self.rows is None else len(self.rows)
        return rows, self.tensor.shape[0]

    @property
    def scale_bytes(self) -> int:
        return math.prod(self.shape) // GROUP * (2 if self.symmetric else 4)

    @property
    def bytes(self) -> int:
        return math.prod(self.shape) * self.bits // 8 + self.scale_bytes


@dataclass
class Weights:
    """What a model is made of, by the names that the engine uses."""

    matrices: dict[str, Matrix] = field(default_factory=dict)
    vectors: dict[str, np.ndarray] = field(default_factory=dict)  # in bfloat16, but as uint16

    @property
    def quantization(self) -> dict:
        """The bits that most weights have, and those of the others."""
        sizes = {4: 0, 8: 0}
        for m in self.matrices.values():
            sizes[m.bits] += math.prod(m.shape)
        bits = max(sizes, key=sizes.get)
        other = 12 - bits
        return {
            "bits": bits,
            "group_size": GROUP,
            "other_bits": other if sizes[other] else bits,
        }

    @property
    def bytes(self) -> int:
        vectors = sum(v.nbytes for v in self.vectors.values())
        return sum(m.bytes for m in self.matrices.values()) + vectors

    @property
    def table_bytes(self) -> int:
        """What the tables for 8-bit prompts take, or -1 if these weights cannot have them."""
        if self.quantization["bits"] != 4:
            return -1
        total = 0
        for name, m in self.matrices.items():
            if name.endswith(TABLES):
                if m.bits == 4:
                    total += m.scale_bytes
                elif ".switch_" in name:  # all experts need the same kernels
                    return -1
        return total


def to_bfloat(a: np.ndarray) -> np.ndarray:
    bits = np.ascontiguousarray(a, np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


class _Reader:
    """Reads the part of a file before its weights."""

    def __init__(self, path: Path):
        self.data = np.memmap(path, np.uint8, "r")
        self.view, self.at, self.path = memoryview(self.data), 0, path

    def number(self, kind: str):
        size = struct.calcsize(kind)
        (value,) = struct.unpack_from("<" + kind, self.view, self.at)
        self.at += size
        return value

    def string(self) -> str:
        size = self.number("Q")
        if size > len(self.view) - self.at:
            raise EngineError(f"{self.path} is damaged, or not all of it is there")
        self.at += size
        return bytes(self.view[self.at - size : self.at]).decode("utf-8", "replace")

    def value(self, kind: int):
        if kind == STRING:
            return self.string()
        if kind == ARRAY:
            kind, count = self.number("I"), self.number("Q")
            if kind in (STRING, ARRAY):
                return [self.value(kind) for _ in range(count)]
            form = "<" + str(count) + self._form(kind)
            values = list(struct.unpack_from(form, self.view, self.at))
            self.at += struct.calcsize(form)
            return values
        return self.number(self._form(kind))

    def _form(self, kind: int) -> str:
        if kind not in NUMBERS:
            raise EngineError(f"{self.path} has a setting of unknown type {kind}")
        return NUMBERS[kind]


class File:
    """A model in GGUF format, which may be split over several files."""

    def __init__(self, path: str | Path):
        path = Path(path)
        self.settings, self.tensors = {}, {}
        self.paths = parts(path)
        for i, part in enumerate(self.paths):
            try:
                self._read(i, part)
            except struct.error as error:
                raise EngineError(f"{part} is damaged, or not all of it is there") from error
        self.path = self.paths[0]
        self.kind = self.settings.get("general.architecture")
        if self.kind not in ARCHITECTURES:
            raise EngineError(
                f"GGUF files with the architecture {self.kind!r} are not supported yet, only "
                + ", ".join(ARCHITECTURES)
            )

    def _read(self, index: int, path: Path):
        r = _Reader(path)
        if bytes(r.view[:4]) != b"GGUF":
            raise EngineError(f"{path} is not a GGUF file")
        r.at = 4
        version = r.number("I")
        if version not in (2, 3):
            raise EngineError(f"{path} has version {version} of GGUF, which is not supported")
        tensors, settings = r.number("Q"), r.number("Q")
        found = {}
        for _ in range(settings):
            name = r.string()
            found[name] = r.value(r.number("I"))
        own = {}
        for _ in range(tensors):
            name = r.string()
            shape = tuple(r.number("Q") for _ in range(r.number("I")))
            kind, offset = r.number("I"), r.number("Q")
            own[name] = Tensor(index, offset, kind, shape)
        align = found.get("general.alignment", 32)
        start = -(-r.at // align) * align
        for name, t in own.items():
            t.offset += start
            if t.type in BLOCKS:
                weights, size = BLOCKS[t.type]
                if t.shape[0] % weights:
                    raise EngineError(f"{name} has rows of {t.shape[0]} weights")
                if t.offset + math.prod(t.shape) // weights * size > len(r.data):
                    raise EngineError(f"{path} is damaged, or not all of it is there")
        self.settings = found | self.settings
        self.tensors |= own

    def get(self, name: str, default=None):
        """A setting of the architecture."""
        return self.settings.get(f"{self.kind}.{name}", default)

    def need(self, name: str):
        value = self.get(name)
        if value is None:
            raise EngineError(f"{self.path} has no {self.kind}.{name}")
        return value

    def vector(self, name: str) -> np.ndarray:
        """Reads all numbers of a tensor that is not quantized."""
        t = self.tensors[name]
        kinds = {F32: np.float32, F16: np.float16, BF16: np.uint16}
        if t.type not in kinds:
            raise EngineError(f"{name} is quantized, which is not supported")
        count = math.prod(t.shape)
        a = np.fromfile(self.paths[t.file], kinds[t.type], count, offset=t.offset)
        if t.type == BF16:
            return (a.astype(np.uint32) << 16).view(np.float32)
        return a.astype(np.float32)

    @property
    def layers(self) -> int:
        # The last ones may be there to guess the next tokens, which the engine cannot use yet.
        return self.need("block_count") - self.get("nextn_predict_layers", 0)

    @property
    def can_embed(self) -> bool:
        return self.get("pooling_type", 3) == 3  # the last token

    # The settings

    def config(self) -> dict:
        """The settings as a config.json of Hugging Face has them."""
        heads, kv_heads = self.need("attention.head_count"), self.get("attention.head_count_kv")
        hidden = self.get("feed_forward_length")  # not there if there are only experts
        if isinstance(heads, list) or isinstance(hidden, list):
            raise EngineError("layers of different sizes are not supported yet")
        dim, layers = self.need("embedding_length"), self.layers
        head_dim = self.get("attention.key_length") or dim // heads
        cfg = {
            "model_type": ARCHITECTURES[self.kind],
            "hidden_size": dim,
            "intermediate_size": hidden,
            "num_hidden_layers": layers,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads or heads,
            "head_dim": head_dim,
            "max_position_embeddings": self.need("context_length"),
            "rms_norm_eps": self.need("attention.layer_norm_rms_epsilon"),
            "vocab_size": self.tensors["token_embd.weight"].shape[1],
            "tie_word_embeddings": "output.weight" not in self.tensors,
            "rope_parameters": self._rope(head_dim),
        }
        if self.kind == "llama" and self.get("expert_count"):
            raise EngineError("Mixtral models are not supported yet")
        if self.kind == "qwen3moe" or self.kind == "qwen35moe":
            cfg |= {
                "num_experts": self.need("expert_count"),
                "num_experts_per_tok": self.need("expert_used_count"),
                "moe_intermediate_size": self.need("expert_feed_forward_length"),
                "norm_topk_prob": True,
            }
        if self.kind.startswith("qwen35"):
            cfg |= self._qwen35()
        if self.kind == "gemma3":
            cfg |= self._gemma3(cfg)
        if self.kind == "gemma4":
            cfg |= self._gemma4()
        return cfg

    def _rope(self, head_dim: int, base: str = "rope.freq_base") -> dict:
        rope = {"rope_theta": self.get(base, 10000.0), "rope_type": "default"}
        kind = self.get("rope.scaling.type", "none")
        if "rope_freqs.weight" in self.tensors:  # how much slower each element turns
            return rope | {"rope_type": "divided", "by": self.vector("rope_freqs.weight").tolist()}
        if kind == "linear":
            rope |= {"rope_type": "linear", "factor": self.need("rope.scaling.factor")}
        elif kind == "yarn":
            rope |= {
                "rope_type": "yarn",
                "factor": self.need("rope.scaling.factor"),
                "original_max_position_embeddings": self.need(
                    "rope.scaling.original_context_length"
                ),
            }
        elif kind != "none":
            raise EngineError(f"unsupported rope scaling: {kind}")
        elif (size := self.get("rope.dimension_count", head_dim)) != head_dim:
            rope["partial_rotary_factor"] = size / head_dim
        return rope

    def _qwen35(self) -> dict:
        if self.need("ssm.state_size") != CELL:
            raise EngineError(f"linear attention with heads of {self.need('ssm.state_size')}")
        linear = [f"blk.{i}.attn_qkv.weight" in self.tensors for i in range(self.layers)]
        return {
            "layer_types": [("full", "linear")[i] + "_attention" for i in linear],
            "linear_num_key_heads": self.need("ssm.group_count"),
            "linear_num_value_heads": self.need("ssm.time_step_rank"),
            "linear_key_head_dim": CELL,
            "linear_value_head_dim": CELL,
            "linear_conv_kernel_dim": self.need("ssm.conv_kernel"),
            "shared_expert_intermediate_size": self.get("expert_shared_feed_forward_length"),
        }

    def _gemma3(self, cfg: dict) -> dict:
        # The largest one divides its attention scores by another number, which the files leave out.
        largest = self.layers == 62
        scalar = cfg["hidden_size"] // cfg["num_attention_heads"] if largest else cfg["head_dim"]
        local = self.get("rope.freq_base_swa", 10000.0)
        return {
            "query_pre_attn_scalar": scalar,
            "sliding_window": self.need("attention.sliding_window"),
            "final_logit_softcapping": self.get("final_logit_softcapping"),
            "rope_parameters": {
                "full_attention": cfg["rope_parameters"],
                "sliding_attention": {"rope_type": "default", "rope_theta": local},
            },
        }

    def _gemma4(self) -> dict:
        parts = "embedding_length_per_layer_input", "attention.shared_kv_layers"
        if any(self.get(name) for name in parts):
            raise EngineError("Gemma 4 E2B and E4B need an MLX checkpoint, not a GGUF file")
        sliding = self.need("attention.sliding_window_pattern")[: self.layers]
        kv_heads = self.need("attention.head_count_kv")
        if not isinstance(kv_heads, list):
            kv_heads = [kv_heads] * self.layers
        kinds = [
            {n for n, s in zip(kv_heads, sliding) if bool(s) == which} for which in (True, False)
        ]
        if any(len(kind) != 1 for kind in kinds):
            raise EngineError("layers of different sizes are not supported yet")
        wide, narrow = self.need("attention.key_length"), self.need("attention.key_length_swa")
        shared = [
            f"blk.{i}.attn_v.weight" not in self.tensors for i, s in enumerate(sliding) if not s
        ]
        if any(shared) != all(shared):
            raise EngineError("only some layers use their keys as values")
        cfg = {
            "layer_types": [("full", "sliding")[bool(s)] + "_attention" for s in sliding],
            "sliding_window": self.need("attention.sliding_window"),
            "head_dim": narrow,
            "global_head_dim": wide,
            "num_key_value_heads": kinds[0].pop(),
            "num_global_key_value_heads": kinds[1].pop(),
            "attention_k_eq_v": all(shared),
            "final_logit_softcapping": self.get("final_logit_softcapping"),
            "rope_parameters": {
                "full_attention": self._rope(wide),
                "sliding_attention": {
                    "rope_type": "default",
                    "rope_theta": self.get("rope.freq_base_swa", 10000.0),
                },
            },
        }
        if self.get("expert_count"):
            cfg |= {
                "enable_moe_block": True,
                "num_experts": self.need("expert_count"),
                "top_k_experts": self.need("expert_used_count"),
                "moe_intermediate_size": self.need("expert_feed_forward_length"),
            }
        return cfg

    # The weights

    def weights(self) -> Weights:
        """Finds every matrix, and reads the vectors."""
        w = Weights()
        gemma = {"gemma3": 3, "gemma4": 4}.get(self.kind, 0)
        self._add(w, "model.embed_tokens", "token_embd")
        if "output.weight" in self.tensors:
            self._add(w, "lm_head", "output")
        # Gemma 3 has the difference to 1 in its own files, and llama.cpp adds that 1.
        less = 1 if gemma == 3 else 0
        w.vectors["model.norm.weight"] = to_bfloat(self.vector("output_norm.weight") - less)
        for i in range(self.layers):
            p, own = f"model.layers.{i}.", f"blk.{i}."
            norms = GEMMA_NORMS if gemma else QWEN35_NORMS if self.kind[:6] == "qwen35" else NORMS
            for name, theirs in norms.items():
                if own + theirs in self.tensors:
                    w.vectors[p + name] = to_bfloat(self.vector(own + theirs) - less)
            if own + "attn_qkv.weight" in self.tensors:
                self._add_linear_attention(w, p + "linear_attn.", own)
            else:
                self._add_attention(w, p + "self_attn.", own)
            self._add_mlps(w, p, own, gemma)
        return w

    def _add(self, w: Weights, name: str, theirs: str, bits: int = 4, **moved):
        t = self._matrix(theirs)
        moved.setdefault("symmetric", t.type not in WITH_BIASES)
        w.matrices[name] = Matrix(t, max(bits, self._bits(theirs)), **moved)

    def _matrix(self, name: str) -> Tensor:
        t = self.tensors.get(name + ".weight")
        if t is None:
            raise EngineError(f"{self.path} has no {name}.weight")
        if t.type not in BLOCKS:
            kind = OTHER_TYPES.get(t.type, f"type {t.type}")
            raise EngineError(
                f"{name}.weight is in {kind}, which is not supported yet. Use a file with "
                "Q4_0, Q4_K, Q5_K, Q6_K or Q8_0, for example Q4_K_M"
            )
        return t

    def _bits(self, name: str) -> int:
        return 4 if self._matrix(name).type in FOUR_BITS else 8

    def _add_attention(self, w: Weights, p: str, own: str):
        names = {
            "q_proj": "attn_q",
            "k_proj": "attn_k",
            "v_proj": "attn_v",
            "o_proj": "attn_output",
        }
        for name, theirs in names.items():
            if name == "v_proj" and own + "attn_v.weight" not in self.tensors:
                continue  # the keys are also the values
            rows = None
            if self.kind == "llama" and name in ("q_proj", "k_proj"):
                rows = self._unrotated(name, self.tensors[own + theirs + ".weight"].shape[1])
            self._add(w, p + name, own + theirs, rows=rows)
            if own + theirs + ".bias" in self.tensors:
                w.vectors[p + name + ".bias"] = to_bfloat(self.vector(own + theirs + ".bias"))

    def _unrotated(self, name: str, size: int) -> np.ndarray:
        """llama.cpp rotates neighbours in a head of Llama, and the engine its two halves."""
        heads = self.need("attention.head_count")
        if name == "k_proj":
            heads = self.get("attention.head_count_kv") or heads
        rows = np.arange(size, dtype=np.int32).reshape(heads, size // heads // 2, 2)
        return rows.swapaxes(1, 2).reshape(-1)

    def _add_linear_attention(self, w: Weights, p: str, own: str):
        keys, values = self.need("ssm.group_count"), self.need("ssm.time_step_rank")
        # The value heads of one key follow each other here. In the file, the first ones of all
        # keys come first, then the second ones, and so on.
        heads = np.arange(values).reshape(values // keys, keys).T.reshape(-1)
        cells = (heads[:, None] * CELL + np.arange(CELL)).reshape(-1)
        before = 2 * keys * CELL  # queries and keys, which did not move
        rows = np.concatenate([np.arange(before), before + cells]).astype(np.int32)
        self._add(w, p + "in_proj_qkv", own + "attn_qkv", rows=rows)
        self._add(w, p + "in_proj_z", own + "attn_gate", rows=cells.astype(np.int32))
        self._add(w, p + "in_proj_a", own + "ssm_alpha", rows=heads.astype(np.int32))
        self._add(w, p + "in_proj_b", own + "ssm_beta", rows=heads.astype(np.int32))
        groups = CELL // GROUP
        columns = (heads[:, None] * groups + np.arange(groups)).reshape(-1).astype(np.int32)
        self._add(w, p + "out_proj", own + "ssm_out", columns=columns)
        taps = self.vector(own + "ssm_conv1d.weight").reshape(len(rows), -1)
        w.vectors[p + "conv1d.weight"] = to_bfloat(taps[rows])
        w.vectors[p + "norm.weight"] = to_bfloat(self.vector(own + "ssm_norm.weight"))
        speed = self.vector(own + "ssm_a")[heads]  # minus what the logarithm is taken of
        w.vectors[p + "A_log"] = to_bfloat(np.log(-speed))
        w.vectors[p + "dt_bias"] = to_bfloat(self.vector(own + "ssm_dt.bias")[heads])

    def _add_mlps(self, w: Weights, p: str, own: str, gemma: int):
        if own + "ffn_gate.weight" in self.tensors:
            for name in ("gate", "up", "down"):
                self._add(w, p + f"mlp.{name}_proj", own + f"ffn_{name}")
            self._pair(w, p + "mlp.")
        if own + "ffn_gate_shexp.weight" in self.tensors:  # one that every token goes through
            for name in ("gate", "up", "down"):
                self._add(w, p + f"mlp.shared_expert.{name}_proj", own + f"ffn_{name}_shexp")
            self._pair(w, p + "mlp.shared_expert.")
            self._add(w, p + "mlp.shared_expert_gate", own + "ffn_gate_inp_shexp")
        if own + "ffn_gate_inp.weight" not in self.tensors:
            return
        experts = p + ("experts.switch_glu." if gemma else "mlp.switch_mlp.")
        self._add(w, p + ("router.proj" if gemma else "mlp.gate"), own + "ffn_gate_inp")
        self._add(w, experts + "down_proj", own + "ffn_down_exps")
        if own + "ffn_gate_up_exps.weight" in self.tensors:  # both in one, for every expert
            _, both, count = self.tensors[own + "ffn_gate_up_exps.weight"].shape
            rows = np.arange(both * count, dtype=np.int32).reshape(count, 2, -1)
            self._add(
                w, experts + "gate_proj", own + "ffn_gate_up_exps", rows=rows[:, 0].reshape(-1)
            )
            self._add(w, experts + "up_proj", own + "ffn_gate_up_exps", rows=rows[:, 1].reshape(-1))
        else:  # the kernels read both at the same time, so they need the same bits
            bits = max(self._bits(own + f"ffn_{name}_exps") for name in ("gate", "up"))
            self._add(w, experts + "gate_proj", own + "ffn_gate_exps", bits)
            self._add(w, experts + "up_proj", own + "ffn_up_exps", bits)
        self._pair(w, experts)

    @staticmethod
    def _pair(w: Weights, prefix: str):
        """Some kernels read both matrices at the start of an MLP, so none or both have biases."""
        both = [w.matrices[prefix + name] for name in ("gate_proj", "up_proj")]
        symmetric = all(m.symmetric for m in both)
        for m in both:
            m.symmetric = symmetric

    # The tokenizer

    def tokenizer(self) -> tuple[str, dict, set[int]]:
        """Returns a tokenizer.json, a tokenizer_config.json, and the tokens that end an answer."""
        tokens = self._token_setting("tokens")
        kinds = self._token_setting("token_type", [NORMAL] * len(tokens))
        model = self._token_setting("model")
        add_bos = self._token_setting("add_bos_token", None)
        bos = self._token_setting("bos_token_id", None)
        eos = self._token_setting("eos_token_id", None)
        merges = self._token_setting("merges", None)
        if model == "gpt2":
            pre = self._token_setting("pre", "default")
            if pre not in PATTERNS:
                raise EngineError(
                    f"the tokenizer {pre!r} is not supported yet, only " + ", ".join(PATTERNS)
                )
            parts = _byte_level(PATTERNS[pre], pre in COMPOSED)
            parts["model"] |= {"ignore_merges": pre in WHOLE_WORDS}
            if add_bos is None:
                add_bos = pre in WHOLE_WORDS
        elif model in ("llama", "gemma4"):
            parts = _sentence_pieces(self._token_setting("add_space_prefix", model == "llama"))
            unknown = self._token_setting("unknown_token_id", None)
            if unknown is not None:
                parts["model"]["unk_token"] = tokens[unknown]
            if not merges:
                merges = merges_from_scores(tokens, self._token_setting("scores"), kinds)
            if add_bos is None:
                add_bos = True
        else:
            raise EngineError(f"tokenizers of the kind {model!r} are not supported yet")
        added = [i for i, kind in enumerate(kinds) if kind in (UNKNOWN, CONTROL, USER_DEFINED)]
        # Those have to be in the vocabulary too, or they would get new numbers.
        parts["model"]["vocab"] = {t: i for i, t in enumerate(tokens)}
        parts["model"]["merges"] = merges
        parts["added_tokens"] = [
            {
                "id": i,
                "content": tokens[i],
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": kinds[i] != USER_DEFINED,
            }
            for i in added
        ]
        if add_bos and bos is not None:
            sequence = {"Sequence": {"id": "A", "type_id": 0}}
            first = {"SpecialToken": {"id": tokens[bos], "type_id": 0}}
            parts["post_processor"] = {
                "type": "TemplateProcessing",
                "single": [first, sequence],
                "pair": [first, sequence, {"Sequence": {"id": "B", "type_id": 1}}],
                "special_tokens": {
                    tokens[bos]: {"id": tokens[bos], "ids": [bos], "tokens": [tokens[bos]]}
                },
            }
        config = {
            "bos_token": None if bos is None else tokens[bos],
            "eos_token": None if eos is None else tokens[eos],
            "chat_template": self.settings.get("tokenizer.chat_template"),
        }
        ends = {self._token_setting(f"{name}_token_id", None) for name in ("eos", "eot", "eom")}
        ends |= {i for i in added if tokens[i] in ENDS}
        return json.dumps(parts), config, ends - {None}

    def _token_setting(self, name: str, *default):
        name = f"tokenizer.ggml.{name}"
        if name not in self.settings and not default:
            raise EngineError(f"{self.path} has no {name}")
        return self.settings.get(name, *default)


NORMS = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
}
QWEN35_NORMS = NORMS | {"post_attention_layernorm.weight": "post_attention_norm.weight"}
GEMMA_NORMS = NORMS | {
    "post_attention_layernorm.weight": "post_attention_norm.weight",
    "pre_feedforward_layernorm.weight": "ffn_norm.weight",
    "post_feedforward_layernorm.weight": "post_ffw_norm.weight",
    "post_feedforward_layernorm_1.weight": "post_ffw_norm_1.weight",
    "post_feedforward_layernorm_2.weight": "post_ffw_norm_2.weight",
    "pre_feedforward_layernorm_2.weight": "pre_ffw_norm_2.weight",
    "layer_scalar": "layer_output_scale.weight",
    "router.scale": "ffn_gate_inp.scale",
    "router.per_expert_scale": "ffn_down_exps.scale",
}

# Kinds of tokens
NORMAL, UNKNOWN, CONTROL, USER_DEFINED = 1, 2, 3, 4

# The files only name how text is split into words before it becomes tokens.
_CONTRACTIONS = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
_REST = r"\s*[\r\n]+|\s+(?!\S)|\s+"
QWEN2 = _CONTRACTIONS + r"|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|" + _REST
QWEN35 = (
    _CONTRACTIONS
    + r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|"
    + _REST
)
LLAMA3 = QWEN2.replace(r"|\p{N}|", r"|\p{N}{1,3}|")
PATTERNS = {"qwen2": QWEN2, "qwen35": QWEN35, "llama-bpe": LLAMA3}
COMPOSED = ("qwen2", "qwen35")  # accents become part of their letters first
WHOLE_WORDS = ("llama-bpe",)  # a word that is a token stays whole, whatever the merges say

# Tokens that end an answer. A file only names one of them.
ENDS = {"<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|eom_id|>", "<|end_of_text|>", "</s>"}
ENDS |= {"<eos>", "<end_of_turn>", "<turn|>", "<|tool_response>"}


def _byte_level(pattern: str, composed: bool) -> dict:
    level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False}
    level["use_regex"] = False
    split = {
        "type": "Split",
        "pattern": {"Regex": pattern},
        "behavior": "Isolated",
        "invert": False,
    }
    return {
        "version": "1.0",
        "normalizer": {"type": "NFC"} if composed else None,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [split, level]},
        "post_processor": level,
        "decoder": level,
        "model": {"type": "BPE"},
    }


def _sentence_pieces(prefix: bool) -> dict:
    """prefix is whether a text gets a space before its first word."""
    space = {"type": "Replace", "pattern": {"String": "▁"}, "content": " "}
    decoders = [space, {"type": "ByteFallback"}, {"type": "Fuse"}]
    if prefix:
        decoders.append({"type": "Strip", "content": " ", "start": 1, "stop": 0})
        normalizer, split = (
            None,
            {
                "type": "Metaspace",
                "replacement": "▁",
                "prepend_scheme": "first",
                "split": False,
            },
        )
    else:
        normalizer = {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
        split = None
    return {
        "version": "1.0",
        "normalizer": normalizer,
        "pre_tokenizer": split,
        "decoder": {"type": "Sequence", "decoders": decoders},
        "model": {"type": "BPE", "fuse_unk": True, "byte_fallback": True},
    }


def merges_from_scores(tokens: list[str], scores: list[float], kinds: list[int]) -> list:
    """SentencePiece joins the two neighbours that make the token with the best score. Returns
    every such pair, the best ones first."""
    ids = {t: i for i, (t, kind) in enumerate(zip(tokens, kinds)) if kind in (NORMAL, USER_DEFINED)}
    found = []
    for token, i in ids.items():
        pairs = [(token[:cut], token[cut:]) for cut in range(1, len(token))]
        pairs = [(ids[a], ids[b], a, b) for a, b in pairs if a in ids and b in ids]
        found += [(-scores[i], i, *pair) for pair in sorted(pairs)]
    found.sort(key=lambda pair: pair[:2])
    return [[a, b] for *_, a, b in found]


# Finding files

_PART = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def parts(path: Path) -> list[Path]:
    """All files of a model that is split, given any of them."""
    match = _PART.search(path.name)
    if not match:
        return [path]
    stem, count = path.name[: match.start()], int(match[2])
    all = [path.with_name(f"{stem}-{i + 1:05}-of-{count:05}.gguf") for i in range(count)]
    missing = [p.name for p in all if not p.exists()]
    if missing:
        raise EngineError(f"{path.parent} has no {', '.join(missing)}")
    return all


def choose(names: list[str], wanted: str = "") -> list[str]:
    """Picks a model among GGUF files, by a part of the name such as Q4_K_M. Returns its files."""
    models = {}
    for name in sorted(names):
        stem = _PART.sub("", name).removesuffix(".gguf")
        last = stem.rsplit("/", 1)[-1].lower()
        if name.endswith(".gguf") and not last.startswith(("mmproj", "mtp-", "imatrix")):
            models.setdefault(stem, []).append(name)
    if not models:
        raise EngineError("there are no models in GGUF format")
    if not wanted and len(models) == 1:
        return next(iter(models.values()))
    for want in [wanted] if wanted else ["Q4_K_M", "Q4_0"]:
        found = [s for s in models if re.search(rf"(^|[-._/]){re.escape(want)}$", s, re.IGNORECASE)]
        if len(found) > 1:  # some have a second version with another mix, such as UD-Q4_K_M
            found = [s for s in found if "-UD-" not in s] or found
        if len(found) == 1:
            return models[found[0]]
    raise EngineError(
        (f"no single model matches {wanted!r}. " if wanted else "there are several models. ")
        + "Add one of these after a colon: "
        + ", ".join(s.rsplit("/", 1)[-1] for s in models)
    )
