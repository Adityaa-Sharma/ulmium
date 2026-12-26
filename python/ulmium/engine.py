"""Loads a checkpoint and drives the Metal engine through its C interface."""

import ctypes as C
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
BLOCK_TOKENS = 32
MAX_IN_FLIGHT = 3  # ULM_SLOTS
MIN_CONTEXT = 256  # with less than this, a model does not load on its own
GB = 2**30


class Attention(C.Structure):
    _fields_ = [(name, C.c_int32) for name in "kv_heads head_dim window shared_values".split()]


class Config(C.Structure):
    _fields_ = (
        [("attention", Attention * 2)]
        + [
            (name, C.c_int32)
            for name in (
                "kinds vocab dim hidden layers heads bits group qk_norm bfloat block_tokens "
                "blocks max_blocks max_tokens max_outputs tensor int8 experts chosen "
                "expert_hidden router_bits gemma"
            ).split()
        ]
        + [("eps", C.c_float), ("softcap", C.c_float)]
    )


class EngineError(RuntimeError):
    pass


def _library():
    path = HERE / "libengine.dylib"
    if not path.exists():
        raise EngineError("the Metal engine is not built: run `pip install -e .` on a Mac")
    lib = C.CDLL(str(path))
    p, i, s = C.c_void_p, C.c_int, C.c_char_p
    for name, result, args in [
        ("ulm_error", s, []),
        ("ulm_create", p, [C.POINTER(Config), s, p, p]),
        ("ulm_destroy", None, [p]),
        ("ulm_add_file", i, [p, s, C.c_uint64]),
        ("ulm_set_tensor", i, [p, s, i, C.c_uint64, C.c_uint64]),
        ("ulm_finalize", i, [p]),
        ("ulm_submit", i, [p, i, p, p, p, i, p, i, p, p, i, p]),
        ("ulm_wait", i, [p, i, p, C.POINTER(C.c_double)]),
        ("ulm_logits", p, [p, i]),
        ("ulm_hidden", p, [p, i]),
        ("ulm_multiply", i, [p, s, p, i, p]),
        ("ulm_uses_tensor", i, [p]),
        ("ulm_uses_int8", i, [p]),
        ("ulm_has_accelerators", i, [p]),
        ("ulm_device_name", s, [p]),
        ("ulm_memory_budget", C.c_uint64, []),
    ]:
        f = getattr(lib, name)
        f.restype, f.argtypes = result, args
    return lib


def attention_kinds(cfg: dict) -> tuple[list[str], list[Attention], list[int]]:
    """Returns the names of a model's kinds of attention, their sizes, and each layer's kind."""
    heads = cfg["num_attention_heads"]
    layers = cfg.get("layer_types") or ["full_attention"] * cfg["num_hidden_layers"]
    if len(layers) != cfg["num_hidden_layers"]:
        raise EngineError(f"{len(layers)} layer types for {cfg['num_hidden_layers']} layers")
    names, kinds = list(dict.fromkeys(layers)), []
    for name in names:
        kv_heads = cfg.get("num_key_value_heads") or heads
        head_dim = cfg.get("head_dim") or cfg["hidden_size"] // heads
        window, shared = 0, False
        if name == "full_attention":
            kv_heads = cfg.get("num_global_key_value_heads") or kv_heads
            head_dim = cfg.get("global_head_dim") or head_dim
            shared = bool(cfg.get("attention_k_eq_v"))
        elif name == "sliding_attention":
            window = cfg.get("sliding_window") or 0
            if window < 1:
                raise EngineError("sliding_attention layers need a sliding_window")
        else:
            raise EngineError(f"unsupported layer type: {name}")
        if head_dim % 32 or heads % kv_heads:
            raise EngineError(
                f"{heads} heads of {head_dim} with {kv_heads} KV heads are not supported: the "
                "size must be a multiple of 32, and the heads one of the KV heads"
            )
        kinds.append(Attention(kv_heads, head_dim, window, shared))
    return names, kinds, [names.index(name) for name in layers]


def inverse_frequencies(cfg: dict, head_dim: int, layer_type: str = "") -> np.ndarray:
    rope = cfg.get("rope_scaling") or cfg.get("rope_parameters") or {}
    if layer_type in rope:  # every kind of attention has its own
        rope = rope[layer_type]
        theta = rope.get("rope_theta") or 10000.0
    else:
        theta = cfg.get("rope_theta") or rope.get("rope_theta") or 10000.0
    freq = 1.0 / theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)
    kind = rope.get("rope_type") or rope.get("type") or "default"
    if kind == "llama3":
        old = rope["original_max_position_embeddings"]
        low, high = rope["low_freq_factor"], rope["high_freq_factor"]
        wavelength = 2 * math.pi / freq
        blend = np.clip((old / wavelength - low) / (high - low), 0, 1)
        freq = (1 - blend) * freq / rope["factor"] + blend * freq
    elif kind == "linear":
        freq = freq / rope["factor"]
    elif kind == "proportional":  # only the first elements of a head are rotated
        freq = freq / rope.get("factor", 1.0)
        freq[int(rope.get("partial_rotary_factor", 1.0) * head_dim) // 2 :] = 0
    elif kind != "default":
        raise EngineError(f"unsupported rope scaling: {kind}")
    return freq.astype(np.float32)


def scratch_bytes(c: Config) -> int:
    """How much the engine allocates besides the weights, their tables and the KV cache."""
    rows, outputs = c.max_tokens + 64, c.max_outputs + 32  # both are rounded up
    kinds = c.attention[: c.kinds]
    q = c.heads * max(a.head_dim for a in kinds)
    kv = max(a.kv_heads * a.head_dim for a in kinds)
    widest = max(c.dim, c.hidden, q)
    half = 3 * c.dim + 3 * q + 2 * kv + MAX_IN_FLIGHT * c.dim
    rounding = widest + 12 * widest // c.group
    step = rows * (28 + 4 * c.max_blocks) + 2 * outputs * c.vocab
    mlp = rows * (4 * c.hidden + 8 * c.hidden // c.group)
    if c.experts:
        pairs = rows * c.chosen  # of a token and an expert
        inner = pairs + 64 * c.experts
        mlp += pairs * (2 * c.dim + 8) + rows * 2 * c.experts
        mlp += inner * (4 + 2 * c.expert_hidden + 8 * c.expert_hidden // c.group)
        if c.hidden:  # both kinds of MLP at once, so not in the same memory
            mlp += rows * (7 * c.dim + 12 * c.dim // c.group)
    return rows * (2 * half + rounding) + mlp + 2 * outputs * c.dim + MAX_IN_FLIGHT * step


def plan_memory(room: int, tables: int, block: int, context: int, seqs: int, kv: int | None):
    """Splits what the weights leave free between the KV cache and the 8-bit tables.

    room, tables, block (one KV block) and kv (the size asked for) are in bytes. Returns
    the KV blocks, the context they leave, and whether the tables fit.
    """
    most = math.ceil(context / BLOCK_TOKENS)
    if kv is not None:
        return kv // block, context, tables <= room - kv
    # A whole context is worth more than faster prompts.
    int8 = tables <= room - block * most
    free = room - tables if int8 else room
    blocks = max(0, min(free, 4 * GB, block * most * seqs) // block)
    return blocks, min(context, blocks * BLOCK_TOKENS), int8


def router_bits(quant: dict) -> int:
    """The matrices that pick the experts may have more bits than the rest of the model."""
    others = {name: v for name, v in quant.items() if isinstance(v, dict)}
    if not others:
        return quant["bits"]
    kinds = {(v.get("bits"), v.get("group_size"), v.get("mode", "affine")) for v in others.values()}
    group = quant["group_size"]
    if kinds not in ({(4, group, "affine")}, {(8, group, "affine")}) or not all(
        name.endswith((".mlp.gate", ".router.proj")) for name in others
    ):
        raise EngineError("mixed quantization is only supported for routers")
    return kinds.pop()[0]


def read_header(path: Path) -> tuple[dict, int]:
    """Returns a safetensors header and the offset of its tensor data."""
    with open(path, "rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    return header, 8 + size


class Model:
    """A quantized Llama, Qwen3 or Gemma 4 checkpoint in the MLX safetensors format."""

    def __init__(
        self,
        path: str | Path,
        max_context: int = 8192,
        max_seqs: int = 32,
        max_tokens: int = 1024,
        kv_gb: float | None = None,
        tensor: bool = True,
        int8: bool = True,
    ):
        """tensor=False keeps to the kernels for GPUs without neural accelerators.

        int8 rounds activations to 8 bits in steps of more than 32 tokens, which only the
        accelerators can do. Prompts are read faster, with slightly different results.
        """
        self._handle = None
        path = Path(path)
        cfg = json.loads((path / "config.json").read_text())
        # Models that also read images describe their text part separately, and name its
        # tensors like this.
        prefix = "language_model." if "text_config" in cfg else ""
        cfg |= cfg.get("text_config", {})
        kind = cfg.get("model_type")
        if kind not in ("llama", "qwen3", "qwen3_moe", "gemma4_text"):
            raise EngineError(
                f"unsupported model type {kind!r}: this version runs llama, qwen3, qwen3_moe "
                "and gemma4"
            )
        if cfg.get("attention_bias") or cfg.get("mlp_bias"):
            raise EngineError("models with bias terms are not supported yet")
        if cfg.get("use_sliding_window"):
            raise EngineError("sliding window attention is not supported yet")
        quant = cfg.get("quantization") or cfg.get("quantization_config") or {}
        bits, group = quant.get("bits"), quant.get("group_size")
        if bits not in (4, 8) or group not in (32, 64) or quant.get("mode", "affine") != "affine":
            raise EngineError(
                "the checkpoint must be 4-bit or 8-bit MLX affine quantized, for example "
                "mlx-community/Qwen3-0.6B-4bit"
            )

        heads = cfg["num_attention_heads"]
        names, kinds, layer_kinds = attention_kinds(cfg)
        dim, hidden, vocab = cfg["hidden_size"], cfg["intermediate_size"], cfg["vocab_size"]
        experts = chosen = 0
        if kind == "qwen3_moe":
            hidden = 0
            experts, chosen = cfg["num_experts"], cfg["num_experts_per_tok"]
            if cfg.get("mlp_only_layers") or cfg.get("decoder_sparse_step", 1) != 1:
                raise EngineError("layers without experts among others are not supported yet")
            if not cfg.get("norm_topk_prob"):
                raise EngineError("norm_topk_prob=false is not supported yet")
        gemma = kind == "gemma4_text"
        if gemma:
            if cfg.get("hidden_size_per_layer_input") or cfg.get("num_kv_shared_layers"):
                raise EngineError("the smallest Gemma 4 models (E2B, E4B) are not supported yet")
            if cfg.get("enable_moe_block"):  # beside a plain MLP
                experts, chosen = cfg["num_experts"], cfg["top_k_experts"]
        if experts and (experts > 256 or not 1 <= chosen <= min(8, experts)):
            raise EngineError(f"{chosen} of {experts} experts per token are not supported yet")
        expert_hidden = cfg["moe_intermediate_size"] if experts else 0
        for name, size, by in [
            ("hidden_size", dim, 64),
            ("intermediate_size", hidden, 64),
            ("moe_intermediate_size", expert_hidden, 64),
            ("num_experts", experts, 8),
        ]:
            if size % by:
                raise EngineError(f"{name}={size} is not supported, it must be a multiple of {by}")
        # Some embedding models have a vocabulary our output kernels cannot handle.
        # They have no use for the output layer, so they load without it.
        self.can_generate = vocab % 8 == 0
        pooling = path / "1_Pooling" / "config.json"  # from sentence-transformers
        self.can_embed = not pooling.exists() or bool(
            json.loads(pooling.read_text()).get("pooling_mode_lasttoken")
        )

        files = sorted(path.glob("model*.safetensors"))
        if not files:
            raise EngineError(f"no safetensors files in {path}")
        headers = [read_header(f) for f in files]
        headers = [
            ({k.removeprefix(prefix): v for k, v in h.items() if k.startswith(prefix)}, start)
            for h, start in headers
        ]
        tensors = {k: v for h, _ in headers for k, v in h.items()}
        types = {v["dtype"] for k, v in tensors.items() if "scal" in k or "norm" in k}
        if types not in ({"BF16"}, {"F16"}):
            raise EngineError(f"unsupported scale types {sorted(types)}")
        attention = [kinds[i] for i in layer_kinds]

        lib = self._lib = _library()
        self.max_context = min(max_context, cfg.get("max_position_embeddings") or max_context)
        block_bytes = 4 * BLOCK_TOKENS * sum(a.kv_heads * a.head_dim for a in attention)
        self.bfloat = types == {"BF16"}
        self.config = Config(
            attention=(Attention * 2)(*kinds),
            kinds=len(kinds),
            vocab=vocab,
            dim=dim,
            hidden=hidden,
            layers=cfg["num_hidden_layers"],
            heads=heads,
            bits=bits,
            group=group,
            qk_norm=kind != "llama",
            bfloat=self.bfloat,
            block_tokens=BLOCK_TOKENS,
            max_blocks=math.ceil(self.max_context / BLOCK_TOKENS),
            max_tokens=max_tokens,
            max_outputs=max_seqs,
            tensor=tensor,
            int8=int8,
            experts=experts,
            chosen=chosen,
            expert_hidden=expert_hidden,
            router_bits=router_bits(quant),
            gemma=gemma,
            eps=cfg["rms_norm_eps"],
            softcap=(gemma and cfg.get("final_logit_softcapping")) or 0,
        )
        weights = sum(v["data_offsets"][1] - v["data_offsets"][0] for v in tensors.values())
        tables = 0
        if tensor and int8 and bits == 4 and group == 64:
            # Those of the experts take the place of their scales and biases.
            tables = 4 * sum(
                math.prod(v["shape"])
                for k, v in tensors.items()
                if k.startswith("model.layers.")
                and k.endswith("_proj.scales")
                and ".switch_" not in k
            )
        self._plan(weights, tables, block_bytes, max_seqs, kv_gb)
        source = (HERE / "kernels.metal").read_bytes()
        freq = np.concatenate(
            [inverse_frequencies(cfg, a.head_dim, name) for name, a in zip(names, kinds)]
        )
        self._handle = lib.ulm_create(
            C.byref(self.config),
            source,
            (C.c_int32 * len(layer_kinds))(*layer_kinds),
            freq.ctypes.data,
        )
        if not self._handle:
            raise EngineError(lib.ulm_error().decode())
        for file, (header, start) in zip(files, headers):
            index = self._check(lib.ulm_add_file(self._handle, str(file).encode(), start))
            for name, info in header.items():
                first, last = info["data_offsets"]
                self._check(
                    lib.ulm_set_tensor(self._handle, name.encode(), index, first, last - first)
                )
        self._check(lib.ulm_finalize(self._handle))
        self.device = lib.ulm_device_name(self._handle).decode()
        self.uses_tensor = bool(lib.ulm_uses_tensor(self._handle))
        self.uses_int8 = bool(lib.ulm_uses_int8(self._handle))
        self.has_accelerators = bool(lib.ulm_has_accelerators(self._handle))

    def _plan(self, weights, tables, block_bytes, max_seqs, kv_gb):
        """Sizes the KV cache, and says what had to give if the model is large."""
        c, asked = self.config, self.max_context
        budget = self._lib.ulm_memory_budget()
        # Other programs draw with the GPU too, so they keep a tenth.
        room = budget * 9 // 10 - weights - scratch_bytes(c)
        kv = None if kv_gb is None else int(kv_gb * GB)
        c.blocks, self.max_context, fits = plan_memory(
            room, tables, block_bytes, asked, max_seqs, kv
        )
        if kv is None and self.max_context < min(asked, MIN_CONTEXT):
            raise EngineError(
                f"this model is too large: its weights take {weights / GB:.1f} GB, and the GPU "
                f"should use at most {budget * 0.9 / GB:.1f} GB"
            )
        if kv is not None and c.blocks < c.max_blocks:
            raise EngineError(
                f"the KV cache fits {c.blocks * BLOCK_TOKENS} tokens but the context is "
                f"{asked}: lower the context or raise the KV size"
            )
        c.max_blocks = math.ceil(self.max_context / BLOCK_TOKENS)
        if not fits:
            c.int8 = False
            print(
                f"ulmium: no room for the tables of the 8-bit prompt kernels ({tables / GB:.1f} GB), "
                "using the 16-bit ones",
                file=sys.stderr,
            )
        if self.max_context < asked:
            print(
                f"ulmium: memory for {self.max_context} tokens of context, not {asked}",
                file=sys.stderr,
            )

    def _check(self, code: int) -> int:
        if code < 0:
            raise EngineError(self._lib.ulm_error().decode())
        return code

    def submit(
        self, tokens, pos, seq, tables, out_rows, temperatures, seeds, hidden_rows=()
    ) -> int:
        """Submits a step and returns its slot. See ulm_submit for the arguments."""
        arrays = [np.ascontiguousarray(a, dtype=np.int32) for a in (tokens, pos, seq, tables)]
        rows = np.asarray(out_rows, dtype=np.int32)
        hidden = np.asarray(hidden_rows, dtype=np.int32)
        samples = np.empty(len(rows), dtype=[("temperature", "f4"), ("seed", "u4")])
        samples["temperature"], samples["seed"] = temperatures, seeds
        tokens, pos, seq, tables = arrays
        if not len(tokens) == len(pos) == len(seq) or tables.shape[1:] != (self.config.max_blocks,):
            raise ValueError("step arrays do not match")
        return self._check(
            self._lib.ulm_submit(
                self._handle,
                len(tokens),
                tokens.ctypes.data,
                pos.ctypes.data,
                seq.ctypes.data,
                len(tables),
                tables.ctypes.data,
                len(rows),
                rows.ctypes.data,
                samples.ctypes.data,
                len(hidden),
                hidden.ctypes.data,
            )
        )

    def wait(self, slot: int, n_out: int) -> tuple[list[int], float]:
        """Returns a step's sampled tokens and its GPU time in seconds."""
        out = np.empty(max(n_out, 1), dtype=np.int32)
        seconds = C.c_double()
        self._check(self._lib.ulm_wait(self._handle, slot, out.ctypes.data, C.byref(seconds)))
        return out[:n_out].tolist(), seconds.value

    def logits(self, slot: int, row: int) -> np.ndarray:
        """Copies one row of a finished step's logits as float32."""
        c = self.config
        out = self._read(self._lib.ulm_logits(self._handle, slot), row, 1, c.vocab)[0]
        return c.softcap * np.tanh(out / c.softcap) if c.softcap else out

    def hidden(self, slot: int, rows: int) -> np.ndarray:
        """Copies the hidden states that a finished step kept, as float32."""
        return self._read(self._lib.ulm_hidden(self._handle, slot), 0, rows, self.config.dim)

    def _read(self, address: int, first: int, rows: int, width: int) -> np.ndarray:
        raw = (C.c_uint16 * (rows * width)).from_address(address + first * width * 2)
        raw = np.ctypeslib.as_array(raw).reshape(rows, width)
        if self.bfloat:
            return (raw.astype(np.uint32) << 16).view(np.float32)
        return raw.view(np.float16).astype(np.float32)

    def close(self):
        if self._handle:
            self._lib.ulm_destroy(self._handle)
            self._handle = None

    def __del__(self):
        self.close()
