"""Loads a checkpoint and drives the Metal engine through its C interface."""

import ctypes as C
import json
import math
import sys
from pathlib import Path

import numpy as np

from . import gguf
from .errors import EngineError
from .ngrams import Ngrams

HERE = Path(__file__).parent
BLOCK_TOKENS = 32
ULM_SLOTS = 3  # steps that can be in flight
FIRST_BLOCKS = 64  # of the KV cache when a model loads
MIN_CONTEXT = 256  # with less than this, a model does not load on its own
CELL, TAPS = 128, 4  # the size of a head in linear attention, and of its convolution
# Tokens with notes that wait to go into a state, and inputs that it keeps. See kernels.metal.
NOTES, RING = 23, 11
FEW = 8  # tokens of a sequence in a step that the next one can take back, but for the first
KEPT_STATES = 4  # for the starts of later requests, if there is room
TABLES, NGRAM = 32, 4  # that a layer can look up at most, and how many tokens for a row
POOL, INDEX_DIM = 4, 128  # tokens per group, and head size, of selective attention
BEST, SOURCES = 16, 8  # tokens that a trained guesser suggests, and layers it may read, at most
GB = 2**30


class Attention(C.Structure):
    _fields_ = [
        (name, C.c_int32) for name in "kv_heads head_dim window shared_values rotary".split()
    ]


class GuesserConfig(C.Structure):
    _fields_ = [
        ("layers", C.c_int32),
        ("attention", Attention),
        *((name, C.c_int32) for name in "heads hidden block mask rank sources".split()),
        ("source", C.c_int32 * SOURCES),
    ]


class Lookup(C.Structure):
    _fields_ = [
        *((name, C.c_int32) for name in "layer size each width end".split()),
        ("factor", C.c_uint64 * NGRAM),
        ("rows", C.c_int64 * TABLES),
    ]

    @property
    def tables(self) -> int:
        return (self.size - 1) * self.each if self.size else 0


class Config(C.Structure):
    _fields_ = (
        [("attention", Attention * 2)]
        + [
            (name, C.c_int32)
            for name in (
                "kinds vocab dim hidden layers heads bits group qk_norm bfloat bias block_tokens "
                "blocks max_blocks max_tokens max_outputs tensor int8 experts chosen "
                "expert_hidden other_bits gemma gpt_oss gated delta_keys delta_values delta_sigmoid states "
                "dense_router streams squeezed index_heads index_most shared shared_hidden layer_input"
            ).split()
        ]
        + [(name, C.c_float) for name in ("eps", "softcap", "score_scale")]
        + [("guesser", GuesserConfig), ("lookup", Lookup)]
    )

    @property
    def exact(self) -> bool:
        """Whether steps of up to 8 tokens of a sequence round like single ones, not only of 6."""
        return self.bits == 4 and self.group == 64 and not self.experts and self.states > 0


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
        ("ulm_set_data", i, [p, s, p, C.c_uint64]),
        ("ulm_set_ggml", i, [p, s, i, C.c_uint64, i, i, i, p, p, i, i]),
        ("ulm_set_ggml_table", i, [p, s, i, C.c_uint64, i, i, C.c_uint64, C.c_uint64]),
        ("ulm_finalize", i, [p]),
        ("ulm_grow", i, [p, i]),
        ("ulm_submit", i, [p, i, p, p, p, i, p, i, p, p, i, p, p, i, p, p, p, p, p]),
        ("ulm_wait", i, [p, i, p, C.POINTER(C.c_double)]),
        ("ulm_guess", i, [p, i, i, p, i, i, p, p, p, C.POINTER(C.c_double)]),
        ("ulm_logits", p, [p, i]),
        ("ulm_hidden", p, [p, i]),
        ("ulm_set_trace", i, [p, i]),
        ("ulm_trace", p, [p]),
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
    """Returns the names of a model's kinds of attention, their sizes, and each layer's kind.

    That is -1 for linear attention, which has no such sizes.
    """
    heads = cfg["num_attention_heads"]
    layers = cfg.get("layer_types") or ["full_attention"] * cfg["num_hidden_layers"]
    if len(layers) != cfg["num_hidden_layers"]:
        raise EngineError(f"{len(layers)} layer types for {cfg['num_hidden_layers']} layers")
    names, kinds = [n for n in dict.fromkeys(layers) if n != "linear_attention"], []
    if not names:
        raise EngineError("models with nothing but linear attention are not supported yet")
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
        rope, _ = rope_settings(cfg, name)
        kinds.append(Attention(kv_heads, head_dim, window, shared, rotary_size(rope, head_dim)))
    return names, kinds, [names.index(n) if n in names else -1 for n in layers]


def gemma3_config(cfg: dict) -> dict:
    """Adds what a Gemma 3 config leaves out, in the names that later models use."""
    defaults = {
        "head_dim": 256,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "vocab_size": 262208,
        "max_position_embeddings": 131072,
        "rms_norm_eps": 1e-6,
        "query_pre_attn_scalar": 256,
        "sliding_window": 4096,
    }
    cfg = defaults | cfg
    every = cfg.get("sliding_window_pattern") or 6  # one in so many layers sees all tokens
    cfg.setdefault(
        "layer_types",
        [
            "sliding_attention" if (i + 1) % every else "full_attention"
            for i in range(cfg["num_hidden_layers"])
        ],
    )
    if "full_attention" not in (cfg.get("rope_parameters") or {}):
        cfg["rope_parameters"] = {
            "full_attention": {"rope_type": "default"}
            | (cfg.get("rope_scaling") or {})
            | {"rope_theta": cfg.get("rope_theta") or 1000000.0},
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": cfg.get("rope_local_base_freq") or 10000.0,
            },
        }
    cfg["rope_scaling"] = None  # it is for some layers only
    return cfg


def rope_settings(cfg: dict, layer_type: str = "") -> tuple[dict, float]:
    """Returns how a type of layer rotates its heads, and the base of the frequencies."""
    rope = cfg.get("rope_scaling") or cfg.get("rope_parameters") or {}
    if layer_type in rope:  # every kind of attention has its own
        return rope[layer_type], rope[layer_type].get("rope_theta") or 10000.0
    return rope, cfg.get("rope_theta") or rope.get("rope_theta") or 10000.0


def rope_type(rope: dict) -> str:
    return rope.get("rope_type") or rope.get("type") or "default"


def rotary_size(rope: dict, head_dim: int) -> int:
    """How many elements of a head are rotated, from the first one on."""
    if rope_type(rope) != "default":
        return head_dim
    size = int(rope.get("partial_rotary_factor", 1.0) * head_dim)
    if size < 2 or size % 2:
        raise EngineError(f"cannot rotate {size} of {head_dim} elements")
    return size


def inverse_frequencies(cfg: dict, head_dim: int, layer_type: str = "") -> np.ndarray:
    rope, theta = rope_settings(cfg, layer_type)
    kind, size = rope_type(rope), rotary_size(rope, head_dim)
    freq = np.zeros(head_dim // 2)
    freq[: size // 2] = 1.0 / theta ** (np.arange(0, size, 2) / size)
    if kind == "llama3":
        old = rope["original_max_position_embeddings"]
        low, high = rope["low_freq_factor"], rope["high_freq_factor"]
        wavelength = 2 * math.pi / freq
        blend = np.clip((old / wavelength - low) / (high - low), 0, 1)
        freq = (1 - blend) * freq / rope["factor"] + blend * freq
    elif kind == "linear":
        freq = freq / rope["factor"]
    elif kind == "yarn":  # slow elements turn even slower, fast ones do not, and some are between
        old = rope["original_max_position_embeddings"]
        turns = [rope.get("beta_fast") or 32, rope.get("beta_slow") or 1]  # in the old context
        low, high = (
            head_dim * math.log(old / (t * 2 * math.pi)) / (2 * math.log(theta)) for t in turns
        )
        if rope.get("truncate", True):
            low, high = math.floor(low), math.ceil(high)
        low, high = max(low, 0), min(high, head_dim - 1)
        blend = np.clip((np.arange(head_dim // 2) - low) / max(high - low, 0.001), 0, 1)
        freq = (1 - blend) * freq + blend * freq / rope["factor"]
    elif kind == "proportional":  # only the first elements of a head are rotated
        freq = freq / rope.get("factor", 1.0)
        freq[int(rope.get("partial_rotary_factor", 1.0) * head_dim) // 2 :] = 0
    elif kind == "divided":  # what GGUF files have instead of any of these
        freq = freq / np.array(rope["by"])
    elif kind != "default":
        raise EngineError(f"unsupported rope scaling: {kind}")
    return freq.astype(np.float32)


def yarn_scale(cfg: dict) -> float:
    """YaRN makes queries and keys larger when it rotates them. This is by how much."""
    rope, _ = rope_settings(cfg)
    if rope_type(rope) != "yarn":
        return 1.0
    if rope.get("mscale") or rope.get("mscale_all_dim"):
        raise EngineError("YaRN with an mscale is not supported yet")
    return rope.get("attention_factor") or 0.1 * math.log(max(rope["factor"], 1)) + 1


def gpt_oss_config(cfg: dict) -> tuple[dict, dict]:
    """Checks what the kernels take for granted in gpt-oss. Returns its config in the names of
    other models, and how all but the experts are quantized."""
    quant = cfg.get("quantization") or cfg.get("quantization_config") or {}
    others = [{"mode": "affine"} | v for v in quant.values() if isinstance(v, dict)]
    known = [
        ("quantization", (quant.get("mode"), quant.get("bits")) == ("mxfp4", 4)),
        ("quantization group", quant.get("group_size") == 32),
        ("attention_bias", cfg.get("attention_bias", True)),
        ("swiglu_limit", cfg.get("swiglu_limit", 7.0) == 7.0),
        ("hidden_act", cfg.get("hidden_act", "silu") == "silu"),
    ]
    for name, fits in known:
        if not fits:
            raise EngineError(
                f"gpt-oss with this {name} is not supported yet, but for example "
                "mlx-community/gpt-oss-20b-MXFP4-Q8 is"
            )
    if not others or any(v != others[0] for v in others):
        raise EngineError("all matrices of gpt-oss besides the experts need the same quantization")
    names = {
        "num_experts": cfg["num_local_experts"],
        "moe_intermediate_size": cfg["intermediate_size"],
        "norm_topk_prob": True,
        "attention_bias": False,  # the kernels know about it
    }
    return cfg | names, others[0]


def guesser_config(path: Path, model: Config) -> tuple[GuesserConfig, dict]:
    """Reads the config of a trained guesser (DFlash 2), and checks that it is for a model."""
    cfg = json.loads((path / "config.json").read_text())
    if not is_trained_guesser(cfg):
        raise EngineError(f"{path} is not a trained guesser that this version can run")
    own = cfg["dflash_config"]
    names, kinds, _ = attention_kinds(cfg)
    layers, sources = cfg["num_hidden_layers"], own["target_layer_ids"]
    same = [
        ("num_target_layers", cfg.get("num_target_layers", model.layers), model.layers),
        ("hidden_size", cfg["hidden_size"], model.dim),
        ("vocab_size", cfg["vocab_size"], model.vocab),
    ]
    for name, its, ours in same:
        if its != ours:
            raise EngineError(f"the guesser is for another model: {name} is {its}, not {ours}")
    # What the kernels take for granted.
    known = [
        ("rms_norm_eps", math.isclose(cfg["rms_norm_eps"], model.eps, rel_tol=1e-5)),
        ("dtype", model.bfloat and cfg.get("dtype") == "bfloat16"),
        ("layer_types", len(kinds) == 1),
        ("is_causal", cfg.get("is_causal") is False),
        ("hidden_act", cfg.get("hidden_act", "silu") == "silu"),
        ("attention_bias", not cfg.get("attention_bias")),
        ("conv_kernel_size", own.get("conv_kernel_size") == 2),
        ("conv_group_size", own.get("conv_group_size") == 16),
        ("selector_top_k", own.get("selector_top_k") == BEST),
        ("target_layer_ids", 0 < len(sources) <= SOURCES and max(sources) < model.layers - 1),
        ("block_size", 2 <= own["block_size"] <= 32),
        ("final_logit_softcapping", not own.get("final_logit_softcapping")),
        ("input_embedding_scale", own.get("input_embedding_scale", 1) == 1),
        ("output_multiplier", own.get("output_multiplier", 1) == 1),
        ("quantization group", model.group == 64 and not model.gemma),
        ("kind of model", model.qk_norm and model.streams == 1),
        ("rope scaling", yarn_scale(cfg) == 1),
        ("sizes", cfg["intermediate_size"] % 64 == 0 and own["selector_rank"] % 64 == 0),
    ]
    for name, fits in known:
        if not fits:
            raise EngineError(f"a guesser with this {name} is not supported yet")
    config = GuesserConfig(
        layers=layers,
        attention=kinds[0],
        heads=cfg["num_attention_heads"],
        hidden=cfg["intermediate_size"],
        block=own["block_size"],
        mask=own["mask_token_id"],
        rank=own["selector_rank"],
        sources=len(sources),
        source=(C.c_int32 * SOURCES)(*sources),
    )
    return config, inverse_frequencies(cfg, kinds[0].head_dim, names[0])


def is_trained_guesser(cfg: dict) -> bool:
    return "DFlash2DraftModel" in (cfg.get("architectures") or [])


def scratch_bytes(c: Config) -> int:
    """How much the engine allocates besides the weights, their tables and the KV cache."""
    rows, outputs = c.max_tokens + 64, c.max_outputs + 32  # both are rounded up
    kinds, g = c.attention[: c.kinds], c.guesser
    q = c.heads * max(a.head_dim for a in kinds)
    kv = max(a.kv_heads * a.head_dim for a in kinds)
    if g.layers:
        q = max(q, g.heads * g.attention.head_dim)
        kv = max(kv, g.attention.kv_heads * g.attention.head_dim)
    cells, keys = c.delta_values * CELL, 2 * c.delta_keys * CELL  # of linear attention
    hidden = max(c.hidden, c.shared_hidden, g.hidden, c.layer_input)
    streams, found = c.streams * c.dim, c.lookup.tables * c.lookup.width
    widest = max(c.dim, g.sources * c.dim, hidden, q, cells, streams, found)
    half = 3 * c.dim + max(q * (1 + c.gated), keys + cells) + max(q, keys) + max(q, cells)
    half += 2 * max(kv, cells) + cells + 8 * c.delta_values + ULM_SLOTS * c.dim
    rounding = widest + 12 * widest // c.group
    exact = 16 * widest + 64 * widest // c.group if c.exact else 0  # of up to 8 tokens
    step = rows * (40 + 4 * c.max_blocks) + 2 * outputs * c.vocab
    mlp = rows * (4 * hidden + 8 * hidden // c.group)
    inputs = c.layers * c.layer_input
    mlp += rows * 2 * inputs
    if c.shared:  # what is left of a step for these layers
        mlp += rows * (2 * (2 * c.dim + inputs) + ULM_SLOTS * 32)
    if g.layers:
        mlp += rows * 2 * (g.sources + 2) * c.dim  # for the text, and for its own tokens:
        mlp += 64 * (4 * c.dim + 2 * g.rank + 16 * BEST) + 2 * (g.block + 31) * c.vocab
    if c.experts:
        pairs = rows * c.chosen  # of a token and an expert
        inner = pairs + 64 * c.experts
        mlp += pairs * (2 * c.dim + 8) + rows * 2 * c.experts
        mlp += inner * (4 + 2 * c.expert_hidden + 8 * c.expert_hidden // c.group)
        if c.hidden:  # both kinds of MLP at once, so not in the same memory
            mlp += rows * ((7 if c.gemma else 3) * c.dim + 12 * c.dim // c.group)
    if c.streams > 1:
        down = (c.squeezed + c.streams + 63) // 64 * 64
        mlp += rows * (2 * (3 * streams - c.dim + down + c.squeezed + found) + 4 * c.streams)
        # Padded copies of the matrices that squeeze the streams.
        row = streams * c.bits // 8 + 4 * streams // c.group
        mlp += (2 * c.layers + 1) * down * row
    if found:
        mlp += ULM_SLOTS * rows * (found * c.bits // 8 + 4 * found // c.group)
    if c.index_heads:
        mlp += rows * (2 * (2 * c.index_heads + 1) * INDEX_DIM + c.max_blocks)
        mlp += 64 * 4 * c.max_blocks * BLOCK_TOKENS // POOL
    return rows * (2 * half + rounding) + exact + mlp + 2 * outputs * c.dim + ULM_SLOTS * step


def state_bytes(c: Config, layers: int) -> int:
    """What a sequence keeps for this many layers with linear attention."""
    channels = (2 * c.delta_keys + c.delta_values) * CELL
    notes = NOTES * ((c.delta_keys + c.delta_values) * CELL + c.delta_values)
    lookups = 2 * ((TAPS - 1) * c.lookup.size + FEW) * c.streams * c.dim if c.lookup.size else 0
    return layers * (4 * (c.delta_values * CELL * CELL + notes) + 2 * RING * channels) + lookups


def plan_memory(
    room: int,
    tables: int,
    block: int,
    context: int,
    seqs: int,
    kv: int | None,
    state: int = 0,
    least: int | None = None,
    tower: int = 0,
):
    """Splits what the weights leave free between the KV cache, the 8-bit tables and the
    states of linear attention.

    room, tables, block (one KV block), kv (the size asked for) and state (of one sequence)
    are in bytes. The tables may take context until only least is left, which is normally all
    of it. Returns the KV blocks, the context they leave, whether the tables fit, and
    the number of states.
    tower is what images take. With states, it is set aside before the rest is split, so that the
    KV cache does not pay for it alone. But it takes neither context nor the tables, and at most
    half of the states.
    """
    if tower and state:
        whole, apart = (
            plan_memory(left, tables, block, context, seqs, kv, state, least)
            for left in (room, room - tower)
        )
        fair = apart[1:3] == whole[1:3] and 2 * apart[3] >= whole[3]
        return apart if fair else whole
    most = math.ceil(context / BLOCK_TOKENS)
    room -= state  # nothing runs without one
    needed = block * math.ceil((least or context) / BLOCK_TOKENS) if kv is None else kv
    # A whole context is worth more than faster prompts.
    int8 = tables <= room - needed
    free = room - tables if int8 else room
    more = 0
    if state:  # more sequences also need more of the KV cache, so both get half of the rest
        more = min(seqs - 1 + KEPT_STATES, max(0, free - needed) // 2 // state)
        free -= more * state
    if kv is not None:
        return kv // block, context, int8, 1 + more
    blocks = max(0, min(free, 4 * GB, block * most * seqs) // block)
    return blocks, min(context, blocks * BLOCK_TOKENS), int8, 1 + more


def qwen4_parts(cfg: dict) -> dict:
    """What Qwen4 has besides the parts of Qwen3.6, as fields of Config."""
    fixed = [
        ("hc_count", cfg["hc_count"] == 4),
        ("hc_lowrank", cfg["hc_lowrank"] % 64 == 0),
        ("indexer_head_dim", cfg["indexer_head_dim"] == INDEX_DIM),
        ("indexer_kv_heads", cfg["indexer_kv_heads"] == 1),
        ("indexer_compress_ratio", cfg["indexer_compress_ratio"] == POOL),
        ("indexer_n_heads", cfg["indexer_n_heads"] % 2 == 0),
        ("ple_conv_kernel_size", cfg.get("ple_conv_kernel_size", TAPS) == TAPS),
        ("ple_layer_ids", len(cfg["ple_layer_ids"]) == 1),
    ]
    for name, fits in fixed:
        if not fits:
            raise EngineError(f"{name}={cfg.get(name)} is not supported yet")
    ngrams = Ngrams(cfg)
    width, rest = divmod(cfg["ple_embed_dim"], len(ngrams.tables))
    if rest or width % 64 or len(ngrams.tables) > TABLES or ngrams.size > NGRAM:
        raise EngineError(f"{len(ngrams.tables)} tables for {ngrams.size} tokens are too many")
    return {
        "dense_router": True,
        "streams": cfg["hc_count"],
        "squeezed": cfg["hc_lowrank"],
        "index_heads": cfg["indexer_n_heads"],
        "index_most": cfg["indexer_budget"] // POOL,
        "lookup": Lookup(
            layer=cfg["ple_layer_ids"][0] - 1,  # they count from 1
            size=ngrams.size,
            each=ngrams.each,
            width=width,
            end=ngrams.eos,
            factor=(C.c_uint64 * NGRAM)(*ngrams.factors),
            rows=(C.c_int64 * TABLES)(*ngrams.tables),
        ),
    }


def small_gemma_parts(cfg: dict, layer_kinds: list[int]) -> dict:
    """What the smallest Gemma 4 models have besides the parts of the others, as fields of Config."""
    shared, size = cfg.get("num_kv_shared_layers") or 0, cfg.get("hidden_size_per_layer_input") or 0
    if not shared and not size:
        return {}
    own = len(layer_kinds) - shared
    if own < 1 or not set(layer_kinds[own:]) <= set(layer_kinds[:own]):
        raise EngineError(f"{shared} layers cannot share the KV cache of the {max(own, 0)} others")
    if cfg.get("enable_moe_block"):
        raise EngineError("experts next to shared KV caches are not supported yet")
    if (
        not shared
        or not size
        or size % 64
        or cfg.get("vocab_size_per_layer_input", cfg["vocab_size"]) != cfg["vocab_size"]
    ):
        raise EngineError(
            f"hidden_size_per_layer_input={size} with {shared} shared KV caches is not supported yet"
        )
    wide = 2 if cfg.get("use_double_wide_mlp") else 1
    return {
        "shared": shared,
        "shared_hidden": wide * cfg["intermediate_size"] if shared else 0,
        "layer_input": size,
    }


def delta_gate(cfg: dict) -> bool:
    """Whether linear attention gates its answers with a sigmoid instead of SiLU."""
    gate = cfg.get("output_gate_type") or "silu"
    if gate not in ("silu", "swish", "sigmoid"):
        raise EngineError(f"output_gate_type={gate} is not supported yet")
    return gate == "sigmoid"


def router_bits(quant: dict) -> int:
    """The matrices that pick the experts may have more bits than the rest of the model."""
    others = {name: v for name, v in quant.items() if isinstance(v, dict)}
    if not others:
        return quant["bits"]
    kinds = {(v.get("bits"), v.get("group_size"), v.get("mode", "affine")) for v in others.values()}
    group = quant["group_size"]
    if kinds not in ({(4, group, "affine")}, {(8, group, "affine")}) or not all(
        name.endswith((".mlp.gate", ".mlp.shared_expert_gate", ".router.proj")) for name in others
    ):
        raise EngineError("mixed quantization is only supported for routers")
    return kinds.pop()[0]


def from_bfloat(raw: np.ndarray) -> np.ndarray:
    return (np.asarray(raw).astype(np.uint32) << 16).view(np.float32)


def to_bfloat(a: np.ndarray) -> np.ndarray:
    """Rounds to the nearest one, or the even one of two."""
    bits = np.ascontiguousarray(a, np.float32).view(np.uint32)
    return ((bits + 0x7FFF + (bits >> 16 & 1)) >> 16).astype(np.uint16)


def read_header(path: Path) -> tuple[dict, int]:
    """Returns a safetensors header and the offset of its tensor data."""
    with open(path, "rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    return header, 8 + size


class Tensors:
    """Reads the tensors of safetensors files on the CPU."""

    def __init__(self, files: list[Path]):
        self.found = {}
        for file in files:
            header, start = read_header(file)
            self.found |= {name: (file, start, info) for name, info in header.items()}

    def __contains__(self, name):
        return name in self.found

    def shape(self, name) -> list[int]:
        return self._find(name)[2]["shape"]

    def _find(self, name):
        if name not in self.found:
            raise EngineError(f"missing tensor {name}")
        return self.found[name]

    def read(self, name, rows=slice(None)) -> np.ndarray:
        """Some rows of a tensor as float32, or as bytes if it is quantized."""
        file, start, info = self._find(name)
        first, last = info["data_offsets"]
        raw = np.memmap(file, np.uint8, "r", start + first, (last - first,))
        raw = np.ascontiguousarray(raw.reshape(info["shape"][0], -1)[rows])
        kind, shape = info["dtype"], (len(raw), *info["shape"][1:])
        if kind == "BF16":
            return from_bfloat(raw.view(np.uint16)).reshape(shape)
        if kind in ("F16", "F32"):
            stored = {"F16": np.float16, "F32": np.float32}[kind]
            return raw.view(stored).astype(np.float32).reshape(shape)
        return raw

    def matrix(self, name, rows=slice(None), group: int = 64) -> np.ndarray:
        """The same for a matrix, which may be quantized to 4 or 8 bits."""
        weight = self.read(name + ".weight", rows)
        if name + ".scales" not in self:
            return weight
        scales, biases = (self.read(f"{name}.{x}", rows) for x in ("scales", "biases"))
        if weight.shape[1] * 2 == scales.shape[1] * group:
            weight = np.stack([weight & 15, weight >> 4], -1)
        elif weight.shape[1] != scales.shape[1] * group:
            raise EngineError(f"{name} must have 4 or 8 bits, in groups of {group}")
        weight = weight.reshape(*scales.shape, group).astype(np.float32)
        return (weight * scales[..., None] + biases[..., None]).reshape(len(scales), -1)


class Model:
    """A quantized Llama, Mistral, Qwen or Gemma checkpoint, in the MLX safetensors format or in
    GGUF."""

    def __init__(
        self,
        path: str | Path | gguf.File,
        max_context: int = 8192,
        max_seqs: int = 32,
        max_tokens: int = 1024,
        kv_gb: float | None = None,
        tensor: bool = True,
        int8: bool = True,
        reserved: int = 0,
        guesser: str | Path | None = None,
        answers: tuple[int, int] | None = None,
        image_tokens: int = 1024,
        projector=None,
    ):
        """tensor=False keeps to the kernels for GPUs without neural accelerators.

        int8 rounds activations to 8 bits in steps of more than 32 tokens, which only the
        accelerators can do. Prompts are read faster, with slightly different results.
        reserved is memory in bytes that another model takes. guesser is a small model that was
        trained to guess what this one says, see guess.py. answers are the tokens for yes and no
        of a model that only ranks documents, see rerank.py.
        image_tokens is how many an image can have with Qwen3.5 and later. Larger ones are scaled
        down. Other models have a limit of their own. With 0, no model takes images or sound, and
        the memory for that is free for the KV cache.
        projector is what a model in GGUF format sees and hears with, see mmproj.py.
        """
        self._handle = None
        source = weights = None
        if isinstance(path, gguf.File) or str(path).endswith(".gguf"):
            source = path if isinstance(path, gguf.File) else gguf.File(path)
            weights = source.weights()
            cfg = projector.config["text_config"] if projector else source.config()
            cfg = cfg | {"quantization": weights.quantization}
        else:
            path = Path(path)
            cfg = json.loads((path / "config.json").read_text())
        # Models that also read images describe their text part separately, and name its
        # tensors like this, unless only that part was converted.
        prefix = "language_model." if "text_config" in cfg else ""
        cfg |= cfg.get("text_config", {})
        kind = cfg.get("model_type")
        qwen4 = kind == "qwen4_moe_text"
        shares = qwen4 or kind == "qwen3_5_moe_text"  # one more expert, which all tokens go through
        hybrid = shares or kind == "qwen3_5_text"  # linear attention in most layers
        gemma = {"gemma3_text": 3, "gemma4_text": 4, "gemma4_unified_text": 4}.get(kind, 0)
        gpt_oss = kind == "gpt_oss"
        plain = gpt_oss or kind in ("llama", "mistral", "qwen2")  # no norms for queries and keys
        if not hybrid and not gemma and not plain and kind not in ("qwen3", "qwen3_moe"):
            raise EngineError(
                f"unsupported model type {kind!r}: this version runs llama, mistral, qwen2, "
                "qwen3, qwen3_moe, qwen3_5, qwen3_5_moe, qwen4_moe, gemma3, gemma4 and gpt_oss"
            )
        if kind == "mistral" and cfg.get("sliding_window"):  # in every layer
            cfg.setdefault("layer_types", ["sliding_attention"] * cfg["num_hidden_layers"])
        if gemma == 3:
            cfg = gemma3_config(cfg)
        quant = cfg.get("quantization") or cfg.get("quantization_config") or {}
        if gpt_oss:
            if not source:
                cfg, quant = gpt_oss_config(cfg)
            int8 = False  # its experts have no kernels for that yet
        if cfg.get("attention_bias") or cfg.get("mlp_bias"):
            raise EngineError("models with bias terms are not supported yet")
        if cfg.get("use_sliding_window"):
            raise EngineError("sliding window attention is not supported yet")
        bits, group = quant.get("bits"), quant.get("group_size")
        if bits not in (4, 8) or group not in (32, 64) or quant.get("mode", "affine") != "affine":
            raise EngineError(
                "the checkpoint must be 4-bit or 8-bit MLX affine quantized, for example "
                "mlx-community/Qwen3-0.6B-4bit"
            )

        heads = cfg["num_attention_heads"]
        names, kinds, layer_kinds = attention_kinds(cfg)
        dim, vocab = cfg["hidden_size"], cfg["vocab_size"]
        experts = chosen = delta_keys = delta_values = 0
        small = {}
        if hybrid:
            delta_keys, delta_values = cfg["linear_num_key_heads"], cfg["linear_num_value_heads"]
            sizes = [cfg[f"linear_{name}_head_dim"] for name in ("key", "value")]
            taps = cfg["linear_conv_kernel_dim"]
            if sizes != [CELL, CELL] or taps != TAPS or delta_values % delta_keys:
                raise EngineError(
                    f"{delta_values} heads of linear attention with {delta_keys} keys, sizes "
                    f"{sizes} and a convolution over {taps} tokens are not supported yet"
                )
            if -1 not in layer_kinds:  # then nothing would use them
                delta_keys = delta_values = 0
        if shares:
            hidden = cfg["shared_expert_intermediate_size"]
            experts, chosen = cfg["num_experts"], cfg["num_experts_per_tok"]
        elif kind != "qwen3_moe" and not gpt_oss:
            hidden = cfg["intermediate_size"]
        else:
            hidden = 0
            experts, chosen = cfg["num_experts"], cfg["num_experts_per_tok"]
            if cfg.get("mlp_only_layers") or cfg.get("decoder_sparse_step", 1) != 1:
                raise EngineError("layers without experts among others are not supported yet")
            if not cfg.get("norm_topk_prob"):
                raise EngineError("norm_topk_prob=false is not supported yet")
        if gemma == 4:
            small = small_gemma_parts(cfg, layer_kinds)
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
            ("linear_num_value_heads", delta_values, 8),
        ]:
            if size % by:
                raise EngineError(f"{name}={size} is not supported, it must be a multiple of {by}")
        # Some embedding models have a vocabulary our output kernels cannot handle.
        # They have no use for the output layer, so they load without it.
        self.can_generate = vocab % 8 == 0
        self.can_rank = answers is not None
        if source:
            if self.can_rank:
                raise EngineError("ranking documents needs an MLX checkpoint, not a GGUF file")
            self.can_embed, files, headers, tensors = source.can_embed, [], [], {}
            types = {"BF16"}
        else:
            files, headers = self._open(path, prefix)
            tensors = {k: v for h, _ in headers for k, v in h.items()}
            types = self._types(tensors)
        if self.can_rank:
            # Only two logits count, so the output layer is not needed.
            self.can_generate = self.can_embed = False
            head = "lm_head" if "lm_head.weight" in tensors else "model.embed_tokens"
            yes, no = Tensors(files).matrix(head, list(answers), group)
            self.verdict = yes - no
        own = layer_kinds[: len(layer_kinds) - small.get("shared", 0)]  # layers with a KV cache
        attention = [kinds[i] for i in own if i >= 0]

        score_scale = float(gemma == 4)  # 0 is what most models have
        if gemma == 3:
            score_scale = cfg["query_pre_attn_scalar"] ** -0.5
        elif yarn_scale(cfg) != 1:
            score_scale = yarn_scale(cfg) ** 2 * kinds[0].head_dim ** -0.5

        lib = self._lib = _library()
        self.max_context = min(max_context, cfg.get("max_position_embeddings") or max_context)
        block_bytes = 4 * BLOCK_TOKENS * sum(a.kv_heads * a.head_dim for a in attention)
        self.bfloat = types == {"BF16"}
        # Tokens of an image then see all of it, but only in the layers with a window.
        self.sees_ahead = gemma == 3 or (
            gemma == 4 and cfg.get("use_bidirectional_attention") == "vision"
        )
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
            qk_norm=not plain,
            bfloat=self.bfloat,
            bias=kind == "qwen2" or gpt_oss,  # the config of qwen2 does not say so
            block_tokens=BLOCK_TOKENS,
            max_blocks=math.ceil(self.max_context / BLOCK_TOKENS),
            max_tokens=max_tokens,
            max_outputs=max_seqs,
            tensor=tensor,
            int8=int8,
            experts=experts,
            chosen=chosen,
            expert_hidden=expert_hidden,
            other_bits=quant.get("other_bits") or router_bits(quant),
            gemma=gemma,
            gpt_oss=gpt_oss,
            gated=hybrid,
            delta_sigmoid=hybrid and delta_gate(cfg),
            delta_keys=delta_keys,
            delta_values=delta_values,
            eps=cfg["rms_norm_eps"],
            softcap=(gemma and cfg.get("final_logit_softcapping")) or 0,
            score_scale=score_scale,
            **small,
            **(qwen4_parts(cfg) if qwen4 else {"streams": 1}),
        )
        if qwen4:
            if kinds[0].rotary > INDEX_DIM:
                raise EngineError("selective attention cannot rotate that much of a head")
            block_bytes += 2 * (BLOCK_TOKENS + BLOCK_TOKENS // POOL) * INDEX_DIM * len(attention)
        size = sum(
            v["data_offsets"][1] - v["data_offsets"][0]
            for k, v in tensors.items()
            if ".ngram_embedding." not in k  # they stay in the file
        )
        if source:
            size = weights.bytes
        extra, frequencies, self.books = [], [], None
        if guesser:
            guesser = Path(guesser)
            self.config.guesser, frequency = guesser_config(guesser, self.config)
            frequencies.append(frequency)
            for file in sorted(guesser.glob("model*.safetensors")):
                header, start = read_header(file)
                # These are only read on the CPU, a few rows at a time.
                found = {k: header.pop(k) for k in list(header) if k.endswith("_codebook")}
                if found:
                    self.books = [
                        np.memmap(
                            file,
                            np.uint16,
                            "r",
                            start + found[f"candidate_selector.{name}_codebook"]["data_offsets"][0],
                            (vocab, self.config.guesser.rank),
                        )
                        for name in ("predecessor", "successor")
                    ]
                extra.append((file, {f"guesser.{k}": v for k, v in header.items()}, start))
                sizes = [math.prod(v["shape"]) for v in header.values()]
                size += sum(sizes) * bits // 8 + sum(sizes) * 4 // group
            if not self.books:
                raise EngineError(f"no guesser in {guesser}")
            a = self.config.guesser.attention
            block_bytes += 4 * BLOCK_TOKENS * self.config.guesser.layers * a.kv_heads * a.head_dim
        tables = 0
        if source:
            tables = weights.table_bytes if tensor and int8 else 0
            if tables < 0:
                tables, self.config.int8 = 0, False
        elif tensor and int8 and bits == 4 and group in (32, 64):
            # Those of the experts take the place of their scales and biases.
            tables = 4 * sum(
                math.prod(v["shape"])
                for k, v in tensors.items()
                if k.startswith("model.layers.")
                and k.endswith(("_proj.scales", ".in_proj_qkv.scales", ".in_proj_z.scales"))
                and ".switch_" not in k
            )
        from .vision import LEAST_TOKENS, MOST_TOKENS, tower_bytes  # which need this module

        # What images and sound take, or 0 if this model can use neither.
        if image_tokens and not LEAST_TOKENS <= image_tokens <= MOST_TOKENS:
            raise EngineError(
                f"an image can have {LEAST_TOKENS} to {MOST_TOKENS} tokens, or 0 for no images"
            )
        self.image_tokens = image_tokens
        senses = projector if source else path
        self.tower_bytes = tower_bytes(senses, image_tokens) if senses and image_tokens else 0
        self._plan(size, tables, block_bytes, max_seqs, kv_gb, layer_kinds.count(-1), reserved)
        kernels = (HERE / "kernels.metal").read_bytes()
        freq = np.concatenate(
            [inverse_frequencies(cfg, a.head_dim, name) for name, a in zip(names, kinds)]
            + frequencies
        )
        self._handle = lib.ulm_create(
            C.byref(self.config),
            kernels,
            (C.c_int32 * len(layer_kinds))(*layer_kinds),
            freq.ctypes.data,
        )
        if not self._handle:
            raise EngineError(lib.ulm_error().decode())
        for file, header, start in [(f, *h) for f, h in zip(files, headers)] + extra:
            index = self._check(lib.ulm_add_file(self._handle, str(file).encode(), start))
            for name, info in header.items():
                first, last = info["data_offsets"]
                self._check(
                    lib.ulm_set_tensor(self._handle, name.encode(), index, first, last - first)
                )
        if source:
            self._add_gguf(source, weights)
        self._check(lib.ulm_finalize(self._handle))
        self.device = lib.ulm_device_name(self._handle).decode()
        self.uses_tensor = bool(lib.ulm_uses_tensor(self._handle))
        self.uses_int8 = bool(lib.ulm_uses_int8(self._handle))
        self.has_accelerators = bool(lib.ulm_has_accelerators(self._handle))

    def _open(self, path: Path, prefix: str) -> tuple[list[Path], list[tuple[dict, int]]]:
        """Finds the safetensors files, and reads which tensors they have. Leaves out the prefix of
        their names, and tensors without it."""
        pooling = path / "1_Pooling" / "config.json"  # from sentence-transformers
        self.can_embed = not pooling.exists() or bool(
            json.loads(pooling.read_text()).get("pooling_mode_lasttoken")
        )
        files = sorted(path.glob("model*.safetensors"))
        if not files:
            raise EngineError(f"no safetensors files in {path}")
        headers = [read_header(f) for f in files]
        if not any(k.startswith(prefix) for h, _ in headers for k in h):
            prefix = ""
        # What looks at images is loaded elsewhere.
        return files, [
            (
                {
                    k.removeprefix(prefix): v
                    for k, v in h.items()
                    if k.startswith(prefix) and not k.startswith("model.vision_tower.")
                },
                start,
            )
            for h, start in headers
        ]

    @staticmethod
    def _types(tensors: dict) -> set[str]:
        """The type of the scales and norms, which is also that of the activations."""
        types = {
            v["dtype"]
            for k, v in tensors.items()
            if ("scal" in k and ".mlp.experts." not in k) or "norm" in k or k.endswith("_proj.bias")
        }
        if types not in ({"BF16"}, {"F16"}):
            raise EngineError(f"unsupported scale types {sorted(types)}")
        return types

    def _add_gguf(self, source: gguf.File, weights: gguf.Weights):
        lib = self._lib
        files = [
            self._check(lib.ulm_add_file(self._handle, str(f).encode(), 0)) for f in source.paths
        ]
        for name, vector in weights.vectors.items():
            self._check(
                lib.ulm_set_data(self._handle, name.encode(), vector.ctypes.data, vector.nbytes)
            )
        for name, (m, first) in weights.tables.items():
            t, (rows, columns) = m.tensor, m.shape
            self._check(
                lib.ulm_set_ggml_table(
                    self._handle,
                    name.encode(),
                    files[t.file],
                    t.offset,
                    t.type,
                    columns,
                    first,
                    rows,
                )
            )
        for name, m in weights.matrices.items():
            t, (rows, columns) = m.tensor, m.shape
            moved = [None if a is None else a.ctypes.data for a in (m.rows, m.columns)]
            self._check(
                lib.ulm_set_ggml(
                    self._handle,
                    name.encode(),
                    files[t.file],
                    t.offset,
                    t.type,
                    columns,
                    rows,
                    *moved,
                    m.bits,
                    m.symmetric,
                )
            )

    def _plan(self, weights, tables, block_bytes, max_seqs, kv_gb, linear_layers, reserved):
        """Sizes the KV cache, and says what had to give if the model is large."""
        c, asked = self.config, self.max_context
        budget = self._lib.ulm_memory_budget()
        # Other programs draw with the GPU too, so they keep a tenth.
        room = budget * 9 // 10 - reserved - weights - scratch_bytes(c)
        kv = None if kv_gb is None else int(kv_gb * GB)
        state = state_bytes(c, linear_layers) if linear_layers else 0
        # Next to another model, a little less context is better than losing the 8-bit prompts.
        least = asked * 3 // 4 if reserved else asked
        c.blocks, self.max_context, fits, states = plan_memory(
            room, tables, block_bytes, asked, max_seqs, kv, state, least, self.tower_bytes
        )
        c.states = states if state else 0
        # The KV cache starts small, and the scheduler lets it grow. It is usually this large
        # at most, and the largest only if so many tokens are in use at the same time.
        self.usual_blocks = self.most_blocks = c.blocks
        left = room - tables * fits - state * states
        # The part for images is loaded with the first one. Until then the KV cache leaves room
        # for it, unless one full context needs that.
        rest = (left - self.tower_bytes) // block_bytes
        self.can_see = rest >= (
            math.ceil(self.max_context / BLOCK_TOKENS) if kv is None else c.blocks
        )
        self.can_see = self.can_see and self.tower_bytes > 0
        if kv is None:
            context = math.ceil(self.max_context / BLOCK_TOKENS)
            most = min(left // 2 // block_bytes, context * max_seqs)
            self.most_blocks = max(c.blocks, most)
            if self.can_see:
                self.usual_blocks = min(self.usual_blocks, rest)
                self.most_blocks = min(self.most_blocks, rest)
            c.blocks = min(c.blocks, FIRST_BLOCKS)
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
        # What it takes with room for one full context.
        self.bytes = weights + tables * fits + scratch_bytes(c) + state * states
        self.bytes += block_bytes * c.max_blocks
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
        if state and states < max_seqs:
            print(
                f"ulmium: memory for {states} requests at the same time, not {max_seqs}",
                file=sys.stderr,
            )

    def _check(self, code: int) -> int:
        if code < 0:
            raise EngineError(self._lib.ulm_error().decode())
        return code

    def grow(self, blocks: int):
        """Makes the KV cache this many blocks. What it holds stays where it is."""
        self._check(self._lib.ulm_grow(self._handle, blocks))
        self.config.blocks = blocks

    def submit(
        self, tokens, pos, seq, tables, out_rows, temperatures, seeds, hidden_rows=(), states=None,
        given=None, places=None, group_places=None,
    ) -> int:  # fmt: skip
        """Submits a step and returns its slot. See ulm_submit for the arguments.

        states has a tuple like ulm_state for every sequence. Without it, each uses the
        state with its own number. given has the rows of tokens that are parts of images, their
        vectors from stored(), and for all tokens the last position that they see. The last is
        only used if images of this model are read in both directions. places has the time, height
        and width of every token, if they are not just its position. group_places has those of the
        first token of its group, whose size is POOL, for selective attention.
        """
        arrays = [np.ascontiguousarray(a, dtype=np.int32) for a in (tokens, pos, seq, tables)]
        rows = np.asarray(out_rows, dtype=np.int32)
        hidden = np.asarray(hidden_rows, dtype=np.int32)
        samples = np.empty(len(rows), dtype=[("temperature", "f4"), ("seed", "u4")])
        samples["temperature"], samples["seed"] = temperatures, seeds
        tokens, pos, seq, tables = arrays
        states = [(i, -1, 0, 0) for i in range(len(tables))] if states is None else states
        states = np.array(states, dtype=np.int32).reshape(-1, 4)
        if (
            not len(tokens) == len(pos) == len(seq)
            or tables.shape[1:] != (self.config.max_blocks,)
            or len(states) != len(tables)
        ):
            raise ValueError("step arrays do not match")
        given_rows, vectors, ends = given or ((), np.empty((0, self.config.dim), np.uint16), None)
        given_rows = np.asarray(given_rows, dtype=np.int32)
        vectors = np.ascontiguousarray(vectors)
        if vectors.dtype != np.uint16 or vectors.shape != (len(given_rows), self.config.dim):
            raise ValueError("the given vectors do not match")
        if ends is not None and self.sees_ahead:
            ends = np.ascontiguousarray(ends, dtype=np.int32)
            if ends.shape != tokens.shape:
                raise ValueError("step arrays do not match")
        else:
            ends = None
        if self.config.layer_input and len(given_rows):
            # What these models look up for each layer is that of the padding token.
            tokens = tokens.copy()
            tokens[given_rows] = 0
        both = [places, group_places]
        for i, x in enumerate(both):
            if x is not None:
                both[i] = x = np.ascontiguousarray(x, dtype=np.int32)
                if x.shape != (len(tokens), 3):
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
                states.ctypes.data,
                len(given_rows),
                given_rows.ctypes.data,
                vectors.ctypes.data,
                None if ends is None else ends.ctypes.data,
                *(None if x is None else x.ctypes.data for x in both),
            )
        )

    def stored(self, vectors: np.ndarray) -> np.ndarray:
        """Vectors in the type that submit() takes."""
        if self.bfloat:
            return to_bfloat(vectors)
        return np.asarray(vectors, np.float16).view(np.uint16)

    def guess(self, token: int, pos: int, table, size: int, count: int):
        """Lets the guesser work on the token at pos and the size - 1 after it, see ulm_guess.

        For each of the first count of these, returns the tokens that are most likely, their
        logits, and a vector that says how they fit to each other. Then the seconds it took.
        """
        c = self.config
        table = np.ascontiguousarray(table, dtype=np.int32)
        if table.shape != (c.max_blocks,):
            raise ValueError("the block table does not match")
        tokens = np.empty((count, BEST), np.int32)
        scores = np.empty((count, BEST), np.float32)
        vectors = np.empty((count, c.guesser.rank), np.uint16)
        seconds = C.c_double()
        self._check(
            self._lib.ulm_guess(
                self._handle,
                token,
                pos,
                table.ctypes.data,
                size,
                count,
                tokens.ctypes.data,
                scores.ctypes.data,
                vectors.ctypes.data,
                C.byref(seconds),
            )
        )
        return tokens, scores, from_bfloat(vectors), seconds.value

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

    def relevance(self, hidden: np.ndarray) -> float:
        """How likely the answer is yes and not no, from the hidden state before it."""
        return float(1 / (1 + np.exp(-(hidden @ self.verdict))))

    def set_trace(self, on: bool):
        """While on, every step keeps the hidden states between the layers. See trace."""
        self._check(self._lib.ulm_set_trace(self._handle, on))

    def trace(self, tokens: int) -> np.ndarray:
        """Copies what the last step, which had this many tokens, kept as float32.

        The shape is [layers + 1][tokens][dim], from the first layer's input to the last
        one's output, before the final norm. Wait for the step first. In models with several
        streams, dim counts all of them.
        """
        c = self.config
        width = c.dim * c.streams
        out = self._read(self._lib.ulm_trace(self._handle), 0, (c.layers + 1) * tokens, width)
        return out.reshape(c.layers + 1, tokens, width)

    def _read(self, address: int, first: int, rows: int, width: int) -> np.ndarray:
        raw = (C.c_uint16 * (rows * width)).from_address(address + first * width * 2)
        raw = np.ctypeslib.as_array(raw).reshape(rows, width)
        if self.bfloat:
            return from_bfloat(raw)
        return raw.view(np.float16).astype(np.float32)

    def close(self):
        if self._handle:
            self._lib.ulm_destroy(self._handle)
            self._handle = None

    def __del__(self):
        self.close()
