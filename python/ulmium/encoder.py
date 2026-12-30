"""Models that turn a whole text into a vector or a score: BERT, RoBERTa and EmbeddingGemma.

Their tokens see each other in both directions, so nothing is kept between steps. A step has
whole texts only. csrc/encoder.metal has the kernels. What happens once per text, such as
averaging its tokens, runs on the CPU.
"""

import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .engine import EngineError, Tensors, gemma3_config, inverse_frequencies
from .gpu import Gpu, Program
from .scheduler import Request

HERE = Path(__file__).parent
CONSTANTS = "IN OUT ABSOLUTE BITS ACTIVATION NORM ADDS KEEPS WIDTH HEADS KV_HEADS".split()
GELU, TANH_GELU = 1, 2
LAYER, RMS = 1, 2  # norms
MADE, NORMED = 1, 2  # what is added to the stream before a norm
TILE = 16  # tokens of a text whose attention is computed together
PAD = 32
GROUP = 64
STEP = 4096  # tokens. Only a longer text gets a longer step.
SPLIT = 4  # layers per command buffer
KINDS = ("bert", "roberta", "xlm-roberta")
ACTIVATIONS = {
    "gelu": GELU,
    "gelu_new": TANH_GELU,
    "gelu_pytorch_tanh": TANH_GELU,
}


def is_encoder(cfg: dict) -> bool:
    kind = cfg.get("model_type")
    return kind in KINDS or (kind == "gemma3_text" and bool(cfg.get("use_bidirectional_attention")))


def _read(path: Path):
    return json.loads(path.read_text()) if path.exists() else {}


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _identity(x):
    return x


def _function(name: str):
    """Finds an activation function by the name of its class in PyTorch."""
    known = {"Identity": _identity, "Sigmoid": sigmoid, "Tanh": np.tanh}
    if name.split(".")[-1] not in known:
        raise EngineError(f"the activation function {name} is not supported yet")
    return known[name.split(".")[-1]]


@dataclass
class Dense:
    """A matrix that is used once per text."""

    weight: np.ndarray
    bias: np.ndarray | float = 0.0
    function: object = _identity

    def __call__(self, x):
        return self.function(x @ self.weight.T + self.bias)


def _tensors(folder: Path) -> Tensors:
    files = sorted(folder.glob("*.safetensors"))
    if not files:
        raise EngineError(f"no safetensors files in {folder}")
    return Tensors(files)


class Encoder:
    can_generate = False

    def __init__(self, path: str | Path, max_context: int | None = None, tensor: bool = True):
        """tensor=False keeps to the kernels for GPUs without neural accelerators."""
        path = Path(path)
        cfg = _read(path / "config.json")
        self.gemma = cfg.get("model_type") == "gemma3_text"
        if self.gemma:
            cfg = gemma3_config(cfg)
        self.cfg = cfg
        self.can_rank = any(
            name.endswith("ForSequenceClassification") for name in cfg.get("architectures") or []
        )
        self.can_embed = not self.can_rank
        self._check()
        self.gpu = Gpu()
        self.device = self.gpu.name
        self.uses_tensor = tensor and self.gpu.has_accelerators
        kind = "half" if self.uses_tensor else "float"
        start = f"#define TENSOR {int(self.uses_tensor)}\ntypedef {kind} Weight;\n#line 1\n"
        source = start + (HERE / "encoder.metal").read_text()
        self.library = self.gpu.compile(source, self.uses_tensor)
        weights = _tensors(path)
        # The names of the tensors of the encoder itself may start with one of these.
        prefixes = ("model.",) if self.gemma else ("bert.", "roberta.")
        found = (p for p in prefixes if any(k.startswith(p) for k in weights.found))
        self.prefix = next(found, "")
        self._limit(path, max_context)
        self._load(weights)
        dim = cfg["hidden_size"]
        if self.can_rank:
            self._load_ranking(path, weights)
        else:
            dim = self._load_pooling(path, weights)
        self.config = SimpleNamespace(vocab=cfg["vocab_size"], dim=dim, states=0)
        self.room = 0  # tokens that the memory of a step has room for
        self.memory = {}
        self.seconds = 0.0

    def _check(self):
        """Refuses what the kernels do not know."""
        c = self.cfg
        heads, dim = c["num_attention_heads"], c["hidden_size"]
        self.heads, self.kv_heads = heads, c.get("num_key_value_heads") or heads
        self.width = c.get("head_dim") or dim // heads
        if self.gemma:
            self.activation = ACTIVATIONS.get(c.get("hidden_activation", "gelu_pytorch_tanh"))
        else:
            self.activation = ACTIVATIONS.get(c.get("hidden_act", "gelu"))
        layers = set(c.get("layer_types") or [])
        known = [
            ("activation function", self.activation),
            ("position_embedding_type", c.get("position_embedding_type", "absolute") == "absolute"),
            ("is_decoder", not c.get("is_decoder")),
            ("embedding_size", c.get("embedding_size", dim) == dim),
            ("attention_bias", not c.get("attention_bias")),
            ("attn_logit_softcapping", not c.get("attn_logit_softcapping")),
            ("layer_types", layers <= {"full_attention", "sliding_attention"}),
            ("hidden_size", dim % GROUP == 0 and dim <= 4096),
            ("intermediate_size", c["intermediate_size"] % GROUP == 0),
            ("size of heads", self.width % 32 == 0 and self.width <= 256),
            ("number of heads", heads % self.kv_heads == 0),
            ("size of all heads", self.kv_heads * self.width % GROUP == 0),
        ]
        for name, fits in known:
            if not fits:
                raise EngineError(f"an encoder with this {name} is not supported yet")

    def _limit(self, path: Path, asked: int | None):
        """How long a text may be: what the model was made for, or less if asked."""
        c = self.cfg
        most = c.get("max_position_embeddings") or 512
        self.first_position = 0
        if c["model_type"] in ("roberta", "xlm-roberta"):  # the padding has the ones before
            pad = c.get("pad_token_id")
            self.first_position = (1 if pad is None else pad) + 1
            most -= self.first_position
        given = _read(path / "sentence_bert_config.json").get("max_seq_length")
        given = given or _read(path / "tokenizer_config.json").get("model_max_length")
        self.max_context = int(min(most, given or most, asked or most))

    # ------------------------------------------------------------ loading

    def _matrix(self, weights: Tensors, name: str):
        w = weights.matrix(self.prefix + name, group=GROUP)
        kind = np.float16 if self.uses_tensor else np.float32
        return self.gpu.put(w.astype(kind)), w.shape[1], w.shape[0]

    def _vector(self, weights: Tensors, name: str, more: float = 0.0):
        return self.gpu.put(weights.read(self.prefix + name) + np.float32(more))

    def _load_table(self, w: Tensors, name: str):
        """The vectors of the tokens. If they are quantized, they stay so."""
        weight = w.read(name + ".weight")
        if name + ".scales" not in w:
            self.bits = 16
            self.table = [self.gpu.put(weight.astype(np.float16)), self.zeros, self.zeros]
            return
        scales, biases = (w.read(f"{name}.{x}").astype(np.float16) for x in ("scales", "biases"))
        self.bits = weight.shape[1] * 8 // (scales.shape[1] * GROUP)
        if self.bits not in (4, 8):
            raise EngineError(f"{name} must have 4 or 8 bits, in groups of {GROUP}")
        self.table = [self.gpu.put(x) for x in (weight, scales, biases)]

    def _load(self, w: Tensors):
        c, gpu = self.cfg, self.gpu
        dim = c["hidden_size"]
        self.zeros = gpu.put(np.zeros(max(dim, c["intermediate_size"], 4096), np.float32))
        name = "embed_tokens" if self.gemma else "embeddings.word_embeddings"
        self._load_table(w, self.prefix + name)
        self.layers = []
        if self.gemma:
            self.eps = c["rms_norm_eps"]
            self.scale = c["query_pre_attn_scalar"] ** -0.5
            self.positions = self.types = self.zeros
            types = c["layer_types"]
            self.speeds = {
                t: gpu.put(inverse_frequencies(c, self.width, t)) for t in dict.fromkeys(types)
            }
            self.last_norm = self._vector(w, "norm.weight", 1.0)
            for i, kind in enumerate(types):
                at = f"layers.{i}."
                layer = {x: self._matrix(w, f"{at}self_attn.{x}_proj") for x in "qkvo"}
                layer |= {x: self._matrix(w, f"{at}mlp.{x}_proj") for x in ("gate", "up", "down")}
                for name, tensor in [
                    ("norm_q", "self_attn.q_norm"),
                    ("norm_k", "self_attn.k_norm"),
                    ("before", "input_layernorm"),
                    ("after", "post_attention_layernorm"),
                    ("before_mlp", "pre_feedforward_layernorm"),
                    ("after_mlp", "post_feedforward_layernorm"),
                ]:
                    layer[name] = self._vector(w, f"{at}{tensor}.weight", 1.0)
                layer["speeds"] = self.speeds[kind]
                # Half of the window is on each side.
                layer["window"] = c["sliding_window"] // 2 if kind[0] == "s" else 2**30
                self.layers.append(layer)
            return
        self.eps = c.get("layer_norm_eps", 1e-12)
        self.scale = self.width**-0.5
        self.positions, self.types = (
            gpu.put(w.read(f"{self.prefix}embeddings.{x}_embeddings.weight").astype(np.float16))
            for x in ("position", "token_type")
        )
        self.first_norm = self._norm(w, "embeddings.")
        for i in range(c["num_hidden_layers"]):
            at = f"encoder.layer.{i}."
            layer = {"window": 2**30}
            for x, name in [
                *((x[0], f"attention.self.{x}") for x in ("query", "key", "value")),
                ("o", "attention.output.dense"),
                ("up", "intermediate.dense"),
                ("down", "output.dense"),
            ]:
                layer[x] = self._matrix(w, at + name)
                layer[x + "_bias"] = self._vector(w, f"{at}{name}.bias")
            layer["norm"] = self._norm(w, at + "attention.output.")
            layer["norm_mlp"] = self._norm(w, at + "output.")
            self.layers.append(layer)

    def _norm(self, weights, at):
        return [self._vector(weights, f"{at}LayerNorm.{x}") for x in ("weight", "bias")]

    def _load_ranking(self, path: Path, w: Tensors):
        c = self.cfg
        labels = len(c["id2label"]) if c.get("id2label") else c.get("num_labels", 2)
        if labels != 1 or self.gemma:
            raise EngineError(
                f"this model sorts texts into {labels} classes, which is not supported"
            )
        bert = c["model_type"] == "bert"
        names = ("pooler.dense", "classifier") if bert else ("dense", "out_proj")
        names = [self.prefix + names[0], names[1]] if bert else [f"classifier.{n}" for n in names]
        # sentence-transformers applies a sigmoid if a model does not say otherwise.
        function = (
            (c.get("sentence_transformers") or {}).get("activation_fn")
            or _read(path / "config_sentence_transformers.json").get("activation_fn")
            or c.get("sbert_ce_default_activation_function")
            or "Sigmoid"
        )
        self.pooling, self.normalize = "cls", False
        self.dense = [
            Dense(w.matrix(name), w.read(name + ".bias"), f)
            for name, f in zip(names, (np.tanh, _function(function)))
        ]

    def _load_pooling(self, path: Path, w: Tensors) -> int:
        """Reads how a vector is made from those of the tokens. Returns its size."""
        self.pooling, self.normalize, self.dense = None, False, []
        for module in _read(path / "modules.json") or [{"type": ".Pooling", "path": "1_Pooling"}]:
            kind, folder = module["type"].split(".")[-1], path / module["path"]
            own = _read(folder / "config.json") if module["path"] else {}
            if kind == "Transformer" and not module["path"]:
                continue
            if kind == "Pooling" and self.pooling is None:
                self.pooling = self._pooling(own)
            elif (
                kind == "Dense"
                and self.pooling
                and not self.normalize
                and not own.get("module_input_name")
            ):
                self.dense.append(self._dense(folder, own, w))
            elif kind == "Normalize":
                self.normalize = True
            else:
                raise EngineError(f"embeddings with the module {kind} are not supported here yet")
        if self.pooling is None:
            raise EngineError("this model does not say how to make one vector from its tokens")
        return self.dense[-1].weight.shape[0] if self.dense else self.cfg["hidden_size"]

    def _pooling(self, own: dict) -> str:
        if not own and self.gemma:  # MLX copies of EmbeddingGemma leave the file out
            return "mean"
        modes = own.get("pooling_mode") or [
            k.removeprefix("pooling_mode_").removesuffix("_tokens").removesuffix("_token")
            for k, on in own.items()
            if k.startswith("pooling_mode_") and on
        ]
        modes = [modes] if isinstance(modes, str) else modes
        if not modes:
            raise EngineError(
                "this model does not say how to make one vector from those of its tokens: "
                "1_Pooling/config.json is missing"
            )
        if len(modes) > 1 or modes[0] not in ("mean", "cls", "lasttoken"):
            raise EngineError(f"{' and '.join(modes)} pooling is not supported yet")
        return modes[0]

    def _dense(self, folder: Path, own: dict, w: Tensors) -> Dense:
        if any(folder.glob("*.safetensors")):
            own_weights = _tensors(folder)
            bias = own_weights.read("linear.bias") if own.get("bias", True) else 0.0
            function = _function(own.get("activation_function", "Tanh"))
            return Dense(own_weights.matrix("linear"), bias, function)
        name = f"dense.{len(self.dense)}"  # in MLX copies of EmbeddingGemma
        if not self.gemma or name + ".weight" not in w:
            raise EngineError(f"no safetensors files in {folder}")
        return Dense(w.matrix(name))

    # ------------------------------------------------------------ running

    def _pipeline(self, name, **constants):
        values = [int(constants.get(c, 0)) for c in CONSTANTS]
        return self.gpu.pipeline(self.library, name, *values)

    def _reserve(self, tokens: int):
        if tokens <= self.room:
            return
        c, gpu = self.cfg, self.gpu
        room = -(-max(tokens, min(STEP, 2 * self.room)) // PAD) * PAD + PAD
        for m in self.memory.values():
            m.free()
        self.memory = {}
        dim, heads = c["hidden_size"], self.heads * self.width
        kv = self.kv_heads * self.width
        for name, size in [
            ("stream", dim),
            ("input", dim),
            ("made", dim),
            ("q", heads),
            ("k", kv),
            ("v", kv),
            ("mixed", heads),
            ("up", c["intermediate_size"]),
            ("gate", c["intermediate_size"] if self.gemma else 1),
            ("tokens", 4),
            ("tiles", 4),
        ]:
            self.memory[name] = gpu.memory(room * size * 4)
        self.room = room - PAD

    def _product(self, p, matrix, x, y, bias=None, activation=0, wait=True):
        weights, inputs, outputs = matrix
        rows, columns = (32, 64) if self.uses_tensor else (16, 16)
        pipeline = self._pipeline("product", IN=inputs, OUT=outputs, ACTIVATION=activation)
        groups = outputs // columns, -(-self.count // rows)
        p.add(pipeline, [x, weights, bias or self.zeros, y], [], groups, 32, (), wait)

    def _add_norm(self, p, norm, made, scale, shift=None, gain=None, to=None):
        """stream += made, or its norm with a gain. Then to, or the stream, becomes the norm."""
        m, dim = self.memory, self.cfg["hidden_size"]
        adds = 0 if made is None else NORMED if gain else MADE
        pipeline = self._pipeline("norm", IN=dim, NORM=norm, ADDS=adds, KEEPS=to is not None)
        memory = [m["stream"], made or self.zeros, gain or self.zeros, scale, shift or self.zeros]
        memory.append(to or m["stream"])
        sgs = -(-dim // 128)
        p.add(pipeline, memory, [_bits(self.eps)], (self.count,), dim // 4, (max(16, sgs * 4),))

    def _attend(self, p, layer, tiles, source):
        m, size = self.memory, {"WIDTH": self.width, "HEADS": self.heads, "KV_HEADS": self.kv_heads}
        for i, x in enumerate("qkv"):
            self._product(p, layer[x], source, m[x], layer.get(x + "_bias"), wait=i == 0)
        if self.gemma:
            for i, (x, heads) in enumerate((("q", self.heads), ("k", self.kv_heads))):
                pipeline = self._pipeline("rotate", WIDTH=self.width, HEADS=heads)
                memory = [m[x], layer["norm_" + x], layer["speeds"], m["tokens"]]
                p.add(pipeline, memory, [_bits(self.eps)], (heads, self.count), 32, (), i == 0)
        pipeline = self._pipeline("attention", **size)
        memory = [m["q"], m["k"], m["v"], m["mixed"], m["tiles"]]
        shared = (TILE * 32 * 4, TILE * self.width * 4)
        constants = [_bits(self.scale), layer["window"]]
        p.add(pipeline, memory, constants, (self.heads, tiles), 32, shared)
        self._product(p, layer["o"], m["mixed"], m["made"], layer.get("o_bias"))

    def encode(self, texts: list[tuple[list[int], list[int] | None]]) -> np.ndarray:
        """Runs one step. Returns the vector or the score of each text, given as its tokens and
        their types."""
        c = self.cfg
        lengths = np.array([len(ids) for ids, _ in texts])
        ends = np.cumsum(lengths)
        starts = ends - lengths
        self.count = count = int(ends[-1])
        self._reserve(count)
        m, p = self.memory, Program()
        tokens = m["tokens"].array(np.int32, count, 4)
        tokens[:, 0] = np.concatenate([ids for ids, _ in texts])
        tokens[:, 1] = np.arange(count) - np.repeat(starts, lengths) + self.first_position
        tokens[:, 2] = 0
        if c.get("type_vocab_size", 0) > 1:
            for start, end, (_, types) in zip(starts, ends, texts):
                if types is not None:
                    tokens[start:end, 2] = types
        tiles = [
            (at, min(at + TILE, end), start, end)
            for start, end in zip(starts.tolist(), ends.tolist())
            for at in range(start, end, TILE)
        ]
        m["tiles"].array(np.int32, len(tiles), 4)[:] = tiles

        dim = c["hidden_size"]
        pipeline = self._pipeline("embed", OUT=dim, BITS=self.bits, ABSOLUTE=not self.gemma)
        memory = [*self.table, self.positions, self.types, m["tokens"], m["stream"]]
        scale = math.sqrt(dim) if self.gemma else 1.0
        p.add(pipeline, memory, [_bits(scale)], (dim // 32, count), 32)
        if not self.gemma:
            self._add_norm(p, LAYER, None, *self.first_norm)
        for i, layer in enumerate(self.layers):
            if self.gemma:
                if i == 0:
                    self._add_norm(p, RMS, None, layer["before"], to=m["input"])
                self._attend(p, layer, len(tiles), m["input"])
                self._add_norm(
                    p, RMS, m["made"], layer["before_mlp"], gain=layer["after"], to=m["input"]
                )
                self._product(p, layer["up"], m["input"], m["up"])
                self._product(
                    p, layer["gate"], m["input"], m["gate"], None, self.activation, wait=False
                )
                hidden = c["intermediate_size"]
                p.add(
                    self._pipeline("times", OUT=hidden),
                    [m["up"], m["gate"]],
                    [],
                    (hidden // 32, count),
                    32,
                )
                self._product(p, layer["down"], m["up"], m["made"])
                last = i + 1 == len(self.layers)
                scale = self.last_norm if last else self.layers[i + 1]["before"]
                self._add_norm(p, RMS, m["made"], scale, gain=layer["after_mlp"], to=m["input"])
            else:
                self._attend(p, layer, len(tiles), m["stream"])
                self._add_norm(p, LAYER, m["made"], *layer["norm"])
                self._product(
                    p, layer["up"], m["stream"], m["up"], layer["up_bias"], self.activation
                )
                self._product(p, layer["down"], m["up"], m["made"], layer["down_bias"])
                self._add_norm(p, LAYER, m["made"], *layer["norm_mlp"])
            if i % SPLIT == SPLIT - 1:
                p.split()
        self.seconds += float(self.gpu.run(p).sum())

        out = m["input" if self.gemma else "stream"].array(np.float32, count, dim)
        if self.pooling == "mean":
            vectors = np.add.reduceat(out, starts) / lengths[:, None].astype(np.float32)
        else:
            vectors = out[starts if self.pooling == "cls" else ends - 1]
        for dense in self.dense:
            vectors = dense(vectors)
        return vectors

    def close(self):
        self.gpu = None


def _bits(x: float) -> int:
    """A float as the integer that Program passes on."""
    return int(np.float32(x).view(np.int32))


class Batches:
    """Collects texts for an encoder. It is used like Scheduler, which is for language models."""

    def __init__(self, model: Encoder, max_tokens: int = STEP):
        self.model, self.max_tokens = model, max_tokens
        self.waiting: deque[Request] = deque()
        self.gpu_seconds = 0.0

    def add(self, request: Request):
        model = self.model
        only = "ranks documents" if model.can_rank else "makes embeddings"
        if request.rank and not model.can_rank:
            raise ValueError("this model cannot rank documents")
        if request.rank != model.can_rank or not request.embed:
            raise ValueError(f"this model only {only}")
        if not request.prompt:
            raise ValueError("the text is empty")
        if not request.rank and not 1 <= request.embed <= model.config.dim:
            raise ValueError(f"dimensions must be from 1 to {model.config.dim}")
        if len(request.prompt) > model.max_context:
            raise ValueError(
                f"the text has {len(request.prompt)} tokens, the limit is {model.max_context}"
            )
        self.waiting.append(request)

    def cancel(self, request: Request):
        if request in self.waiting:
            self.waiting.remove(request)
            request.finish_reason = "cancelled"

    @property
    def busy(self) -> bool:
        return bool(self.waiting)

    def step(self) -> list[tuple[Request, list[int]]]:
        """Runs as many of the waiting texts as fit into a step."""
        batch, room = [], self.max_tokens
        while self.waiting and (not batch or len(self.waiting[0].prompt) <= room):
            batch.append(self.waiting.popleft())
            room -= len(batch[-1].prompt)
        if not batch:
            return []
        before = self.model.seconds
        vectors = self.model.encode([(r.prompt, r.types) for r in batch])
        self.gpu_seconds += self.model.seconds - before
        for r, vector in zip(batch, vectors):
            if r.rank:
                r.score = float(vector[0])
            else:
                r.vector = vector[: r.embed].copy()
                if self.model.normalize:
                    r.vector /= np.linalg.norm(r.vector)
            r.finish_reason = "stop"
        return [(r, []) for r in batch]
