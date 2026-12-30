"""Takes images and sounds out of messages, and turns them into vectors that a language model
reads in place of tokens.

csrc/vision.metal and csrc/sound.metal have the kernels and say how things lie in memory.
"""

import base64
import hashlib
import io
import json
import math
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .diffusion import Checkpoint, turns
from .engine import EngineError
from .gpu import Gpu, Program
from .mmproj import Projector
from .scheduler import Insert
from .wav import MOST_SECONDS, RATE, SoundError, read_wav

HERE = Path(__file__).parent
FORMATS = ("JPEG", "PNG", "WEBP", "GIF")
MOST_PIXELS = 64_000_000  # of an image that is still to be decoded
MOST_BYTES = 32 << 20  # of its file
NO_RANGES = [0] * 6  # for kernels that do not look at them
KEPT = 32  # images and sounds whose vectors are remembered
WB = "weight", "bias"
QWEN = "qwen3_5", "qwen3_5_moe", "qwen4_moe"
SIZED = *QWEN, "mistral3"  # models whose images can have as many tokens as the user allows
# The tower of Mistral Small 3.1 and 3.2, for files that do not describe it.
PIXTRAL = {
    "model_type": "pixtral", "hidden_size": 1024, "intermediate_size": 4096, "head_dim": 64,
    "num_attention_heads": 16, "num_hidden_layers": 24, "patch_size": 14, "image_size": 1540,
    "rope_theta": 10000.0,
}  # fmt: skip
# Tokens of an image for these: the least, how many a user can allow, and how many are usual.
LEAST_TOKENS, MOST_TOKENS, USUAL_TOKENS = 64, 16384, 1024
# Layers per command buffer, so that text can go on between them, and with how many patches each
# gets its own.
TOGETHER, LARGE = 4, 4096


def read_config(path):
    """The config of a model. Some files of Mistral Small have a vision tower and do not say so,
    and others say so and have none. For a model in GGUF format, path is its Projector."""
    if isinstance(path, Projector):
        return path.config
    config = json.loads((Path(path) / "config.json").read_text())
    if config.get("model_type") == "mistral3":
        v = config.pop("vision_config", None) or {}
        if Pixtral.names.format(0) + "attention_norm.weight" in Checkpoint(Path(path)):
            config["vision_config"] = PIXTRAL | v
    return config


def open_checkpoint(path):
    return path if isinstance(path, Projector) else Checkpoint(Path(path))


class ImageError(ValueError):
    """An image that cannot be read."""


def open_image(source):
    """Reads an image from bytes, a path or a PIL image, and turns it as its camera was held."""
    from PIL import Image, ImageOps

    try:
        if isinstance(source, Image.Image):
            image = source
        else:
            if not isinstance(source, (bytes, bytearray, memoryview)):
                source = Path(source).read_bytes()
            if len(source) > MOST_BYTES:
                raise ImageError(f"images can have at most {MOST_BYTES >> 20} MB")
            image = Image.open(io.BytesIO(source), formats=FORMATS)
        if image.width * image.height > MOST_PIXELS:
            raise ImageError(f"images can have at most {MOST_PIXELS // 10**6} megapixels")
        if not image.width or not image.height:
            raise ImageError("the image is empty")
        return ImageOps.exif_transpose(image).convert("RGB")
    except ImageError:
        raise
    except Image.UnidentifiedImageError:
        raise ImageError(f"not an image, or not one of {', '.join(FORMATS)}") from None
    except Image.DecompressionBombError:
        raise ImageError("the image is too large") from None
    except (OSError, SyntaxError, ValueError, EOFError) as e:
        raise ImageError(f"cannot read the image: {e}") from None


def fit(width, height, unit, most):
    """The largest size of the same shape that has at most `most` squares of `unit` pixels."""
    factor = math.sqrt(most * unit**2 / (width * height))
    w, h = int(factor * width / unit), int(factor * height / unit)
    if not h:
        w, h = min(width // height, most), 1
    elif not w:
        w, h = 1, min(height // width, most)
    return w * unit, h * unit


def near(width, height, unit, least, most):
    """The size with whole squares of `unit` pixels that is closest, with `least` to `most` of
    them. This is how Qwen does it."""
    if max(width, height) > 200 * min(width, height):
        raise ImageError("an image can be at most 200 times as long as it is wide")
    w, h = round(width / unit), round(height / unit)
    if w * h > most:
        factor = math.sqrt(width * height / most)
        w, h = (max(1, int(side / factor)) for side in (width, height))
    elif w * h < least:
        factor = math.sqrt(width * height / least)
        w, h = (math.ceil(side / factor) for side in (width, height))
    # Very long images can still have too many, and so can small ones if most is not much more
    # than least.
    if w * h > most:
        w, h = min(w, max(1, most // h)), min(h, max(1, most // w))
    return w * unit, h * unit


def within(width, height, unit, edge, most):
    """The size with squares of `unit` pixels in which an image fits that is no longer than `edge`
    pixels. This is how Mistral does it, but with at most `most` squares."""
    ratio = max(width / edge, height / edge, 1)
    width, height = (max(1, int(side / ratio)) for side in (width, height))
    w, h = -(-width // unit), -(-height // unit)
    if w * h > most:
        w, h = (min(side, edge) // unit for side in fit(width, height, unit, most))
    return w * unit, h * unit


class Picture:
    """An image cut into patches, whose rows hold y, x and then the color, from 0 to 1."""

    def __init__(self, image, patch, pool, most, side=None, least=0, edge=None):
        """most is how many tokens it can have. With side, it gets this width and height, whatever
        its shape. With least, it keeps its size if that makes at least so many tokens, and with
        edge, if it is not longer than that."""
        from PIL import Image

        if side:
            size = side, side
        elif least:
            size = near(image.width, image.height, patch * pool, least, most)
        elif edge:
            size = within(image.width, image.height, patch * pool, edge, most)
        else:
            size = fit(image.width, image.height, patch * pool, most)
        if image.size != size:
            how = Image.Resampling.BILINEAR if side else Image.Resampling.BICUBIC
            image = image.resize(size, how)
        pixels = np.asarray(image, np.uint8)
        self.columns, self.rows = size[0] // patch, size[1] // patch
        self.grid = self.rows // pool, self.columns // pool
        self.tokens = math.prod(self.grid)
        self.pixels = pixels.reshape(self.rows, patch, self.columns, patch, 3).swapaxes(1, 2)
        self.digest = hashlib.sha256(repr(size).encode() + pixels.tobytes()).digest()

    def patches(self):
        return self.pixels.reshape(self.rows * self.columns, -1).astype(np.float32) / 255


def matrix(checkpoint, name, inputs):
    """A matrix as 32-bit floats, also if MLX quantized it."""
    if isinstance(checkpoint, Projector) or not checkpoint.quantized(name):
        return checkpoint.read(name + ".weight")
    scales, biases = (checkpoint.read(f"{name}.{x}") for x in ("scales", "biases"))
    outputs, groups = scales.shape
    file, start, size, _, _ = checkpoint._find(name + ".weight")
    bits = np.unpackbits(np.fromfile(file, np.uint8, size, offset=start), bitorder="little")
    bits = bits.reshape(outputs, groups, inputs // groups, -1)
    values = 2.0 ** np.arange(bits.shape[-1], dtype=np.float32)
    out = np.empty((outputs, inputs), np.float32)
    for i in range(0, outputs, 256):  # the bits take much more memory as floats
        part = slice(i, i + 256)
        codes = bits[part].astype(np.float32) @ values
        out[part] = (codes * scales[part, :, None] + biases[part, :, None]).reshape(-1, inputs)
    return out


def bits(*numbers):
    """Of floats, as kernels get them among whole numbers."""
    return np.array(numbers, np.float32).view(np.int32).tolist()


def ranges(checkpoint, *names):
    """The bits of the smallest and largest number for each of these inputs and outputs of
    matrices, as in "mlp.up_proj.input"."""
    return bits(*(float(checkpoint.read(f"{name}_{x}")) for name in names for x in ("min", "max")))


def rms_norm(x, eps):
    return x / np.sqrt(np.mean(x * x, -1, keepdims=True) + eps)


def layer_norm(x, weight, bias, eps=1e-5):
    x = x - x.mean(-1, keepdims=True)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * weight + bias


def gelu(x):
    """Without the usual approximation. That of erf() here is from Abramowitz and Stegun, 7.1.26,
    and has an error below 2e-7."""
    z = np.abs(x) * math.sqrt(0.5)
    t = 1 / (1 + 0.3275911 * z)
    series = 0.0
    for factor in (1.061405429, -1.453152027, 1.421413741, -0.284496736, 0.254829592):
        series = (series + factor) * t
    small = 0.5 * series * np.exp(-z * z)  # what of the normal distribution is beyond |x|
    return x * np.where(x < 0, small, 1 - small)


class Tower:
    """The vision transformer of Gemma 4."""

    biases = False  # and LayerNorm in place of RMSNorm
    plain = False  # only norms before the parts of a layer, and silu
    clips = False  # whether numbers have to stay in ranges from the checkpoint
    names = "vision_tower.encoder.layers.{}."
    linear = ".linear.weight"  # the end of the names of matrices
    first = "self_attn.q_proj"
    sources = ("vision.metal",)
    defines = ""  # more of them for the kernels

    def __init__(self, path, tensor=True):
        """path is the folder of the whole model, or a Projector."""
        self.read_config(path)
        self.checkpoint = c = open_checkpoint(path)
        for name in [k for k in c.tensors if k.startswith("model.vision_tower.")]:
            c.tensors[name.removeprefix("model.")] = c.tensors.pop(name)
        self.gpu = Gpu()
        self.tensor = tensor and self.gpu.has_accelerators
        self._compile()
        self._load()

    def read_config(self, path):
        c = read_config(path)
        reason = unsupported(c)
        if reason:
            raise EngineError(reason)
        v = c["vision_config"]
        self.dim, self.heads = v["hidden_size"], v["num_attention_heads"]
        self.head = v.get("head_dim") or self.dim // self.heads
        self.mlp, self.layers = v["intermediate_size"], v["num_hidden_layers"]
        self.patch, self.pool = v["patch_size"], v["pooling_kernel_size"]
        self.eps, self.theta = v["rms_norm_eps"], v["rope_parameters"]["rope_theta"]
        self.standardize = v.get("standardize", False)
        self.clips = v.get("use_clipped_linears", False)
        self.most = v["default_output_length"]
        self.wide = -(-self.mlp // 64) * 64
        self.room = -(-self.most * self.pool**2 // 64) * 64

    @classmethod
    def bytes_needed(cls, path, **options):
        """About how much memory the tower of a model takes."""
        t = cls.__new__(cls)
        vars(t).update(options)
        t.read_config(path)
        products = 2 if t.biases else 3
        weights = t.layers * 2 * t.dim * (4 * t.dim + products * t.wide)
        heads = t.heads * 2 * (2 * -(-t.head // 16) * 16 + -(-t.head // 64) * 64)
        return weights + t.room * (14 * t.dim + 4 * t.wide + heads) + (64 << 20)

    def _compile(self):
        c = self.checkpoint
        name = self.names.format(0) + self.first
        kind = c.kind(name + (".scales" if c.quantized(name) else self.linear))
        if kind not in ("BF16", "F16"):
            raise EngineError(f"cannot run a vision tower whose weights are {kind}")
        self.bfloat = kind == "BF16"
        # With layer norm or ranges, all numbers are small enough for the more precise type. In
        # Mistral Small, the largest one was 11,520, and this type ends at 65,504.
        small = self.biases or self.clips or self.plain
        self.type = "bfloat" if self.bfloat and not small else "half"
        source = "".join((HERE / name).read_text() for name in self.sources)
        head = (
            f"#define T {self.type}\n#define DIM {self.dim}\n"
            f"#define HEADS {self.heads}\n#define HEAD {self.head}\n#define EPS {self.eps!r}f\n"
            f"#define BIASES {int(self.biases)}\n#define CLIPS {int(self.clips)}\n"
            f"#define PLAIN {int(self.plain)}\n"
            f"{self.defines}"
        )
        if self.tensor:
            self.library = self.gpu.compile(f"{head}#define TENSOR 1\n#line 1\n{source}")
            wrong = self.gpu.memory(32 * 4)
            p = Program()
            p.add(
                self.gpu.pipeline(self.library, "layout_check", 0, 0, 0, 0), [wrong], [], (1,), 32
            )
            self.gpu.run(p)
            self.tensor = not wrong.array(np.uint32).any()
        if not self.tensor:
            self.library = self.gpu.compile(f"{head}#define TENSOR 0\n#line 1\n{source}", False)

    def _put(self, name, outputs, inputs, part=0, parts=1):
        """Puts a matrix into GPU memory, with zeros up to a multiple of 64 on both sides. It can be
        one of several parts with as many rows each."""
        if self.checkpoint.quantized(name):
            values = matrix(self.checkpoint, name, inputs)
            return self._stored(values[part * outputs :][:outputs], outputs, inputs)
        file, start, size, _, shape = self.checkpoint._find(name + self.linear)
        if list(shape) != [outputs * parts, inputs]:
            raise EngineError(f"{name} has the shape {shape}, not {[outputs, inputs]}")
        rows, columns = (-(-n // 64) * 64 for n in (outputs, inputs))
        size //= parts
        memory = self.gpu.memory(rows * columns * 2)
        stored = np.fromfile(file, np.uint16, size // 2, offset=start + part * size)
        if self.bfloat and self.type == "half":
            stored = (stored.astype(np.uint32) << 16).view(np.float32).astype(np.float16)
            stored = stored.view(np.uint16)
        memory.array(np.uint16, rows, columns)[:outputs, :inputs] = stored.reshape(outputs, -1)
        return memory

    def _stored(self, values, outputs, inputs):
        """Puts a matrix of floats into GPU memory, like _put."""
        rows, columns = (-(-n // 64) * 64 for n in (outputs, inputs))
        memory = self.gpu.memory(rows * columns * 2)
        if self.type == "half":
            values = values.astype(np.float16).view(np.uint16)
        else:
            values = ((values.view(np.uint32) + 0x8000) >> 16).astype(np.uint16)
        memory.array(np.uint16, rows, columns)[:outputs, :inputs] = values
        return memory

    def _floats(self, name, size=None):
        """A vector, with zeros up to a size."""
        x = self.checkpoint.read(name).astype(np.float32)
        return self.gpu.put(np.pad(x, (0, (size or len(x)) - len(x))))

    def _load(self):
        self._load_layers()
        self._load_ends()
        self._make_room()

    def _load_layers(self):
        dim, floats = self.dim, self._floats
        self.weights = []
        for i in range(self.layers):
            p = self.names.format(i)
            layer = {x: self._put(f"{p}self_attn.{x}_proj", dim, dim) for x in "qkvo"}
            layer["gate"] = self._put(p + "mlp.gate_proj", self.mlp, dim)
            layer["up"] = self._put(p + "mlp.up_proj", self.mlp, dim)
            layer["down"] = self._put(p + "mlp.down_proj", dim, self.mlp)
            for x in "qk":
                layer[x + "_norm"] = floats(f"{p}self_attn.{x}_norm.weight")
            for x in ("input", "post_attention", "pre_feedforward", "post_feedforward"):
                layer[x] = floats(f"{p}{x}_layernorm.weight")
            self._read_ranges(layer, p)
            self.weights.append(layer)

    def _read_ranges(self, layer, p):
        """Those that each kernel needs. Products that read the same have the same range for it."""

        def read(*names):
            return (
                ranges(self.checkpoint, *(p + name for name in names)) if self.clips else NO_RANGES
            )

        attention, mlp = "self_attn.{}_proj.{}put".format, "mlp.{}_proj.{}put".format
        layer["before_attention"] = read(attention("q", "in"))
        for x in "qkv":
            layer[x + "_range"] = read(attention(x, "out"))
        layer["o_range"] = read(attention("o", "in"))
        layer["between"] = read(attention("o", "out"), mlp("gate", "in"))
        layer["gate_ranges"] = read(mlp("gate", "out"), mlp("up", "out"), mlp("down", "in"))
        layer["after_mlp"] = read(mlp("down", "out"))

    def _load_ends(self):
        c = self.checkpoint
        embedder = "vision_tower.patch_embedder."
        self.embed = c.read(embedder + "input_proj.weight").T
        side = self.most * self.pool
        self.places = c.read(embedder + "position_embedding_table")[:, :side].copy()
        if self.standardize:
            self.bias = c.read("vision_tower.std_bias")
            self.scale = c.read("vision_tower.std_scale")
        self.project = matrix(c, "embed_vision.embedding_projection", self.dim).T

    def _make_room(self):
        gpu, dim = self.gpu, self.dim
        n, half = self.room, self.heads * self.room * 2
        self.stream = gpu.memory(n * dim * 4)
        self.x, self.made, self.q, self.k, self.v = (gpu.memory(n * dim * 2) for _ in range(5))
        self.gated, self.upped = (gpu.memory(n * self.wide * 2) for _ in range(2))
        self.heads_q, self.heads_k = (gpu.memory(half * -(-self.head // 16) * 16) for _ in range(2))
        self.heads_v = gpu.memory(half * -(-self.head // 64) * 64)
        self.turns = gpu.memory(n * self.head * 4)
        self.ones = gpu.put(np.ones(max(dim, self.head), np.float32))

    # ------------------------------------------------------------ operations

    def _product(self, p, n, inputs, outputs, x, weights, to, wait=True):
        pipeline = self.gpu.pipeline(self.library, "product", inputs, outputs, 0, 0)
        groups = -(-n // 32)
        if self.tensor:
            p.add(pipeline, [x, weights, to], [n], (outputs // 64, groups), 32, (), wait)
        else:
            shared = (4096, 4096)
            p.add(pipeline, [x, weights, to], [n], (outputs // 32, groups), 128, shared, wait)

    def _prepare(self, p, n, made, after, before, ranges=NO_RANGES):
        pipeline = self.gpu.pipeline(self.library, "prepare", 0, 0, int(made is not None), 0)
        memory = [self.stream, made or self.x, after or self.ones, before, self.x]
        p.add(pipeline, memory, ranges, (n,), self.dim // 4, (256,))

    def _attention(self, p, n, layer):
        gpu, lib, dim = self.gpu, self.library, self.dim
        for i, x in enumerate("qkv"):
            self._product(p, n, dim, dim, self.x, layer[x], getattr(self, x), i == 0)
        for i, x in enumerate("qkv"):
            pipeline = gpu.pipeline(lib, "rotate", 0, 0, 0, int(x == "v"))
            if self.biases:
                norm = layer[x + "_bias"]
            elif self.plain:
                norm = self.zeros
            else:
                norm = self.ones if x == "v" else layer[x + "_norm"]
            memory = [getattr(self, x), norm, self.turns, getattr(self, "heads_" + x)]
            constants = [self.room, *layer.get(x + "_range", NO_RANGES)]
            p.add(pipeline, memory, constants, (n, self.heads), 32, (), i == 0)
        pipeline = gpu.pipeline(lib, "attention", 0, 0, 0, 0)
        memory = [self.heads_q, self.heads_k, self.heads_v, self.made]
        threads, shared = 32, ()
        if not self.tensor:
            threads = min(256, gpu.threads(pipeline) // 32 * 32)
            row = self.head * 4
            shared = tuple(-(-s // 16) * 16 for s in (16 * row, 32 * row, 32 * row, 2048, 16 * row))
        groups = (-(-n // 16), self.heads)
        constants = [n, self.room, *layer.get("o_range", NO_RANGES)]
        p.add(pipeline, memory, constants, groups, threads, shared)
        self._product(p, n, dim, dim, self.made, layer["o"], self.q)

    def _mlp(self, p, n, layer):
        self._product(p, n, self.dim, self.wide, self.x, layer["gate"], self.gated)
        self._product(p, n, self.dim, self.wide, self.x, layer["up"], self.upped, False)
        count = n * self.wide // 4
        threads = 256
        p.add(self.gpu.pipeline(self.library, "gate", 0, 0, 0, 0),
              [self.gated, self.upped, self.gated], [count, *layer["gate_ranges"]],
              (-(-count // threads),), threads)  # fmt: skip
        self._product(p, n, self.wide, self.dim, self.gated, layer["down"], self.q)

    def encode(self, picture) -> np.ndarray:
        """The vectors of the tokens of an image, in the size of the language model."""
        n, dim = picture.rows * picture.columns, self.dim
        y, x = np.divmod(np.arange(n), picture.columns)
        h = (2 * picture.patches() - 1) @ self.embed + self.places[0, x] + self.places[1, y]
        self.stream.array(np.float32, n, dim)[:] = h
        half = self.head // 2
        self.turns.array(np.float32, n, half, 2)[:] = turns(
            np.stack([x, y], 1), (half, half), self.theta
        )
        p = Program()
        after = made = None
        clip = NO_RANGES[:2]
        for i, layer in enumerate(self.weights):
            self._prepare(p, n, made, after, layer["input"], clip + layer["before_attention"])
            self._attention(p, n, layer)
            norms = layer["post_attention"], layer["pre_feedforward"]
            self._prepare(p, n, self.q, *norms, layer["between"])
            self._mlp(p, n, layer)
            made, after, clip = self.q, layer["post_feedforward"], layer["after_mlp"]
            if i % TOGETHER == TOGETHER - 1:
                p.split()
        self._prepare(p, n, made, after, self.ones, clip + NO_RANGES)
        self.gpu.run(p)
        h = self.stream.array(np.float32, n, dim)
        k = self.pool
        h = h.reshape(picture.rows // k, k, picture.columns // k, k, dim).mean((1, 3))
        h = h.reshape(-1, dim) * math.sqrt(dim)
        if self.standardize:
            h = (h - self.bias) * self.scale
        return (rms_norm(h, self.eps) @ self.project).astype(np.float32)


class Siglip(Tower):
    """The vision transformer of Gemma 3. All images get the same size."""

    biases = True
    names = "vision_tower.vision_model.encoder.layers.{}."
    linear = ".weight"

    def read_config(self, path):
        c = read_config(path)
        reason = unsupported(c)
        if reason:
            raise EngineError(reason)
        v = c["vision_config"]
        self.dim, self.heads = v["hidden_size"], v["num_attention_heads"]
        self.head, self.mlp = self.dim // self.heads, v["intermediate_size"]
        self.layers, self.eps = v["num_hidden_layers"], v.get("layer_norm_eps", 1e-6)
        self.wide = -(-self.mlp // 64) * 64
        self.side = v["image_size"] // v["patch_size"]
        self.pool = self.side // math.isqrt(c.get("mm_tokens_per_image", 256))
        self.room = -(-(self.side**2) // 64) * 64

    def _load_layers(self):
        dim, mlp = self.dim, self.mlp
        self.weights = []
        for i in range(self.layers):
            p = self.names.format(i)
            layer = {}
            for x, name in zip("qkvo", ("q_proj", "k_proj", "v_proj", "out_proj")):
                layer[x] = self._put(f"{p}self_attn.{name}", dim, dim)
                layer[x + "_bias"] = self._floats(f"{p}self_attn.{name}.bias")
            layer["up"] = self._put(p + "mlp.fc1", mlp, dim)
            layer["up_bias"] = self._floats(p + "mlp.fc1.bias", self.wide)
            layer["down"] = self._put(p + "mlp.fc2", dim, mlp)
            layer["down_bias"] = self._floats(p + "mlp.fc2.bias")
            for x in ("1", "2"):
                layer["scale" + x] = self._floats(f"{p}layer_norm{x}.weight")
                layer["shift" + x] = self._floats(f"{p}layer_norm{x}.bias")
            self.weights.append(layer)

    def _load_ends(self):
        c = self.checkpoint
        embeddings = "vision_tower.vision_model.embeddings."
        embed = c.read(embeddings + "patch_embedding.weight")
        if embed.shape[-1] != 3:  # only MLX has the colors last
            embed = embed.transpose(0, 2, 3, 1)
        self.embed = embed.reshape(self.dim, -1).T
        self.bias = c.read(embeddings + "patch_embedding.bias")
        self.places = c.read(embeddings + "position_embedding.weight")
        self.last = [c.read(f"vision_tower.vision_model.post_layernorm.{x}") for x in WB]
        # Like the other norms of Gemma 3, this one is stored without the 1 in it.
        self.soft = 1 + c.read("multi_modal_projector.mm_soft_emb_norm.weight")
        self.project = c.read("multi_modal_projector.mm_input_projection_weight")

    def _make_room(self):
        gpu, dim, n, half = self.gpu, self.dim, self.room, self.heads * self.room * 2
        self.stream = gpu.memory(n * dim * 4)
        self.x, self.made, self.q, self.k, self.v = (gpu.memory(n * dim * 2) for _ in range(5))
        self.upped = gpu.memory(n * self.wide * 2)
        self.heads_q, self.heads_k = (gpu.memory(half * -(-self.head // 16) * 16) for _ in range(2))
        self.heads_v = gpu.memory(half * -(-self.head // 64) * 64)
        self.turns = gpu.memory(n * self.head * 4)
        self.turns.array(np.float32, n, self.head // 2, 2)[:] = 1, 0  # no rotation

    def _prepare(self, p, n, made, bias, layer, norm):
        pipeline = self.gpu.pipeline(self.library, "prepare", 0, 0, int(made is not None), 0)
        scale, shift = layer["scale" + norm], layer["shift" + norm]
        memory = [self.stream, made or self.x, bias or scale, scale, self.x, shift]
        p.add(pipeline, memory, [], (n,), self.dim // 4, (256,))

    def _mlp(self, p, n, layer):
        self._product(p, n, self.dim, self.wide, self.x, layer["up"], self.upped)
        count, threads = n * self.wide // 4, 256
        p.add(self.gpu.pipeline(self.library, "gate", 0, self.wide, 0, 0),
              [self.upped, layer["up_bias"], self.upped], [count], (-(-count // threads),), threads)  # fmt: skip
        self._product(p, n, self.wide, self.dim, self.upped, layer["down"], self.q)

    def _run(self, h):
        """What all layers make of the patches."""
        n = len(h)
        self.stream.array(np.float32, n, self.dim)[:] = h
        p = Program()
        made = bias = None
        for i, layer in enumerate(self.weights):
            self._prepare(p, n, made, bias, layer, "1")
            self._attention(p, n, layer)
            self._prepare(p, n, self.q, layer["o_bias"], layer, "2")
            self._mlp(p, n, layer)
            made, bias = self.q, layer["down_bias"]
            if i % TOGETHER == TOGETHER - 1 or n > LARGE:
                p.split()
        self._prepare(p, n, made, bias, layer, "1")
        self.gpu.run(p)
        return self.stream.array(np.float32, n, self.dim)

    def encode(self, picture) -> np.ndarray:
        h = self._run((2 * picture.patches() - 1) @ self.embed + self.bias + self.places)
        h = layer_norm(h, *self.last, self.eps)
        k, m = self.pool, self.side // self.pool
        h = h.reshape(m, k, m, k, self.dim).mean((1, 3)).reshape(-1, self.dim)
        return (rms_norm(h, self.eps) * self.soft @ self.project).astype(np.float32)


class Grid(Siglip):
    """The vision transformer of Qwen3.5 and later. Images keep their shape, and four patches make
    a token."""

    names = "vision_tower.blocks.{}."
    first = "attn.qkv"
    eps, theta = 1e-6, 10000.0

    def __init__(self, path, tensor=True, most=USUAL_TOKENS):
        """most is how many tokens an image can have."""
        self.most = most
        super().__init__(path, tensor)

    def read_config(self, path):
        c = read_config(path)
        reason = unsupported(c)
        if reason:
            raise EngineError(reason)
        v = c["vision_config"]
        self.dim, self.heads, self.layers = v["hidden_size"], v["num_heads"], v["depth"]
        self.head, self.mlp = self.dim // self.heads, v["intermediate_size"]
        self.wide = -(-self.mlp // 64) * 64
        self.pool, self.side = v["spatial_merge_size"], math.isqrt(v["num_position_embeddings"])
        self.room = -(-self.most * self.pool**2 // 64) * 64

    def _load_layers(self):
        dim, mlp = self.dim, self.mlp
        self.weights = []
        for i in range(self.layers):
            p = self.names.format(i)
            bias = np.split(self.checkpoint.read(p + "attn.qkv.bias").astype(np.float32), 3)
            layer = {}
            for j, x in enumerate("qkv"):
                layer[x] = self._put(p + "attn.qkv", dim, dim, j, 3)
                layer[x + "_bias"] = self.gpu.put(bias[j])
            layer["o"] = self._put(p + "attn.proj", dim, dim)
            layer["o_bias"] = self._floats(p + "attn.proj.bias")
            layer["up"] = self._put(p + "mlp.linear_fc1", mlp, dim)
            layer["up_bias"] = self._floats(p + "mlp.linear_fc1.bias", self.wide)
            layer["down"] = self._put(p + "mlp.linear_fc2", dim, mlp)
            layer["down_bias"] = self._floats(p + "mlp.linear_fc2.bias")
            for x in ("1", "2"):
                layer["scale" + x] = self._floats(f"{p}norm{x}.weight")
                layer["shift" + x] = self._floats(f"{p}norm{x}.bias")
            self.weights.append(layer)

    def _load_ends(self):
        c, p = self.checkpoint, "vision_tower."
        embed = c.read(p + "patch_embed.proj.weight")
        if embed.ndim == 2:  # some files have it as a matrix, with the colors first
            size = math.isqrt(embed.shape[1] // 6)
            embed = embed.reshape(-1, 3, 2, size, size)
        if embed.shape[-1] != 3:  # only MLX has the colors last
            embed = embed.transpose(0, 2, 3, 4, 1)
        # It is made for two frames of a video, and an image is both of them.
        self.embed = embed.sum(1).reshape(self.dim, -1).T
        self.bias = c.read(p + "patch_embed.proj.bias")
        self.places = c.read(p + "pos_embed.weight").reshape(self.side, self.side, -1)
        self.norm = [c.read(f"{p}merger.norm.{x}") for x in WB]
        self.merge = [c.read(f"{p}merger.linear_fc{i}.{x}") for i in (1, 2) for x in WB]

    def _between(self, count):
        """For count places in a row over the whole table: the two next to each, and how far it is
        from the first to the second."""
        at = np.arange(count) * ((self.side - 1) / max(count - 1, 1))
        first = at.astype(int)
        return first, np.minimum(first + 1, self.side - 1), (at - first).astype(np.float32)

    def encode(self, picture) -> np.ndarray:
        rows, columns, k = picture.rows, picture.columns, self.pool
        n = rows * columns
        first, second, far = self._between(rows)
        far = far[:, None, None]
        table = self.places[first] * (1 - far) + self.places[second] * far
        first, second, far = self._between(columns)
        far = far[:, None]
        places = table[:, first] * (1 - far) + table[:, second] * far
        y, x = np.divmod(np.arange(n), columns)
        half = self.head // 2
        self.turns.array(np.float32, n, half, 2)[:] = turns(
            np.stack([y, x], 1), (half, half), self.theta
        )
        h = (2 * picture.patches() - 1) @ self.embed + self.bias + places.reshape(n, -1)
        h = layer_norm(self._run(h), *self.norm, self.eps)
        h = h.reshape(rows // k, k, columns // k, k, -1).swapaxes(1, 2)
        first, first_bias, second, second_bias = self.merge
        h = gelu(h.reshape(picture.tokens, -1) @ first.T + first_bias)
        return (h @ second.T + second_bias).astype(np.float32)


class Pixtral(Tower):
    """The vision transformer of Mistral Small 3.1 and 3.2. Images keep their shape, and four
    patches make a token."""

    plain = True
    names = "vision_tower.vision_model.transformer.layers.{}."
    linear = ".weight"
    first = "attention.q_proj"
    mean = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
    deviation = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)

    def __init__(self, path, tensor=True, most=USUAL_TOKENS):
        """most is how many tokens an image can have."""
        self.most = most
        super().__init__(path, tensor)

    def read_config(self, path):
        c = read_config(path)
        reason = unsupported(c)
        if reason:
            raise EngineError(reason)
        v = c["vision_config"]
        self.dim, self.heads = v["hidden_size"], v["num_attention_heads"]
        self.head, self.layers = self.dim // self.heads, v["num_hidden_layers"]
        self.mlp, self.theta, self.eps = v["intermediate_size"], v["rope_theta"], 1e-5
        self.wide = -(-self.mlp // 64) * 64
        self.pool, self.text = c.get("spatial_merge_size", 2), c["text_config"]["hidden_size"]
        self.text_eps = c["text_config"].get("rms_norm_eps", 1e-5)
        self.room = -(-self.most * self.pool**2 // 64) * 64

    @classmethod
    def bytes_needed(cls, path, **options):
        t = cls.__new__(cls)
        vars(t).update(options)
        t.read_config(path)
        project = (t.dim * t.pool) ** 2 + t.dim * t.text + t.text**2  # numbers of 32 bits
        return super().bytes_needed(path, **options) + 4 * project

    def _load_layers(self):
        dim, mlp = self.dim, self.mlp
        self.weights = []
        for i in range(self.layers):
            p = self.names.format(i)
            layer = {x: self._put(f"{p}attention.{x}_proj", dim, dim) for x in "qkvo"}
            layer["gate"] = self._put(p + "feed_forward.gate_proj", mlp, dim)
            layer["up"] = self._put(p + "feed_forward.up_proj", mlp, dim)
            layer["down"] = self._put(p + "feed_forward.down_proj", dim, mlp)
            layer["norm1"] = self._floats(p + "attention_norm.weight")
            layer["norm2"] = self._floats(p + "ffn_norm.weight")
            layer["gate_ranges"] = NO_RANGES
            self.weights.append(layer)

    def _load_ends(self):
        c, p, k = self.checkpoint, "multi_modal_projector.", self.pool
        self.embed = c.read("vision_tower.vision_model.patch_conv.weight").reshape(self.dim, -1).T
        self.first_norm = c.read("vision_tower.vision_model.ln_pre.weight")
        self.norm = c.read(p + "norm.weight")
        # It has each number of the four patches next to each other, and here it is patch by patch.
        merge = matrix(c, p + "patch_merger.merging_layer", self.dim * k * k)
        self.merge = merge.reshape(-1, self.dim, k * k).swapaxes(1, 2).reshape(len(merge), -1).T
        self.project = matrix(c, p + "linear_1", self.dim).T, matrix(c, p + "linear_2", self.text).T

    def _make_room(self):
        super()._make_room()
        self.zeros = self.gpu.put(np.zeros(self.dim, np.float32))

    def encode(self, picture) -> np.ndarray:
        rows, columns, k = picture.rows, picture.columns, self.pool
        n, dim, half = rows * columns, self.dim, self.head // 2
        pixels = picture.patches().reshape(n, -1, 3)
        h = ((pixels - self.mean) / self.deviation).reshape(n, -1) @ self.embed
        self.stream.array(np.float32, n, dim)[:] = rms_norm(h, self.eps) * self.first_norm
        # Every second frequency is for the row, and the others are for the column.
        speed = self.theta ** (-np.arange(half) / half)
        y, x = np.divmod(np.arange(n), columns)
        angle = np.concatenate([y[:, None] * speed[::2], x[:, None] * speed[1::2]], 1)
        turned = np.stack([np.cos(angle), np.sin(angle)], -1)
        self.turns.array(np.float32, n, half, 2)[:] = turned
        p = Program()
        made = None
        for i, layer in enumerate(self.weights):
            self._prepare(p, n, made, None, layer["norm1"])
            self._attention(p, n, layer)
            self._prepare(p, n, self.q, None, layer["norm2"])
            self._mlp(p, n, layer)
            made = self.q
            if i % TOGETHER == TOGETHER - 1 or n > LARGE:
                p.split()
        self._prepare(p, n, made, None, self.ones)
        self.gpu.run(p)
        h = rms_norm(self.stream.array(np.float32, n, dim), self.text_eps) * self.norm
        h = h.reshape(rows // k, k, columns // k, k, -1).swapaxes(1, 2)
        first, second = self.project
        h = gelu(h.reshape(picture.tokens, -1) @ self.merge @ first)
        return (h @ second).astype(np.float32)


class Ears(Tower):
    """What hears sound in Gemma 4 E2B and E4B: two convolutions that turn four pieces of 10 ms into
    a token, which the CPU does, and a conformer."""

    names = "audio_tower.layers.{}."
    sources = "vision.metal", "sound.metal"

    def read_config(self, path):
        c = read_config(path)
        reason = deaf(c)
        if reason:
            raise EngineError(reason)
        a = c["audio_config"]
        self.dim, self.heads = a["hidden_size"], a["num_attention_heads"]
        self.head, self.layers = self.dim // self.heads, a["num_hidden_layers"]
        self.wide, self.eps = 4 * self.dim, a["rms_norm_eps"]
        self.window, self.taps = a["attention_context_left"] - 1, a["conv_kernel_size"]
        self.factor = a["residual_weight"]
        self.clips = a["use_clipped_linears"]
        self.room = -(-Speech.tokens_of(MOST_SECONDS * RATE) // 64) * 64
        self.defines = f"#define WINDOW {self.window}\n#define TAPS {self.taps}\n"

    @classmethod
    def bytes_needed(cls, path):
        t = cls.__new__(cls)
        t.read_config(path)
        weights = t.layers * 2 * t.dim * (4 * t.wide + 7 * t.dim)
        # The rest is mostly for the convolutions.
        return weights + t.room * (14 * t.dim + 2 * t.wide) + (256 << 20)

    def _load_layers(self):
        dim, floats, clips = self.dim, self._floats, self.clips
        # How far away a token is, as waves of different lengths.
        steps = np.exp(np.arange(dim // 2) * (-math.log(10000) / (dim // 2 - 1)))
        angles = np.arange(self.window)[:, None] * steps
        waves = np.concatenate([np.sin(angles), np.cos(angles)], 1).astype(np.float32)
        self.weights = []
        for i in range(self.layers):
            p = self.names.format(i)

            def read(*names, p=p):
                return ranges(self.checkpoint, *(p + x for x in names)) if clips else NO_RANGES

            layer = {}
            for x in ("1", "2"):
                f = f"feed_forward{x}."
                layer["up" + x] = self._put(f"{p}{f}ffw_layer_1", self.wide, dim)
                layer["down" + x] = self._put(f"{p}{f}ffw_layer_2", dim, self.wide)
                layer["pre" + x] = floats(f"{p}{f}pre_layer_norm.weight")
                layer["post" + x] = floats(f"{p}{f}post_layer_norm.weight")
                layer["bend" + x] = read(f + "ffw_layer_1.output", f + "ffw_layer_2.input")
            for x in "qkv":
                layer[x] = self._put(f"{p}self_attn.{x}_proj", dim, dim)
            layer["o"] = self._put(p + "self_attn.post", dim, dim)
            layer["start"] = self._put(p + "lconv1d.linear_start", 2 * dim, dim)
            layer["end"] = self._put(p + "lconv1d.linear_end", dim, dim)
            for x in ("norm_pre_attn", "norm_post_attn", "norm_out", "lconv1d.pre_layer_norm",
                      "lconv1d.conv_norm"):  # fmt: skip
                layer[x] = floats(f"{p}{x}.weight")
            taps = self.checkpoint.read(p + "lconv1d.depthwise_conv1d.weight")
            layer["taps"] = self.gpu.put(taps.reshape(dim, self.taps).T.astype(np.float32))
            scale = np.logaddexp(0, self.checkpoint.read(p + "self_attn.per_dim_scale"))
            scale = scale / (math.sqrt(self.head) * math.log(2))
            layer["scale"] = self.gpu.put(scale.astype(np.float32))
            far = waves @ self.checkpoint.read(p + "self_attn.relative_k_proj.weight").T
            layer["far"] = self.gpu.put(far.astype(np.float32))
            q, k, v, post = (f"self_attn.{x}" for x in ("q_proj", "k_proj", "v_proj", "post"))
            start, end = "lconv1d.linear_start", "lconv1d.linear_end"
            two, one = "feed_forward1.ffw_layer_2.output", "feed_forward2.ffw_layer_1.input"
            layer["first"] = read("feed_forward1.ffw_layer_1.input")[:2]
            layer["to_attention"] = read(two, q + ".input")[:4]
            layer["listen"] = read(q + ".output", k + ".output", v + ".output", post + ".input")
            layer["to_convolution"] = read(post + ".output", start + ".input")[:4]
            layer["convolve"] = read(start + ".output", end + ".input")
            layer["to_second"] = read(end + ".output", one)[:4]
            layer["last"] = read("feed_forward2.ffw_layer_2.output")[:2]
            if not clips:
                layer["listen"] = [0] * 8
            self.weights.append(layer)

    def _load_ends(self):
        c, p = self.checkpoint, "audio_tower.subsample_conv_projection."
        self.convolutions = []
        for i in (0, 1):
            w = c.read(f"{p}layer{i}.conv.weight")
            if w.shape[-1] == 3:  # only MLX has the channels last
                w = w.transpose(0, 2, 3, 1)
            norm = c.read(f"{p}layer{i}.norm.weight")
            self.convolutions.append((w.reshape(len(w), -1).T, norm))
        self.embed = c.read(p + "input_proj_linear.weight").T
        self.out = c.read("audio_tower.output_proj.weight").T
        self.out_bias = c.read("audio_tower.output_proj.bias")
        self.project = matrix(c, "embed_audio.embedding_projection", len(self.out_bias)).T

    def _make_room(self):
        gpu, n, dim = self.gpu, self.room, self.dim
        self.stream = gpu.memory(n * dim * 4)
        self.x, self.made, self.q, self.k, self.v = (gpu.memory(n * dim * 2) for _ in range(5))
        self.upped = gpu.memory(n * self.wide * 2)
        self.ones = gpu.put(np.ones(dim, np.float32))

    def _step(self, p, n, before, ranges, adds=0, after=None, last=None, factor=1.0):
        pipeline = self.gpu.pipeline(self.library, "step", 0, 0, adds, 0, int(last is not None))
        ones = self.ones
        memory = [self.stream, self.made, after or ones, last or ones, before, self.x]
        p.add(pipeline, memory, [*ranges, *bits(factor)], (n,), self.dim // 4, (256,))

    def _mlp(self, p, n, layer, which):
        self._product(p, n, self.dim, self.wide, self.x, layer["up" + which], self.upped)
        count, threads = n * self.wide // 4, 256
        p.add(self.gpu.pipeline(self.library, "bend", 0, 0, 0, 0, 0), [self.upped],
              [count, *layer["bend" + which]], (-(-count // threads),), threads)  # fmt: skip
        self._product(p, n, self.wide, self.dim, self.upped, layer["down" + which], self.made)

    def _attention(self, p, n, layer):
        dim = self.dim
        for i, x in enumerate("qkv"):
            self._product(p, n, dim, dim, self.x, layer[x], getattr(self, x), i == 0)
        pipeline = self.gpu.pipeline(self.library, "listen", 0, 0, 0, 0, 0)
        memory = [self.q, self.k, self.v, layer["scale"], layer["far"], self.x]
        constants = [*layer["listen"], *bits(math.log(1 + math.e) / math.log(2))]
        p.add(pipeline, memory, constants, (n, self.heads), 32)
        self._product(p, n, dim, dim, self.x, layer["o"], self.made)

    def _convolve(self, p, n, layer):
        dim = self.dim
        self._product(p, n, dim, 2 * dim, self.x, layer["start"], self.upped)
        pipeline = self.gpu.pipeline(self.library, "convolve", 0, 0, 0, 0, 0)
        memory = [self.upped, layer["taps"], layer["lconv1d.conv_norm"], self.x]
        p.add(pipeline, memory, layer["convolve"], (n,), dim // 4, (256,))
        self._product(p, n, dim, dim, self.x, layer["end"], self.made)

    def hear(self, sound) -> np.ndarray:
        """The vectors of the tokens of a sound, in the size of the language model."""
        h = sound.features[..., None]
        for weights, norm in self.convolutions:
            h = np.pad(h, ((1, 1), (1, 1), (0, 0)))
            h = np.lib.stride_tricks.sliding_window_view(h, (3, 3), (0, 1))[::2, ::2]
            h = np.moveaxis(h, 2, -1)
            h = h.reshape(*h.shape[:2], -1) @ weights
            h = np.maximum(layer_norm(h, norm, 0, self.eps), 0)
        n, dim = sound.tokens, self.dim
        self.stream.array(np.float32, n, dim)[:] = h.reshape(n, -1) @ self.embed
        p = Program()
        first = self.weights[0]
        self._step(p, n, first["pre1"], NO_RANGES[:2] + first["first"])
        for i, layer in enumerate(self.weights):
            self._mlp(p, n, layer, "1")
            self._step(p, n, layer["norm_pre_attn"], layer["to_attention"], 1, layer["post1"],
                       factor=self.factor)  # fmt: skip
            self._attention(p, n, layer)
            after = layer["norm_post_attn"]
            self._step(p, n, layer["lconv1d.pre_layer_norm"], layer["to_convolution"], 1, after)
            self._convolve(p, n, layer)
            self._step(p, n, layer["pre2"], layer["to_second"], 2)
            self._mlp(p, n, layer, "2")
            more = i + 1 < self.layers
            before = self.weights[i + 1]["pre1"] if more else self.ones
            limits = layer["last"] + (self.weights[i + 1]["first"] if more else layer["last"])
            self._step(p, n, before, limits, 1, layer["post2"], layer["norm_out"], self.factor)
            if i % TOGETHER == TOGETHER - 1:
                p.split()
        self.gpu.run(p)
        h = self.stream.array(np.float32, n, dim) @ self.out + self.out_bias
        return (rms_norm(h, self.eps) @ self.project).astype(np.float32)


class Patches:
    """What the larger models without a tower have: Gemma 4 12B only projects large patches and
    pieces of sound. That is little work, so the CPU does it."""

    def __init__(self, path, tensor=True):
        c, config = open_checkpoint(path), read_config(path)
        v, a = config.get("vision_config"), config.get("audio_config")
        if v:
            inputs, dim = 3 * v["model_patch_size"] ** 2, v["mm_embed_dim"]
            self.eps = v["rms_norm_eps"]
            self.dense = matrix(c, "vision_embedder.patch_dense", inputs).T
            self.bias = c.read("vision_embedder.patch_dense.bias")
            self.places = c.read("vision_embedder.pos_embedding")
            self.norms = [
                [c.read(f"vision_embedder.{name}.{x}") for x in WB]
                for name in ("patch_ln1", "patch_ln2", "pos_norm")
            ]
            self.project = matrix(c, "embed_vision.embedding_projection", dim).T
        if a:
            self.piece, self.sound_eps = a["audio_samples_per_token"], a["rms_norm_eps"]
            self.project_sound = matrix(c, "embed_audio.embedding_projection", self.piece).T

    def encode(self, picture) -> np.ndarray:
        first, second, last = self.norms
        y, x = np.divmod(np.arange(picture.tokens), picture.columns)
        h = layer_norm(picture.patches(), *first) @ self.dense + self.bias
        h = layer_norm(h, *second) + self.places[x, 0] + self.places[y, 1]
        return rms_norm(layer_norm(h, *last), self.eps) @ self.project

    @staticmethod
    def bytes_needed(path):
        return 256 << 20

    def hear(self, sound) -> np.ndarray:
        return rms_norm(sound.pieces, self.sound_eps) @ self.project_sound


class Sound:
    """A sound cut into the pieces that tokens stand for."""

    def __init__(self, samples, piece):
        self.tokens = -(-len(samples) // piece)
        self.pieces = np.zeros((self.tokens, piece), np.float32)
        self.pieces.reshape(-1)[: len(samples)] = samples
        self.digest = hashlib.sha256(b"sound" + self.pieces.tobytes()).digest()


def mel_filters(count=128, bins=257):
    """How much each frequency counts for each of the bands that models hear, which get wider the
    higher they are."""
    top = 2595 * math.log10(1 + RATE / 2 / 700)
    ends = 700 * (10 ** (np.linspace(0, top, count + 2) / 2595) - 1)
    hertz = np.linspace(0, RATE / 2, bins)[:, None]
    up = (hertz - ends[:-2]) / (ends[1:-1] - ends[:-2])
    down = (ends[2:] - hertz) / (ends[2:] - ends[1:-1])
    return np.maximum(0, np.minimum(up, down))


class Speech:
    """A sound as the loudness of 128 bands, for every 10 ms."""

    HOP, FRAME = 160, 320

    def __init__(self, samples):
        hop, frame = self.HOP, self.FRAME
        samples = np.asarray(samples, np.float32)
        samples = np.pad(samples, (hop, max(0, hop + 1 - len(samples))))
        # A piece counts only if there is a sample after it.
        starts = np.arange((len(samples) - frame - 1) // hop + 1) * hop
        self.tokens = self.tokens_of(len(samples) - hop)
        window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(frame) / frame)
        pieces = samples[starts[:, None] + np.arange(frame)] * window
        loud = np.abs(np.fft.rfft(pieces, 512)) @ mel_filters()
        self.features = np.log(loud + 0.001).astype(np.float32)
        self.digest = hashlib.sha256(b"speech" + samples.tobytes()).digest()

    @classmethod
    def tokens_of(cls, samples):
        return -(-max(1, (samples - 1) // cls.HOP) // 4)


def unsupported(config):
    """Why the images of a model cannot be used, or None if they can."""
    v = config.get("vision_config")
    if not v:
        return "this model cannot see images"
    if config.get("model_type") == "gemma4_unified":
        return None
    if config.get("model_type") == "gemma3" and v.get("model_type") == "siglip_vision_model":
        side = v["image_size"] // v["patch_size"]
        simple = (
            v.get("hidden_act", "gelu_pytorch_tanh") == "gelu_pytorch_tanh"
            and not v.get("vision_use_head")
            and side % math.isqrt(config.get("mm_tokens_per_image", 256)) == 0
        )
        return None if simple else "this vision tower has a shape that is not supported"
    if config.get("model_type") == "mistral3" and v["model_type"] == "pixtral":
        # Some files say that its activation is gelu, which Mistral has corrected to silu.
        dim, heads = v["hidden_size"], v["num_attention_heads"]
        simple = (
            dim % 64 == 0
            and v.get("head_dim", dim // heads) * heads == dim
            and dim // heads % 8 == 0
            and config.get("vision_feature_layer", -1) == -1
            and config.get("projector_hidden_act", "gelu") == "gelu"
            and not config.get("multimodal_projector_bias")
        )
        return None if simple else "this vision tower has a shape that is not supported"
    if config.get("model_type") in QWEN and v.get("model_type", "").removesuffix("_vision") in QWEN:
        rope = config["text_config"].get("rope_parameters") or {}
        dim, heads = v["hidden_size"], v["num_heads"]
        simple = (
            v.get("hidden_act", "gelu_pytorch_tanh") == "gelu_pytorch_tanh"
            and not v.get("deepstack_visual_indexes")
            and v.get("temporal_patch_size", 2) == 2
            and dim % 64 == 0
            and dim // heads % 8 == 0
            and rope.get("mrope_interleaved")
            and rope.get("mrope_section") == [11, 11, 10]
        )
        return None if simple else "this vision tower has a shape that is not supported"
    if v.get("model_type") != "gemma4_vision" or config.get("model_type") != "gemma4":
        return "images are not supported with this model yet"
    dim, heads = v["hidden_size"], v["num_attention_heads"]
    head = v.get("head_dim") or dim // heads
    simple = (
        v.get("num_key_value_heads", heads) == heads
        and head * heads == dim
        and dim % 64 == 0
        and head % 8 == 0
        and head <= 128
        and v.get("hidden_activation", "gelu_pytorch_tanh") == "gelu_pytorch_tanh"
        and not v.get("attention_bias")
    )
    return None if simple else "this vision tower has a shape that is not supported"


def deaf(config):
    """Why the sounds that a model hears cannot be used, or None if they can."""
    if not config.get("audio_config"):
        return "this model cannot hear sound"
    if config.get("model_type") == "gemma4_unified":
        return None
    a = config["audio_config"]
    if config.get("model_type") != "gemma4" or a.get("model_type") != "gemma4_audio":
        return "sound is not supported with this model yet"
    dim, heads = a["hidden_size"], a["num_attention_heads"]
    simple = (
        dim % 64 == 0
        and dim % heads == 0
        and dim // heads in (32, 64, 128)
        and a.get("hidden_act", "silu") == "silu"
        and a.get("attention_logit_cap", 50) == 50
        and a.get("attention_context_right", 0) == 0
        and a["attention_chunk_size"] == a["attention_context_left"] - 1
        and len(a["subsampling_conv_channels"]) == 2
    )
    return None if simple else "what hears sound has a shape that is not supported"


def tower_of(config, kind="image"):
    """The class that encodes the images or the sounds of a model."""
    if kind == "audio" and config["model_type"] == "gemma4":
        return Ears
    if config["model_type"] in QWEN:
        return Grid
    kinds = {"gemma4_unified": Patches, "gemma3": Siglip, "mistral3": Pixtral}
    return kinds.get(config["model_type"], Tower)


def tower_bytes(path, image_tokens=USUAL_TOKENS) -> int:
    """About how much memory the images and sounds of a model take, or 0 without any."""
    config = read_config(path)
    makers = {tower_of(config, kind) for kind, reason in
              (("image", unsupported(config)), ("audio", deaf(config))) if not reason}  # fmt: skip
    options = {"most": image_tokens} if config.get("model_type") in SIZED else {}
    return sum(make.bytes_needed(path, **options) for make in makers)


# ---------------------------------------------------------------- messages


def take_media(messages, local=False):
    """Replaces the images and sounds in the messages of a chat with parts that chat templates
    know.

    Returns the messages, and "image" or "audio" with the bytes or whatever else open_image reads
    for each of them. local is whether the messages may name files. Those of a server's clients
    may not.
    """
    media = []

    def part_of(part):
        kind = part.get("type") if isinstance(part, dict) else None
        if kind in ("video", "video_url"):
            raise ValueError("videos are not supported in messages")
        source = part.get(kind) if kind else None
        if kind in ("image", "image_url"):
            if kind == "image_url" and isinstance(source, dict):
                source = source.get("url")
            media.append(("image", _image(source, local)))
        elif kind in ("audio", "input_audio"):
            media.append(("audio", _sound(source, local)))
        elif kind == "audio_url":
            raise SoundError("sound must be sent as input_audio, with its data in base64")
        else:
            return part
        return {"type": media[-1][0]}

    def message_of(message):
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            return message
        return message | {"content": [part_of(part) for part in content]}

    return [message_of(m) for m in messages], media


def _decode(data, error, what):
    if len(data) > MOST_BYTES * 4 // 3 + 4:
        raise error(f"{what} can have at most {MOST_BYTES >> 20} MB")
    try:
        return base64.b64decode(data, validate=True)
    except ValueError:
        raise error(f"the base64 data of {what} is broken") from None


def _image(source, local):
    if isinstance(source, str):
        head, comma, data = source.partition(",")
        if head[:11].lower() == "data:image/" and head.lower().endswith(";base64") and comma:
            return _decode(data, ImageError, "an image")
        if head[:5].lower() == "data:" or "://" in source[:16] or not local:
            raise ImageError(
                "images must be sent in the message itself, as data:image/png;base64,... or "
                "another format. Addresses are not fetched"
            )
    elif not local or source is None:
        raise ImageError("an image needs a url with its data")
    return source


def _sound(source, local):
    if isinstance(source, dict):
        if source.get("format") != "wav":
            raise SoundError("the format of a sound must be wav")
        if not isinstance(source.get("data"), str):
            raise SoundError("input_audio needs data in base64")
        return _decode(source["data"], SoundError, "a sound")
    if not local or source is None:
        raise SoundError("input_audio needs data in base64, and a format")
    return source


class Senses:
    """Encodes images and sounds for a language model. What that needs is loaded when the first
    one comes."""

    def __init__(self, path, model, missing=None):
        """path is a folder, or the Projector of a model in GGUF format. If that has none, missing
        says why."""
        self.path, self.model = path, model
        if missing:
            self.config = {}
            self.reasons = dict.fromkeys(("image", "audio"), missing)
        else:
            self.config = read_config(path)
            self.reasons = {"image": unsupported(self.config), "audio": deaf(self.config)}
        self.qwen = self.config.get("model_type") in QWEN
        self.mistral = self.config.get("model_type") == "mistral3"
        old = self.config.get("model_type") == "gemma3"
        text = self.config.get("text_config", {})
        self.whole = old or text.get("use_bidirectional_attention") == "vision"
        if not model.can_see:
            why = (
                "there is not enough memory for images and sound: lower the context "
                "(--max-context) or the size of the KV cache (--kv-gb)"
            )
            if not model.image_tokens:
                why = "images and sound are turned off (--image-tokens 0)"
            self.reasons = {kind: reason or why for kind, reason in self.reasons.items()}
        self._towers = {}
        self._lock = threading.Lock()
        self._known = OrderedDict()  # digest -> vectors, last used last

    def _open(self, kind, source):
        """A Picture or a Sound."""
        if self.reasons[kind]:
            raise ValueError(self.reasons[kind])
        if kind == "audio":
            piece = self.config["audio_config"].get("audio_samples_per_token")
            samples = self._samples(source)
            return Sound(samples, piece) if piece else Speech(samples)
        v = self.config["vision_config"]
        if self.qwen:
            most = self.model.image_tokens
            sizes = v["patch_size"], v["spatial_merge_size"], most, None, LEAST_TOKENS
        elif self.mistral:
            pool, most = self.config.get("spatial_merge_size", 2), self.model.image_tokens
            sizes = v["patch_size"], pool, most, None, 0, v["image_size"]
        elif "model_patch_size" in v:
            sizes = v["model_patch_size"], 1, v["num_soft_tokens"]
        elif "image_size" in v:
            tokens = self.config.get("mm_tokens_per_image", 256)
            pool = v["image_size"] // v["patch_size"] // math.isqrt(tokens)
            sizes = v["patch_size"], pool, tokens, v["image_size"]
        else:
            sizes = v["patch_size"], v["pooling_kernel_size"], v["default_output_length"]
        return Picture(open_image(source), *sizes)

    @staticmethod
    def _samples(source):
        if isinstance(source, np.ndarray):
            if source.ndim != 1 or not source.size or source.dtype.kind != "f":
                raise SoundError(f"an array of sound must have floats, {RATE} per second")
            if len(source) > MOST_SECONDS * RATE:
                raise SoundError(f"a sound can have at most {MOST_SECONDS} seconds")
            if not np.isfinite(source).all():
                raise SoundError("the array of sound has samples that are no numbers")
            return source
        if not isinstance(source, (bytes, bytearray, memoryview)):
            try:
                source = Path(source).read_bytes()
            except OSError as e:
                raise SoundError(f"cannot read the sound: {e}") from None
        return read_wav(source)

    def _encode(self, item) -> np.ndarray:
        with self._lock:
            vectors = self._known.pop(item.digest, None)
            if vectors is None:
                sound = not isinstance(item, Picture)
                make = tower_of(self.config, "audio" if sound else "image")
                if make not in self._towers:
                    sized = self.qwen or self.mistral
                    options = {"most": self.model.image_tokens} if sized else {}
                    self._towers[make] = make(self.path, self.model.config.tensor, **options)
                tower = self._towers[make]
                vectors = self.model.stored((tower.hear if sound else tower.encode)(item))
            self._known[item.digest] = vectors
            if len(self._known) > KEPT:
                self._known.popitem(last=False)
            return vectors

    def read(self, text, messages, media, **kwargs) -> tuple[list[int], list[Insert]]:
        """The tokens and inserts of a chat, from what take_media returned."""
        limit = self.model.max_context
        items, count = [], 0
        for kind, source in media:
            items.append(self._open(kind, source))
            count += items[-1].tokens + 2
            if count >= limit:
                raise ValueError(
                    f"the images and sounds have more than {limit - 1} tokens, which is the limit"
                )
        c, tokens_of = self.config, {}
        for kind, names in (("image", "boi image eoi"), ("audio", "boa audio eoa")):
            # Some configs name the last one like this.
            ids = [c.get(f"{x}_token_id", c.get(f"{x}_token_index")) for x in names.split()]
            tokens_of[kind] = ids
        parts = []
        for (kind, _), item in zip(media, items):
            begin, one, end = tokens_of[kind]
            if self.qwen:  # the template has the tokens around it
                parts.append((text.tokenizer.id_to_token(one), "", [one] * item.tokens))
                continue
            if self.mistral:  # a token after every row, and another one after the last
                rows, columns = item.grid
                after, end = (text.tokenizer.token_to_id(x) for x in ("[IMG_BREAK]", "[IMG_END]"))
                tokens = ([*[one] * columns, after] * rows)[:-1] + [end]
                parts.append((text.tokenizer.id_to_token(one), "", tokens))
                continue
            # In Gemma 3, the template writes the first token, and newlines belong around it all.
            old = self.config["model_type"] == "gemma3"
            mark = text.tokenizer.id_to_token(begin if old else one)
            around = "\n\n" if old else ""
            parts.append((mark, around, [begin, *[one] * item.tokens, end]))
        tokens, starts = text.encode_media(messages, parts, **kwargs)
        if len(tokens) >= limit:  # before the work is done
            raise ValueError(f"the prompt has {len(tokens)} tokens, the limit is {limit - 1}")
        inserts = []
        for start, item in zip(starts, items):
            vectors = self._encode(item)
            if self.qwen:
                inserts.append(Insert(start, vectors, item.digest, False, item.grid))
            elif self.mistral:
                rows, columns = item.grid
                for i in range(rows):
                    row = vectors[i * columns : (i + 1) * columns]
                    digest = item.digest + i.to_bytes(4, "little")
                    inserts.append(Insert(start + i * (columns + 1), row, digest, False))
            else:
                # In most models, the tokens of an image also see those after them.
                whole = self.whole and isinstance(item, Picture)
                inserts.append(Insert(start + 1, vectors, item.digest, whole))
        return tokens, inserts
