"""Takes images out of messages, and turns them into vectors that a language model reads in
place of tokens.

csrc/vision.metal has the kernels and says how things lie in memory.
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

from . import gguf
from .diffusion import Checkpoint, turns
from .engine import EngineError
from .gpu import Gpu, Program
from .scheduler import Image

HERE = Path(__file__).parent
FORMATS = ("JPEG", "PNG", "WEBP", "GIF")
MOST_PIXELS = 64_000_000  # of an image that is still to be decoded
MOST_BYTES = 32 << 20  # of its file
KEPT = 32  # images whose vectors are remembered
TOGETHER = 4  # layers per command buffer, so that text can go on between them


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


class Picture:
    """An image cut into patches, whose rows hold y, x and then the color, from 0 to 1."""

    def __init__(self, image, patch, pool, most):
        from PIL import Image

        size = fit(image.width, image.height, patch * pool, most)
        if image.size != size:
            image = image.resize(size, Image.Resampling.BICUBIC)
        pixels = np.asarray(image, np.uint8)
        self.columns, self.rows = size[0] // patch, size[1] // patch
        self.tokens = self.columns * self.rows // pool**2
        self.pixels = pixels.reshape(self.rows, patch, self.columns, patch, 3).swapaxes(1, 2)
        self.digest = hashlib.sha256(repr(size).encode() + pixels.tobytes()).digest()

    def patches(self):
        return self.pixels.reshape(self.rows * self.columns, -1).astype(np.float32) / 255


def matrix(checkpoint, name, inputs):
    """A matrix as 32-bit floats, also if MLX quantized it."""
    if not checkpoint.quantized(name):
        return checkpoint.read(name + ".weight")
    scales, biases = (checkpoint.read(f"{name}.{x}") for x in ("scales", "biases"))
    outputs, groups = scales.shape
    file, start, size, _, _ = checkpoint._find(name + ".weight")
    bits = np.unpackbits(np.fromfile(file, np.uint8, size, offset=start), bitorder="little")
    codes = bits.reshape(outputs, groups, inputs // groups, -1).astype(np.float32)
    codes = codes @ 2.0 ** np.arange(codes.shape[-1], dtype=np.float32)
    return (codes * scales[..., None] + biases[..., None]).reshape(outputs, inputs)


def rms_norm(x, eps):
    return x / np.sqrt(np.mean(x * x, -1, keepdims=True) + eps)


class Tower:
    """The vision transformer of Gemma 4."""

    def __init__(self, path, tensor=True):
        """path is the folder of the whole model."""
        self.read_config(path)
        self.checkpoint = Checkpoint(Path(path))
        self.gpu = Gpu()
        self.tensor = tensor and self.gpu.has_accelerators
        self._compile()
        self._load()

    def read_config(self, path):
        c = json.loads((Path(path) / "config.json").read_text())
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
        self.most = v["default_output_length"]
        self.wide = -(-self.mlp // 64) * 64
        self.room = -(-self.most * self.pool**2 // 64) * 64

    @staticmethod
    def bytes_needed(path):
        """About how much memory the tower of a model takes."""
        t = Tower.__new__(Tower)
        t.read_config(path)
        weights = t.layers * 2 * t.dim * (4 * t.dim + 3 * t.wide)
        heads = t.heads * 2 * (2 * -(-t.head // 16) * 16 + -(-t.head // 64) * 64)
        return weights + t.room * (14 * t.dim + 4 * t.wide + heads) + (64 << 20)

    def _compile(self):
        c = self.checkpoint
        kind = c.kind("vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight")
        if kind not in ("BF16", "F16"):
            raise EngineError(f"cannot run a vision tower whose weights are {kind}")
        self.stored = np.uint16 if kind == "BF16" else np.float16
        source = (HERE / "vision.metal").read_text()
        head = (
            f"#define T {'bfloat' if kind == 'BF16' else 'half'}\n#define DIM {self.dim}\n"
            f"#define HEADS {self.heads}\n#define HEAD {self.head}\n#define EPS {self.eps!r}f\n"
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

    def _put(self, name, outputs, inputs):
        """Puts a matrix into GPU memory, with zeros up to a multiple of 64 on both sides."""
        file, start, size, _, shape = self.checkpoint._find(name + ".linear.weight")
        if list(shape) != [outputs, inputs]:
            raise EngineError(f"{name} has the shape {shape}, not {[outputs, inputs]}")
        rows, columns = (-(-n // 64) * 64 for n in shape)
        memory = self.gpu.memory(rows * columns * 2)
        stored = np.fromfile(file, self.stored, size // 2, offset=start)
        memory.array(self.stored, rows, columns)[:outputs, :inputs] = stored.reshape(shape)
        return memory

    def _load(self):
        c, gpu, dim = self.checkpoint, self.gpu, self.dim

        def floats(name):
            return gpu.put(c.read(name).astype(np.float32))

        self.weights = []
        for i in range(self.layers):
            p = f"vision_tower.encoder.layers.{i}."
            layer = {x: self._put(f"{p}self_attn.{x}_proj", dim, dim) for x in "qkvo"}
            layer["gate"] = self._put(p + "mlp.gate_proj", self.mlp, dim)
            layer["up"] = self._put(p + "mlp.up_proj", self.mlp, dim)
            layer["down"] = self._put(p + "mlp.down_proj", dim, self.mlp)
            for x in "qk":
                layer[x + "_norm"] = floats(f"{p}self_attn.{x}_norm.weight")
            for x in ("input", "post_attention", "pre_feedforward", "post_feedforward"):
                layer[x] = floats(f"{p}{x}_layernorm.weight")
            self.weights.append(layer)
        embedder = "vision_tower.patch_embedder."
        self.embed = c.read(embedder + "input_proj.weight").T
        side = self.most * self.pool
        self.places = c.read(embedder + "position_embedding_table")[:, :side].copy()
        if self.standardize:
            self.bias = c.read("vision_tower.std_bias")
            self.scale = c.read("vision_tower.std_scale")
        self.project = matrix(c, "embed_vision.embedding_projection", dim).T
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

    def _prepare(self, p, n, made, after, before):
        pipeline = self.gpu.pipeline(self.library, "prepare", 0, 0, int(made is not None), 0)
        memory = [self.stream, made or self.x, after or self.ones, before, self.x]
        p.add(pipeline, memory, [], (n,), self.dim // 4, (256,))

    def _attention(self, p, n, layer):
        gpu, lib, dim = self.gpu, self.library, self.dim
        for i, x in enumerate("qkv"):
            self._product(p, n, dim, dim, self.x, layer[x], getattr(self, x), i == 0)
        for i, x in enumerate("qkv"):
            pipeline = gpu.pipeline(lib, "rotate", 0, 0, 0, int(x == "v"))
            norm = self.ones if x == "v" else layer[x + "_norm"]
            memory = [getattr(self, x), norm, self.turns, getattr(self, "heads_" + x)]
            p.add(pipeline, memory, [self.room], (n, self.heads), 32, (), i == 0)
        pipeline = gpu.pipeline(lib, "attention", 0, 0, 0, 0)
        memory = [self.heads_q, self.heads_k, self.heads_v, self.made]
        threads, shared = 32, ()
        if not self.tensor:
            threads = min(256, gpu.threads(pipeline) // 32 * 32)
            row = self.head * 4
            shared = tuple(-(-s // 16) * 16 for s in (16 * row, 32 * row, 32 * row, 2048, 16 * row))
        groups = (-(-n // 16), self.heads)
        p.add(pipeline, memory, [n, self.room], groups, threads, shared)
        self._product(p, n, dim, dim, self.made, layer["o"], self.q)

    def _mlp(self, p, n, layer):
        self._product(p, n, self.dim, self.wide, self.x, layer["gate"], self.gated)
        self._product(p, n, self.dim, self.wide, self.x, layer["up"], self.upped, False)
        count = n * self.wide // 4
        threads = 256
        p.add(self.gpu.pipeline(self.library, "gate", 0, 0, 0, 0),
              [self.gated, self.upped, self.gated], [count], (-(-count // threads),), threads)  # fmt: skip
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
        for i, layer in enumerate(self.weights):
            self._prepare(p, n, made, after, layer["input"])
            self._attention(p, n, layer)
            self._prepare(p, n, self.q, layer["post_attention"], layer["pre_feedforward"])
            self._mlp(p, n, layer)
            made, after = self.q, layer["post_feedforward"]
            if i % TOGETHER == TOGETHER - 1:
                p.split()
        self._prepare(p, n, made, after, self.ones)
        self.gpu.run(p)
        h = self.stream.array(np.float32, n, dim)
        k = self.pool
        h = h.reshape(picture.rows // k, k, picture.columns // k, k, dim).mean((1, 3))
        h = h.reshape(-1, dim) * math.sqrt(dim)
        if self.standardize:
            h = (h - self.bias) * self.scale
        return (rms_norm(h, self.eps) @ self.project).astype(np.float32)


def unsupported(config):
    """Why the images of a model cannot be used, or None if they can."""
    v = config.get("vision_config")
    if not v:
        return "this model cannot see images"
    if v.get("model_type") != "gemma4_vision" or config.get("model_type") != "gemma4":
        return "images are not supported with this model yet"
    if v.get("use_clipped_linears"):
        return "images are not supported with this size of Gemma 4 yet"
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


def tower_bytes(path) -> int:
    """About how much memory the images of a model take, or 0 if they cannot be used."""
    config = json.loads((Path(path) / "config.json").read_text())
    return 0 if unsupported(config) else Tower.bytes_needed(path)


# ---------------------------------------------------------------- messages


def take_images(messages, local=False):
    """Replaces the images in the messages of a chat with parts that chat templates know.

    Returns the messages and the images, as open_image reads them. local is whether the
    messages may name files. Those of a server's clients may not.
    """
    images = []

    def part_of(part):
        kind = part.get("type") if isinstance(part, dict) else None
        if kind in ("input_audio", "audio", "audio_url"):
            raise ValueError("sound is not supported yet")
        if kind in ("video", "video_url"):
            raise ValueError("videos are not supported in messages")
        if kind not in ("image", "image_url"):
            return part
        source = part.get(kind)
        if kind == "image_url" and isinstance(source, dict):
            source = source.get("url")
        images.append(_source(source, local))
        return {"type": "image"}

    def message_of(message):
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            return message
        return message | {"content": [part_of(part) for part in content]}

    return [message_of(m) for m in messages], images


def _source(source, local):
    if isinstance(source, str):
        head, comma, data = source.partition(",")
        if head[:11].lower() == "data:image/" and head.lower().endswith(";base64") and comma:
            if len(data) > MOST_BYTES * 4 // 3 + 4:
                raise ImageError(f"images can have at most {MOST_BYTES >> 20} MB")
            try:
                return base64.b64decode(data, validate=True)
            except ValueError:
                raise ImageError("the base64 data of an image is broken") from None
        if head[:5].lower() == "data:" or "://" in source[:16] or not local:
            raise ImageError(
                "images must be sent in the message itself, as data:image/png;base64,... or "
                "another format. Addresses are not fetched"
            )
    elif not local or source is None:
        raise ImageError("an image needs a url with its data")
    return source


class Eyes:
    """Encodes images for a language model. Its tower is loaded when the first one comes."""

    def __init__(self, path, model):
        self.path, self.model = path, model
        if isinstance(path, gguf.File):
            self.config, self.reason = {}, "images need an MLX checkpoint, not a GGUF file"
        else:
            self.config = json.loads((Path(path) / "config.json").read_text())
            self.reason = unsupported(self.config)
        if not self.reason and not model.can_see:
            self.reason = (
                "there is not enough memory for images: lower the context (--max-context) or the "
                "size of the KV cache (--kv-gb)"
            )
        self._tower = None
        self._lock = threading.Lock()
        self._known = OrderedDict()  # digest -> vectors, last used last

    def _picture(self, source) -> Picture:
        v = self.config["vision_config"]
        return Picture(
            open_image(source),
            v["patch_size"],
            v["pooling_kernel_size"],
            v["default_output_length"],
        )

    def _encode(self, picture) -> np.ndarray:
        with self._lock:
            vectors = self._known.pop(picture.digest, None)
            if vectors is None:
                if self._tower is None:
                    self._tower = Tower(self.path, self.model.config.tensor)
                vectors = self.model.stored(self._tower.encode(picture))
            self._known[picture.digest] = vectors
            if len(self._known) > KEPT:
                self._known.popitem(last=False)
            return vectors

    def read(self, text, messages, sources, **kwargs) -> tuple[list[int], list[Image]]:
        """The tokens and images of a chat, from what take_images returned."""
        if self.reason:
            raise ValueError(self.reason)
        limit = self.model.max_context
        pictures, count = [], 0
        for source in sources:
            pictures.append(self._picture(source))
            count += pictures[-1].tokens + 2
            if count >= limit:
                raise ValueError(
                    f"the images have more than {limit - 1} tokens, which is the limit"
                )
        c = self.config
        begin, one, end = (c[f"{name}_token_id"] for name in ("boi", "image", "eoi"))
        tokens, starts = text.encode_seen(
            messages,
            [[begin, *[one] * p.tokens, end] for p in pictures],
            text.tokenizer.id_to_token(one),
            **kwargs,
        )
        if len(tokens) >= limit:  # before the work is done
            raise ValueError(f"the prompt has {len(tokens)} tokens, the limit is {limit - 1}")
        images = [Image(start + 1, self._encode(p), p.digest) for start, p in zip(starts, pictures)]
        return tokens, images
