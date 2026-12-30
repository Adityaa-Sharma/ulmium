"""Checks the image tower against a plain NumPy version of it."""

import base64
import io
import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from starlette.testclient import TestClient
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from test_scheduler import DIM, FakeModel, expected
from test_wav import tone, wav
from ulmium import vision
from ulmium.gpu import Gpu, GpuError
from ulmium.scheduler import Scheduler
from ulmium.server import create_app
from ulmium.text import Text
from ulmium.vision import (
    Ears,
    Grid,
    ImageError,
    Patches,
    Picture,
    Pixtral,
    Senses,
    Siglip,
    Sound,
    Speech,
    Tower,
    deaf,
    fit,
    gelu,
    near,
    open_image,
    take_media,
    tower_of,
    unsupported,
    within,
)
from ulmium.wav import SoundError

mac = pytest.mark.skipif(sys.platform != "darwin", reason="needs Metal")
EPS = 1e-6


def picture_of(width, height, seed=0):
    pixels = np.random.default_rng(seed).integers(0, 256, (height, width, 3), np.uint8)
    return Image.fromarray(pixels)


def png(image, kind="PNG", **options):
    f = io.BytesIO()
    image.save(f, kind, **options)
    return f.getvalue()


# ---------------------------------------------------------------- reading images


def test_fit_keeps_the_shape():
    assert fit(1000, 1000, 48, 280) == (768, 768)
    assert fit(1920, 1080, 48, 280) == (1056, 576)
    assert fit(10, 10, 48, 280) == (768, 768)  # small images grow
    assert fit(10000, 10, 48, 280) == (280 * 48, 48)
    assert fit(10, 10000, 48, 280) == (48, 280 * 48)


def test_patches_hold_rows_then_columns_then_colors():
    image = picture_of(96, 48)
    picture = Picture(image, 16, 3, 2)
    assert (picture.columns, picture.rows, picture.tokens) == (6, 3, 2)
    pixels = np.asarray(image) / 255
    patches = picture.patches()
    assert patches.shape == (18, 768)
    np.testing.assert_allclose(patches[7].reshape(16, 16, 3), pixels[16:32, 16:32], atol=1e-6)


def test_images_are_told_apart_by_their_pixels():
    a, b = picture_of(96, 48), picture_of(96, 48, seed=1)
    digest = Picture(a, 16, 3, 2).digest
    assert Picture(open_image(png(a)), 16, 3, 2).digest == digest
    assert Picture(b, 16, 3, 2).digest != digest
    # The same bytes in another shape
    flat = Image.fromarray(np.asarray(a).reshape(96, 48, 3))
    assert Picture(flat, 16, 3, 2).digest != digest


def test_photos_are_turned_as_the_camera_was_held():
    image = picture_of(64, 32)
    exif = Image.Exif()
    exif[0x0112] = 6
    turned = open_image(png(image, exif=exif))
    assert turned.size == (32, 64)
    assert np.array_equal(turned, np.rot90(np.asarray(image), -1))


@pytest.mark.parametrize("kind", ["JPEG", "PNG", "WEBP", "GIF"])
def test_formats(kind, tmp_path):
    raw = png(picture_of(40, 30), kind)
    assert open_image(raw).size == (40, 30)
    (tmp_path / "image").write_bytes(raw)
    assert open_image(tmp_path / "image").size == (40, 30)


@pytest.mark.parametrize(
    "raw, reason",
    [
        (b"", "not an image"),
        (b"hello", "not an image"),
        (png(picture_of(40, 30), "BMP"), "not an image"),
        (png(picture_of(400, 300))[:5000], "cannot read"),
        (png(Image.new("1", (9000, 9000))), "megapixels"),
    ],
)
def test_bad_images(raw, reason):
    with pytest.raises(ImageError, match=reason):
        open_image(raw)


# ---------------------------------------------------------------- the tower


def to_bfloat(a):
    """Rounds to the nearest bfloat."""
    bits = np.asarray(a, np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def quantized(rng, tensors, name, outputs, inputs):
    """Adds a random matrix with 4 bits to the tensors, and returns what it stands for."""
    codes = rng.integers(0, 16, (outputs, inputs // 64, 64))
    scales = np.full((outputs, inputs // 64), 1 / 64)
    words = codes.reshape(outputs, -1, 8) << (np.arange(8) * 4)
    tensors[name + ".weight"] = "U32", words.sum(-1).astype(np.uint32)
    tensors[name + ".scales"] = "BF16", to_bfloat(scales)
    tensors[name + ".biases"] = "BF16", to_bfloat(scales * -7.5)
    return ((codes - 7.5) / 64).reshape(outputs, inputs)


def add_ranges(rng, small, tensors, name, same=None):
    """Limits what a matrix reads, or gives it the same limits as another, and what it makes. These
    are so close to zero that many numbers are beyond them."""
    ends = np.round(rng.uniform(0.6, 1.6, 4) * 16) / 16 * [-1, 1, -1, 1]  # exact as bfloat
    if same is not None:
        ends[:2] = same
    small.ranges[name] = ends
    for x, end in zip(("input_min", "input_max", "output_min", "output_max"), ends, strict=True):
        tensors[f"{name}.{x}"] = "BF16", to_bfloat(end).reshape(())
    return ends[:2]


def clipped(small, name, x, weights):
    """x times a matrix, within the ranges if it has any."""
    if name not in small.ranges:
        return x @ weights.T
    low, high, least, most = small.ranges[name]
    return np.clip(np.clip(x, low, high) @ weights.T, least, most)


class Small:
    """The files of a small random tower, and what it should make of an image."""

    def __init__(
        self, folder, heads, head, mlp, kind="BF16", layers=5, text=96, most=40, clips=False
    ):
        rng = np.random.default_rng(heads)
        dim = heads * head
        self.heads, self.head, self.layers, self.dim = heads, head, layers, dim
        self.config = {
            "model_type": "gemma4",
            "vision_config": {
                "model_type": "gemma4_vision", "hidden_size": dim, "head_dim": head,
                "num_attention_heads": heads, "num_key_value_heads": heads,
                "intermediate_size": mlp, "num_hidden_layers": layers, "patch_size": 16,
                "pooling_kernel_size": 3, "default_output_length": most, "rms_norm_eps": EPS,
                "rope_parameters": {"rope_theta": 100.0}, "standardize": True,
                "hidden_activation": "gelu_pytorch_tanh", "use_clipped_linears": clips,
            },
        }  # fmt: skip
        shapes = {
            "vision_tower.patch_embedder.input_proj.weight": (dim, 768),
            "vision_tower.patch_embedder.position_embedding_table": (2, 200, dim),
            "vision_tower.std_bias": (dim,),
            "vision_tower.std_scale": (dim,),
        }
        for i in range(layers):
            p = f"vision_tower.encoder.layers.{i}."
            for x in "qkvo":
                shapes[f"{p}self_attn.{x}_proj.linear.weight"] = dim, dim
            for x in "qk":
                shapes[f"{p}self_attn.{x}_norm.weight"] = (head,)
            for x in ("gate", "up"):
                shapes[f"{p}mlp.{x}_proj.linear.weight"] = mlp, dim
            shapes[f"{p}mlp.down_proj.linear.weight"] = dim, mlp
            for x in ("input", "post_attention", "pre_feedforward", "post_feedforward"):
                shapes[f"{p}{x}_layernorm.weight"] = (dim,)
        self.w, tensors = {}, {}
        for name, shape in shapes.items():
            a = rng.standard_normal(shape) * (0.5 if len(shape) == 1 else shape[-1] ** -0.5)
            if len(shape) == 1:
                a = 1 + a
            if "norm" in name and len(shape) == 1 and shape[0] == head:
                a *= 0.4
            if kind == "BF16":
                stored = to_bfloat(a)
                self.w[name] = (stored.astype(np.uint32) << 16).view(np.float32)
            else:
                stored = a.astype(np.float16)
                self.w[name] = stored.astype(np.float32)
            tensors[name] = kind, stored
        self.w["embed_vision.embedding_projection"] = quantized(
            rng, tensors, "embed_vision.embedding_projection", text, dim
        )
        self.ranges = {}
        for i in range(layers if clips else 0):
            p = f"vision_tower.encoder.layers.{i}."
            same = add_ranges(rng, self, tensors, p + "self_attn.q_proj")
            for x in "kv":
                add_ranges(rng, self, tensors, f"{p}self_attn.{x}_proj", same)
            add_ranges(rng, self, tensors, p + "self_attn.o_proj")
            same = add_ranges(rng, self, tensors, p + "mlp.gate_proj")
            add_ranges(rng, self, tensors, p + "mlp.up_proj", same)
            add_ranges(rng, self, tensors, p + "mlp.down_proj")
        self.write(folder, tensors)

    def write(self, folder, tensors):
        header, raw = {}, b""
        for name, (kind, a) in tensors.items():
            span = [len(raw), len(raw) + a.nbytes]
            header[name] = {"dtype": kind, "shape": a.shape, "data_offsets": span}
            raw += a.tobytes()
        text = json.dumps(header).encode()
        (folder / "model.safetensors").write_bytes(len(text).to_bytes(8, "little") + text + raw)
        (folder / "config.json").write_text(json.dumps(self.config))

    def encode(self, picture):
        w = {name: a.astype(np.float64) for name, a in self.w.items()}

        def norm(x, scale=1):
            return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * scale

        def rotate(x):
            half, quarter = self.head // 2, self.head // 4
            out = np.empty_like(x)
            for axis, place in enumerate((columns, rows)):
                angle = place[:, None, None] * 100.0 ** (-np.arange(quarter) / quarter)
                part = x[..., axis * half : (axis + 1) * half]
                a, b = part[..., :quarter], part[..., quarter:]
                turned = (
                    a * np.cos(angle) - b * np.sin(angle),
                    a * np.sin(angle) + b * np.cos(angle),
                )
                out[..., axis * half : (axis + 1) * half] = np.concatenate(turned, -1)
            return out

        n = picture.rows * picture.columns
        rows, columns = np.divmod(np.arange(n), picture.columns)
        p = "vision_tower.patch_embedder."
        table = w[p + "position_embedding_table"]
        h = (picture.patches() * 2.0 - 1) @ w[p + "input_proj.weight"].T
        h = h + table[0][columns] + table[1][rows]
        for i in range(self.layers):
            p = f"vision_tower.encoder.layers.{i}."

            def product(x, name, p=p):
                name = f"{p}{name}_proj"
                return clipped(self, name, x, w[name + ".linear.weight"])

            x = norm(h, w[p + "input_layernorm.weight"])
            q, k, v = (
                product(x, "self_attn." + a).reshape(n, self.heads, self.head) for a in "qkv"
            )
            q = rotate(norm(q, w[p + "self_attn.q_norm.weight"]))
            k = rotate(norm(k, w[p + "self_attn.k_norm.weight"]))
            scores = np.einsum("ihd,jhd->hij", q, k)
            scores = np.exp(scores - scores.max(-1, keepdims=True))
            scores /= scores.sum(-1, keepdims=True)
            made = np.einsum("hij,jhd->ihd", scores, norm(v)).reshape(n, -1)
            h = h + norm(product(made, "self_attn.o"), w[p + "post_attention_layernorm.weight"])
            x = norm(h, w[p + "pre_feedforward_layernorm.weight"])
            g = product(x, "mlp.gate")
            g = 0.5 * g * (1 + np.tanh(math.sqrt(2 / math.pi) * (g + 0.044715 * g**3)))
            made = product(g * product(x, "mlp.up"), "mlp.down")
            h = h + norm(made, w[p + "post_feedforward_layernorm.weight"])
        out = []
        for y in range(0, picture.rows, 3):
            for x in range(0, picture.columns, 3):
                out.append(h[(rows // 3 == y // 3) & (columns // 3 == x // 3)].mean(0))
        h = np.array(out) * math.sqrt(self.dim)
        h = (h - w["vision_tower.std_bias"]) * w["vision_tower.std_scale"]
        return norm(h) @ w["embed_vision.embedding_projection"].T


def difference(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


@mac
@pytest.mark.parametrize("tensor", [True, False])
@pytest.mark.parametrize(
    "heads, head, mlp, kind, clips",
    [
        (8, 72, 1100, "BF16", False),
        (2, 64, 256, "BF16", False),
        (4, 32, 200, "F16", False),
        (3, 64, 300, "BF16", True),
        (4, 80, 256, "F16", True),
    ],
)
def test_tower(tmp_path, heads, head, mlp, kind, clips, tensor):
    try:
        Gpu()
    except GpuError as e:
        pytest.skip(str(e))
    small = Small(tmp_path, heads, head, mlp, kind, clips=clips)
    tower = Tower(tmp_path, tensor=tensor)
    if tensor and not tower.tensor:
        pytest.skip("needs a GPU with neural accelerators")
    # A small image after a large one must not see what that has left.
    for width, height in [(300, 300), (2000, 100), (100, 700), (300, 300)]:
        picture = Picture(picture_of(width, height), tower.patch, tower.pool, tower.most)
        want, got = small.encode(picture), tower.encode(picture)
        assert got.shape == want.shape == (picture.tokens, 96)
        assert difference(got, want) < 0.02
    few = Picture(picture_of(96, 48), 16, 3, 2)
    assert difference(tower.encode(few), small.encode(few)) < 0.02


class SmallEars:
    """The files of a small random conformer, and what it should make of a sound."""

    WINDOW, TAPS = 5, 3

    def __init__(self, folder, heads, head, kind="BF16", layers=5, text=96, clips=True, last=True):
        """last is whether convolutions have the channels last, as MLX does it."""
        rng = np.random.default_rng(heads)
        dim, out = heads * head, 128
        self.heads, self.head, self.layers, self.dim = heads, head, layers, dim
        self.config = {
            "model_type": "gemma4",
            "audio_config": {
                "model_type": "gemma4_audio", "hidden_size": dim, "num_attention_heads": heads,
                "num_hidden_layers": layers, "attention_chunk_size": self.WINDOW,
                "attention_context_left": self.WINDOW + 1, "attention_context_right": 0,
                "attention_logit_cap": 50.0, "conv_kernel_size": self.TAPS, "hidden_act": "silu",
                "residual_weight": 0.5, "rms_norm_eps": EPS, "output_proj_dims": out,
                "subsampling_conv_channels": [6, 4], "use_clipped_linears": clips,
            },
        }  # fmt: skip
        front = "audio_tower.subsample_conv_projection."
        shapes = {
            front + "layer0.conv.weight": (6, 3, 3, 1),
            front + "layer0.norm.weight": (6,),
            front + "layer1.conv.weight": (4, 3, 3, 6),
            front + "layer1.norm.weight": (4,),
            front + "input_proj_linear.weight": (dim, 32 * 4),
            "audio_tower.output_proj.weight": (out, dim),
            "audio_tower.output_proj.bias": (out,),
        }
        clipping = []
        for i in range(layers):
            p = f"audio_tower.layers.{i}."
            matrices = {
                f"self_attn.{x}": (dim, dim) for x in ("q_proj", "k_proj", "v_proj", "post")
            }
            matrices |= {"lconv1d.linear_start": (2 * dim, dim), "lconv1d.linear_end": (dim, dim)}
            for x in ("feed_forward1.", "feed_forward2."):
                matrices |= {x + "ffw_layer_1": (4 * dim, dim), x + "ffw_layer_2": (dim, 4 * dim)}
                shapes[f"{p}{x}pre_layer_norm.weight"] = (dim,)
                shapes[f"{p}{x}post_layer_norm.weight"] = (dim,)
            shapes |= {f"{p}{x}.linear.weight": shape for x, shape in matrices.items()}
            clipping += [p + x for x in matrices]
            shapes[p + "self_attn.relative_k_proj.weight"] = dim, dim
            shapes[p + "self_attn.per_dim_scale"] = (head,)
            shapes[p + "lconv1d.depthwise_conv1d.weight"] = dim, self.TAPS, 1
            for x in ("norm_pre_attn", "norm_post_attn", "norm_out", "lconv1d.pre_layer_norm",
                      "lconv1d.conv_norm"):  # fmt: skip
                shapes[f"{p}{x}.weight"] = (dim,)
        self.w, self.ranges, tensors = {}, {}, {}
        for name, shape in shapes.items():
            size = 0.5 if len(shape) == 1 else np.prod(shape[1:]) ** -0.5
            a = rng.standard_normal(shape) * size + (len(shape) == 1)
            if kind == "BF16":
                stored = to_bfloat(a)
                self.w[name] = (stored.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
            else:
                stored = a.astype(np.float16)
                self.w[name] = stored.astype(np.float64)
            if not last and len(shape) > 2:
                stored = np.moveaxis(stored, -1, 1).copy()
            tensors[name] = kind, stored
        same = None
        for name in clipping if clips else ():
            shared = name.endswith(("k_proj", "v_proj"))
            read = add_ranges(rng, self, tensors, name, same if shared else None)
            same = read if name.endswith("q_proj") else same
        name = "embed_audio.embedding_projection"
        self.w[name] = quantized(rng, tensors, name, text, out)
        Small.write(self, folder, tensors)

    def hear(self, sound):
        w, n = self.w, sound.tokens

        def norm(x, name=None):
            x = x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)
            return x * w[name + ".weight"] if name else x

        def swish(x):
            return x / (1 + np.exp(-x))

        def product(x, name):
            return clipped(self, name, x, w[name + ".linear.weight"])

        front = "audio_tower.subsample_conv_projection."
        h = sound.features[..., None].astype(np.float64)
        for i in (0, 1):
            kernel, padded = w[f"{front}layer{i}.conv.weight"], np.pad(h, ((1, 1), (1, 1), (0, 0)))
            h = np.array([
                [np.einsum("oijc,ijc->o", kernel, padded[t : t + 3, f : f + 3])
                 for f in range(0, padded.shape[1] - 2, 2)]
                for t in range(0, len(padded) - 2, 2)
            ])  # fmt: skip
            h = h - h.mean(-1, keepdims=True)
            h = (
                h
                / np.sqrt((h * h).mean(-1, keepdims=True) + EPS)
                * w[f"{front}layer{i}.norm.weight"]
            )
            h = np.maximum(h, 0)
        h = h.reshape(n, -1) @ w[front + "input_proj_linear.weight"].T
        half = self.dim // 2
        steps = 10000.0 ** (-np.arange(half) / (half - 1))
        for i in range(self.layers):
            p = f"audio_tower.layers.{i}."

            def feed(h, f):
                x = swish(product(norm(h, f + "pre_layer_norm"), f + "ffw_layer_1"))
                return h + 0.5 * norm(product(x, f + "ffw_layer_2"), f + "post_layer_norm")

            h = feed(h, p + "feed_forward1.")
            a = p + "self_attn."
            x = norm(h, p + "norm_pre_attn")
            shape = n, self.heads, self.head
            q, k, v = (product(x, f"{a}{y}_proj").reshape(shape) for y in "qkv")
            q = q * np.log1p(np.exp(w[a + "per_dim_scale"])) / np.log(2) / np.sqrt(self.head)
            k = k * np.log(1 + np.e) / np.log(2)
            mixed = np.zeros(shape)
            for t in range(n):
                first = max(0, t - self.WINDOW + 1)
                angles = (t - np.arange(first, t + 1))[:, None] * steps
                far = np.concatenate([np.sin(angles), np.cos(angles)], 1)
                far = (far @ w[a + "relative_k_proj.weight"].T).reshape(-1, *shape[1:])
                s = np.einsum("hd,jhd->hj", q[t], k[first : t + 1] + far)
                s = np.exp(50 * np.tanh(s / 50))
                mixed[t] = np.einsum("hj,jhd->hd", s / s.sum(1, keepdims=True), v[first : t + 1])
            h = h + norm(product(mixed.reshape(n, -1), a + "post"), p + "norm_post_attn")
            c = p + "lconv1d."
            x = product(norm(h, c + "pre_layer_norm"), c + "linear_start")
            x = x[:, : self.dim] / (1 + np.exp(-x[:, self.dim :]))
            x = np.pad(x, ((self.TAPS - 1, 0), (0, 0)))
            taps = w[c + "depthwise_conv1d.weight"][..., 0]
            x = np.array([(x[t : t + self.TAPS] * taps.T).sum(0) for t in range(n)])
            h = h + product(swish(norm(x, c + "conv_norm")), c + "linear_end")
            h = norm(feed(h, p + "feed_forward2."), p + "norm_out")
        h = h @ w["audio_tower.output_proj.weight"].T + w["audio_tower.output_proj.bias"]
        return norm(h) @ w["embed_audio.embedding_projection"].T


@mac
@pytest.mark.parametrize("tensor", [True, False])
@pytest.mark.parametrize(
    "heads, head, kind, clips, last",
    [(4, 64, "BF16", True, True), (2, 32, "F16", True, False), (2, 128, "BF16", False, True)],
)
def test_ears(tmp_path, heads, head, kind, clips, last, tensor):
    try:
        Gpu()
    except GpuError as e:
        pytest.skip(str(e))
    small = SmallEars(tmp_path, heads, head, kind, clips=clips, last=last)
    ears = Ears(tmp_path, tensor=tensor)
    if tensor and not ears.tensor:
        pytest.skip("needs a GPU with neural accelerators")
    rng = np.random.default_rng(5)
    # A short sound after a long one must not hear what that has left.
    for length in (40000, 9000, 1, 30001):
        sound = Speech(rng.normal(0, 0.1, length))
        want, got = small.hear(sound), ears.hear(sound)
        assert got.shape == want.shape == (sound.tokens, 96)
        assert difference(got, want) < 0.02


def test_speech():
    # Pieces of 20 ms start every 10 ms, the first before the sound. Four make a token.
    for samples, pieces, tokens in [
        (1, 1, 1), (160, 1, 1), (320, 1, 1), (321, 2, 1), (641, 4, 1), (801, 5, 2),
        (16000, 99, 25), (480000, 2999, 750),
    ]:  # fmt: skip
        speech = Speech(np.zeros(samples))
        assert (speech.features.shape, speech.tokens) == ((pieces, 128), tokens)
        assert np.allclose(speech.features, np.log(0.001))
        assert Speech.tokens_of(samples) == tokens
    # A tone is loudest in the band around it. These are equally far apart in mel.
    ends = 700 * (10 ** (np.linspace(0, 2595 * np.log10(1 + 8000 / 700), 130) / 2595) - 1)
    for hertz in (500, 1500, 5000):
        loud = Speech(np.sin(2 * np.pi * hertz * np.arange(8000) / 16000)).features[5:]
        band = loud.mean(0).argmax()
        assert ends[band] - 32 < hertz < ends[band + 2] + 32  # frequencies are 31 Hz apart
    a, b = Speech(np.full(500, 0.1)), Speech(np.full(501, 0.1))
    assert a.digest != b.digest and a.digest == Speech(np.full(500, 0.1)).digest


class SmallSiglip:
    """The files of a small random SigLIP tower for Gemma 3, and what it should make of an image."""

    def __init__(self, folder, heads, head, mlp, kind="BF16", layers=5, text=96, side=16, pool=2):
        rng = np.random.default_rng(heads)
        dim = heads * head
        self.heads, self.head, self.layers, self.dim = heads, head, layers, dim
        self.side, self.pool = side, pool
        tokens = (side // pool) ** 2
        self.config = {
            "model_type": "gemma3", "mm_tokens_per_image": tokens,
            "vision_config": {
                "model_type": "siglip_vision_model", "hidden_size": dim, "image_size": side * 14,
                "num_attention_heads": heads, "intermediate_size": mlp,
                "num_hidden_layers": layers, "patch_size": 14, "vision_use_head": False,
            },
        }  # fmt: skip
        tower = "vision_tower.vision_model."
        shapes = {
            tower + "embeddings.patch_embedding.weight": (dim, 14, 14, 3),
            tower + "embeddings.patch_embedding.bias": (dim,),
            tower + "embeddings.position_embedding.weight": (side**2, dim),
            tower + "post_layernorm.weight": (dim,),
            tower + "post_layernorm.bias": (dim,),
            "multi_modal_projector.mm_soft_emb_norm.weight": (dim,),
            "multi_modal_projector.mm_input_projection_weight": (dim, text),
        }
        for i in range(layers):
            p = f"{tower}encoder.layers.{i}."
            for x in ("q_proj", "k_proj", "v_proj", "out_proj"):
                shapes[f"{p}self_attn.{x}.weight"] = dim, dim
                shapes[f"{p}self_attn.{x}.bias"] = (dim,)
            for x, size in (("fc1", (mlp, dim)), ("fc2", (dim, mlp))):
                shapes[f"{p}mlp.{x}.weight"] = size
                shapes[f"{p}mlp.{x}.bias"] = size[:1]
            for x in ("layer_norm1", "layer_norm2"):
                shapes[f"{p}{x}.weight"] = shapes[f"{p}{x}.bias"] = (dim,)
        self.w, tensors = {}, {}
        for name, shape in shapes.items():
            size = 0.5 if len(shape) == 1 else np.prod(shape[1:]) ** -0.5
            a = rng.standard_normal(shape) * size + ("norm" in name and name.endswith("weight"))
            if kind == "BF16":
                stored = to_bfloat(a)
                self.w[name] = (stored.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
            else:
                stored = a.astype(np.float16)
                self.w[name] = stored.astype(np.float64)
            tensors[name] = kind, stored
        Small.write(self, folder, tensors)

    def encode(self, image):
        w, tower, n = self.w, "vision_tower.vision_model.", self.side**2

        def norm(x, name):
            x = x - x.mean(-1, keepdims=True)
            x = x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)
            return x * w[f"{tower}{name}.weight"] + w[f"{tower}{name}.bias"]

        def product(x, name):
            return x @ w[f"{tower}{name}.weight"].T + w[f"{tower}{name}.bias"]

        pixels = np.asarray(image) / 127.5 - 1
        patches = pixels.reshape(self.side, 14, self.side, 14, 3).swapaxes(1, 2)
        p = tower + "embeddings."
        h = patches.reshape(n, -1) @ w[p + "patch_embedding.weight"].reshape(self.dim, -1).T
        h = h + w[p + "patch_embedding.bias"] + w[p + "position_embedding.weight"]
        for i in range(self.layers):
            p = f"encoder.layers.{i}."
            x = norm(h, p + "layer_norm1")
            q, k, v = (
                product(x, f"{p}self_attn.{a}_proj").reshape(n, self.heads, -1) for a in "qkv"
            )
            scores = np.einsum("ihd,jhd->hij", q, k) / math.sqrt(self.head)
            scores = np.exp(scores - scores.max(-1, keepdims=True))
            scores /= scores.sum(-1, keepdims=True)
            made = np.einsum("hij,jhd->ihd", scores, v).reshape(n, -1)
            h = h + product(made, p + "self_attn.out_proj")
            g = product(norm(h, p + "layer_norm2"), p + "mlp.fc1")
            g = 0.5 * g * (1 + np.tanh(math.sqrt(2 / math.pi) * (g + 0.044715 * g**3)))
            h = h + product(g, p + "mlp.fc2")
        h, tokens = norm(h, "post_layernorm"), self.side // self.pool
        h = h.reshape(tokens, self.pool, tokens, self.pool, -1).mean((1, 3)).reshape(-1, self.dim)
        h = h / np.sqrt((h * h).mean(-1, keepdims=True) + EPS)
        h = h * (1 + w["multi_modal_projector.mm_soft_emb_norm.weight"])
        return h @ w["multi_modal_projector.mm_input_projection_weight"]


@mac
@pytest.mark.parametrize("tensor", [True, False])
@pytest.mark.parametrize(
    "heads, head, mlp, kind", [(8, 72, 1100, "BF16"), (2, 64, 256, "BF16"), (4, 32, 200, "F16")]
)
def test_siglip(tmp_path, heads, head, mlp, kind, tensor):
    try:
        Gpu()
    except GpuError as e:
        pytest.skip(str(e))
    small = SmallSiglip(tmp_path, heads, head, mlp, kind)
    tower = Siglip(tmp_path, tensor=tensor)
    if tensor and not tower.tensor:
        pytest.skip("needs a GPU with neural accelerators")
    for seed in range(2):
        image = picture_of(224, 224, seed)
        got = tower.encode(Picture(image, 14, 2, 64, 224))
        assert got.shape == (64, 96) and difference(got, small.encode(image)) < 0.02


class SmallGrid:
    """The files of a small random tower of Qwen3.5, and what it should make of an image."""

    def __init__(
        self, folder, heads, head, mlp, kind="BF16", layers=5, text=96, side=6, qwen4=False
    ):
        rng = np.random.default_rng(heads)
        dim = heads * head
        self.heads, self.head, self.layers, self.dim, self.side = heads, head, layers, dim, side
        self.config = {
            "model_type": "qwen3_5", "image_token_id": ONE,
            "text_config": {
                "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10]}
            },
            "vision_config": {
                "model_type": "qwen3_5", "hidden_size": dim, "num_heads": heads, "depth": layers,
                "intermediate_size": mlp, "num_position_embeddings": side**2, "patch_size": 16,
                "spatial_merge_size": 2, "temporal_patch_size": 2, "out_hidden_size": text,
                "deepstack_visual_indexes": [],
            },
        }  # fmt: skip
        shapes = {
            "patch_embed.proj.weight": (dim, 2, 16, 16, 3),
            "pos_embed.weight": (side**2, dim),
            "merger.norm.weight": (dim,),
            "merger.linear_fc1.weight": (4 * dim, 4 * dim),
            "merger.linear_fc2.weight": (text, 4 * dim),
        }
        for i in range(layers):
            shapes |= {
                f"blocks.{i}.norm1.weight": (dim,),
                f"blocks.{i}.norm2.weight": (dim,),
                f"blocks.{i}.attn.qkv.weight": (3 * dim, dim),
                f"blocks.{i}.attn.proj.weight": (dim, dim),
                f"blocks.{i}.mlp.linear_fc1.weight": (mlp, dim),
                f"blocks.{i}.mlp.linear_fc2.weight": (dim, mlp),
            }
        for name, shape in list(shapes.items()):
            if name != "pos_embed.weight":
                shapes[name.replace("weight", "bias")] = shape[:1]
        self.w, tensors = {}, {}
        for name, shape in shapes.items():
            size = 0.5 if len(shape) == 1 else np.prod(shape[1:]) ** -0.5
            a = rng.standard_normal(shape) * size + ("norm" in name and name.endswith("weight"))
            if kind == "BF16":
                stored = to_bfloat(a)
                self.w[name] = (stored.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
            else:
                stored = a.astype(np.float16)
                self.w[name] = stored.astype(np.float64)
            if qwen4 and len(shape) == 5:  # a matrix with the colors first
                stored = np.moveaxis(stored, -1, 1).reshape(dim, -1)
            tensors["model." * qwen4 + "vision_tower." + name] = kind, stored
        if qwen4:
            self.config["model_type"] = "qwen4_moe"
            self.config["vision_config"]["model_type"] = "qwen4_moe_vision"
        Small.write(self, folder, tensors)

    def encode(self, image):
        w = self.w
        columns, rows = image.width // 16, image.height // 16

        def norm(x, name):
            x = x - x.mean(-1, keepdims=True)
            x = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)
            return x * w[name + ".weight"] + w[name + ".bias"]

        def product(x, name):
            return x @ w[name + ".weight"].T + w[name + ".bias"]

        # One patch after another, in the order of the tokens that they become.
        order = [
            (r + i, c + j)
            for r in range(0, rows, 2) for c in range(0, columns, 2)
            for i in range(2) for j in range(2)
        ]  # fmt: skip
        pixels = np.asarray(image) / 127.5 - 1
        table = w["pos_embed.weight"].reshape(self.side, self.side, -1)
        h, angles = [], []
        half = self.head // 2
        freq = 1e4 ** (-np.arange(half // 2) / (half // 2))
        for r, c in order:
            patch = pixels[r * 16 : r * 16 + 16, c * 16 : c * 16 + 16]
            x = np.einsum("dtyxc,yxc->d", w["patch_embed.proj.weight"], patch)
            y_at, x_at = r * (self.side - 1) / (rows - 1), c * (self.side - 1) / (columns - 1)
            for y in range(self.side):
                for z in range(self.side):
                    share = max(0, 1 - abs(y - y_at)) * max(0, 1 - abs(z - x_at))
                    x = x + share * table[y, z]
            h.append(x + w["patch_embed.proj.bias"])
            angles.append(np.concatenate([r * freq, c * freq]))
        h, angles = np.array(h), np.array(angles)[:, None]
        n = len(h)

        def rotate(x):
            a, b = np.split(x, 2, -1)
            cos, sin = np.cos(angles), np.sin(angles)
            return np.concatenate([a * cos - b * sin, a * sin + b * cos], -1)

        for i in range(self.layers):
            p = f"blocks.{i}."
            made = product(norm(h, p + "norm1"), p + "attn.qkv")
            q, k, v = made.reshape(n, 3, self.heads, self.head).swapaxes(0, 1)
            scores = np.einsum("ihd,jhd->hij", rotate(q), rotate(k)) / math.sqrt(self.head)
            scores = np.exp(scores - scores.max(-1, keepdims=True))
            scores /= scores.sum(-1, keepdims=True)
            h = h + product(np.einsum("hij,jhd->ihd", scores, v).reshape(n, -1), p + "attn.proj")
            g = product(norm(h, p + "norm2"), p + "mlp.linear_fc1")
            g = 0.5 * g * (1 + np.tanh(math.sqrt(2 / math.pi) * (g + 0.044715 * g**3)))
            h = h + product(g, p + "mlp.linear_fc2")
        h = product(norm(h, "merger.norm").reshape(n // 4, -1), "merger.linear_fc1")
        h = h * 0.5 * (1 + np.vectorize(math.erf)(h / math.sqrt(2)))
        return product(h, "merger.linear_fc2")


@mac
@pytest.mark.parametrize("tensor", [True, False])
@pytest.mark.parametrize(
    "heads, head, mlp, kind, qwen4",
    [
        (8, 72, 1100, "BF16", False),
        (2, 64, 256, "BF16", False),
        (4, 32, 200, "F16", False),
        (4, 64, 300, "BF16", True),
    ],
)
def test_grid(tmp_path, heads, head, mlp, kind, qwen4, tensor):
    try:
        Gpu()
    except GpuError as e:
        pytest.skip(str(e))
    small = SmallGrid(tmp_path, heads, head, mlp, kind, qwen4=qwen4)
    tower = Grid(tmp_path, tensor, 80)
    if tensor and not tower.tensor:
        pytest.skip("needs a GPU with neural accelerators")
    for width, height in [(320, 256), (64, 512), (640, 64), (320, 256)]:
        image = picture_of(width, height)
        picture = Picture(image, 16, 2, 80, None, 4)
        got = tower.encode(picture)
        assert picture.grid == (height // 32, width // 32) and got.shape == (picture.tokens, 96)
        assert difference(got, small.encode(image)) < 0.02


class SmallPixtral:
    """The files of a small random tower of Mistral Small, and what it should make of an image."""

    def __init__(self, folder, heads, head, mlp, kind="BF16", layers=5, text=128, bits=False):
        rng = np.random.default_rng(heads)
        dim = heads * head
        self.heads, self.head, self.layers, self.dim = heads, head, layers, dim
        self.config = {
            "model_type": "mistral3", "image_token_index": ONE, "spatial_merge_size": 2,
            "text_config": {"hidden_size": text, "rms_norm_eps": 1e-5},
            "vision_config": {
                "model_type": "pixtral", "hidden_size": dim, "num_attention_heads": heads,
                "head_dim": head, "intermediate_size": mlp, "num_hidden_layers": layers,
                "patch_size": 14, "image_size": 1540, "rope_theta": 10000.0, "hidden_act": "gelu",
            },
        }  # fmt: skip
        vision, project = "vision_tower.vision_model.", "multi_modal_projector."
        shapes = {
            vision + "patch_conv.weight": (dim, 14, 14, 3),
            vision + "ln_pre.weight": (dim,),
            project + "norm.weight": (dim,),
            project + "patch_merger.merging_layer.weight": (dim, 4 * dim),
            project + "linear_1.weight": (text, dim),
            project + "linear_2.weight": (text, text),
        }
        for i in range(layers):
            p = f"{vision}transformer.layers.{i}."
            shapes |= {f"{p}attention.{x}_proj.weight": (dim, dim) for x in "qkvo"}
            shapes |= {
                p + "feed_forward.gate_proj.weight": (mlp, dim),
                p + "feed_forward.up_proj.weight": (mlp, dim),
                p + "feed_forward.down_proj.weight": (dim, mlp),
                p + "attention_norm.weight": (dim,),
                p + "ffn_norm.weight": (dim,),
            }
        self.w, tensors = {}, {}
        for name, shape in shapes.items():
            plain = name.removesuffix(".weight")
            if len(shape) == 2 and (project in name or bits):
                self.w[plain] = quantized(rng, tensors, plain, *shape)
                continue
            size = 0.3 if len(shape) == 1 else np.prod(shape[1:]) ** -0.5
            a = rng.standard_normal(shape) * size + (len(shape) == 1)
            if kind == "BF16":
                stored = to_bfloat(a)
                self.w[plain] = (stored.astype(np.uint32) << 16).view(np.float32).astype(float)
            else:
                stored = a.astype(np.float16)
                self.w[plain] = stored.astype(float)
            tensors[name] = kind, stored
        self.tensors = tensors
        Small.write(self, folder, tensors)

    def encode(self, image):
        w, vision = self.w, "vision_tower.vision_model."
        columns, rows = image.width // 14, image.height // 14
        n, half = rows * columns, self.head // 2

        def norm(x, name):
            return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * w[name]

        mean = [0.48145466, 0.4578275, 0.40821073]
        deviation = [0.26862954, 0.26130258, 0.27577711]
        pixels = (np.asarray(image) / 255 - mean) / deviation
        h, angles = [], []
        freq = 1e4 ** (-np.arange(half) / half)
        for r in range(rows):
            for c in range(columns):
                patch = pixels[r * 14 : r * 14 + 14, c * 14 : c * 14 + 14]
                h.append(np.einsum("dyxc,yxc->d", w[vision + "patch_conv"], patch))
                angles.append(np.concatenate([r * freq[0::2], c * freq[1::2]]))
        h, angles = norm(np.array(h), vision + "ln_pre"), np.array(angles)[:, None]

        def rotate(x):
            a, b = np.split(x, 2, -1)
            cos, sin = np.cos(angles), np.sin(angles)
            return np.concatenate([a * cos - b * sin, a * sin + b * cos], -1)

        for i in range(self.layers):
            p = f"{vision}transformer.layers.{i}."
            x = norm(h, p + "attention_norm")
            q, k, v = (
                (x @ w[f"{p}attention.{a}_proj"].T).reshape(n, self.heads, self.head) for a in "qkv"
            )
            scores = np.einsum("ihd,jhd->hij", rotate(q), rotate(k)) / math.sqrt(self.head)
            scores = np.exp(scores - scores.max(-1, keepdims=True))
            scores /= scores.sum(-1, keepdims=True)
            made = np.einsum("hij,jhd->ihd", scores, v).reshape(n, -1)
            h = h + made @ w[p + "attention.o_proj"].T
            x = norm(h, p + "ffn_norm")
            gate = x @ w[p + "feed_forward.gate_proj"].T
            made = gate / (1 + np.exp(-gate)) * (x @ w[p + "feed_forward.up_proj"].T)
            h = h + made @ w[p + "feed_forward.down_proj"].T
        h = norm(h, "multi_modal_projector.norm").reshape(rows, columns, -1)
        four = [h[i::2, j::2] for i in range(2) for j in range(2)]
        h = np.stack(four, -1).reshape(n // 4, -1)  # each number of all four patches together
        h = h @ w["multi_modal_projector.patch_merger.merging_layer"].T
        h = h @ w["multi_modal_projector.linear_1"].T
        h = h * 0.5 * (1 + np.vectorize(math.erf)(h / math.sqrt(2)))
        return h @ w["multi_modal_projector.linear_2"].T


@mac
@pytest.mark.parametrize("tensor", [True, False])
@pytest.mark.parametrize(
    "heads, head, mlp, kind, bits",
    [
        (4, 64, 1100, "BF16", False),
        (2, 64, 256, "F16", False),
        (4, 32, 192, "BF16", False),
        (4, 64, 320, "BF16", True),
    ],
)
def test_pixtral(tmp_path, heads, head, mlp, kind, bits, tensor):
    try:
        Gpu()
    except GpuError as e:
        pytest.skip(str(e))
    small = SmallPixtral(tmp_path, heads, head, mlp, kind, bits=bits)
    tower = Pixtral(tmp_path, tensor, 80)
    if tensor and not tower.tensor:
        pytest.skip("needs a GPU with neural accelerators")
    for width, height in [(280, 224), (56, 448), (560, 28), (280, 224)]:
        image = picture_of(width, height)
        picture = Picture(image, 14, 2, 80, edge=1540)
        assert picture.grid == (height // 28, width // 28)
        got = tower.encode(picture)
        assert got.shape == (picture.tokens, 128)
        assert difference(got, small.encode(image)) < 0.02


def test_mistral_without_a_description_of_its_tower(tmp_path):
    """Some files have a tower and do not say so, and others say so and have none."""
    small = SmallPixtral(tmp_path, 16, 64, 4096, layers=1)
    del small.config["vision_config"]
    Small.write(small, tmp_path, small.tensors)
    config = vision.read_config(tmp_path)
    assert config["vision_config"] == vision.PIXTRAL and tower_of(config) is Pixtral
    small.config["vision_config"] = vision.PIXTRAL
    Small.write(small, tmp_path, {"x": small.tensors["multi_modal_projector.norm.weight"]})
    assert "vision_config" not in vision.read_config(tmp_path)
    assert vision.tower_bytes(tmp_path) == 0


def test_chat_template_in_a_file_of_its_own(senses, tmp_path):
    """The first files of Mistral Small 3.1 have it only there."""
    messages = [{"role": "user", "content": [{"type": "text", "text": "w1 w2"}]}]
    want = senses.text.encode_chat(messages)
    template = (tmp_path / "chat_template.jinja").read_text()
    (tmp_path / "chat_template.jinja").unlink()
    (tmp_path / "chat_template.json").write_text(json.dumps({"chat_template": template}))
    assert Text(tmp_path).encode_chat(messages) == want


def test_sizes_for_mistral():
    """Those that transformers gives, if they do not have more tokens than allowed."""
    assert within(100, 50, 28, 1540, 1024) == (112, 56)
    assert within(1540, 1540, 28, 1540, 4096) == (1540, 1540)
    assert within(3000, 1000, 28, 1540, 4096) == (1540, 532)
    assert within(1, 5000, 28, 1540, 4096) == (28, 1540)
    rng = np.random.default_rng(0)
    for width, height in [(20000, 100), *rng.integers(1, 5000, (500, 2)).tolist()]:
        for most in (1, 64, 1024):
            w, h = within(width, height, 28, 1540, most)
            assert w % 28 == h % 28 == 0 and 0 < w * h // 784 <= most and max(w, h) <= 1540


def test_images_of_mistral(senses, tmp_path, monkeypatch):
    """A token ends every row, and each row of vectors has a place of its own."""
    SmallPixtral(tmp_path, 2, 64, 256)
    tokenizer = senses.text.tokenizer
    after, end = (tokenizer.token_to_id(x) for x in ("[IMG_BREAK]", "[IMG_END]"))

    class FakePixtral(Pixtral):
        def __init__(self, path, tensor, most):
            assert most == 80

        def encode(self, picture):
            return np.arange(picture.tokens)[:, None].repeat(DIM, 1)

    monkeypatch.setattr(vision, "Pixtral", FakePixtral)
    model = SimpleNamespace(**vars(senses.model) | {"max_context": 99, "image_tokens": 80})
    mistral, seen = Senses(tmp_path, model), []
    text = SimpleNamespace(
        tokenizer=tokenizer,
        encode_media=lambda messages, parts: (seen.extend(parts), ([0] * 9, [2]))[1],
    )
    _, rows = mistral.read(text, [], [("image", png(gray(4, 84, 50)))])
    assert seen == [("<|image|>", "", [*[ONE] * 3, after, *[ONE] * 3, end])]
    assert [r.start for r in rows] == [2, 6] and rows[0].digest != rows[1].digest
    assert [r.vectors[:, 0].tolist() for r in rows] == [[0, 1, 2], [3, 4, 5]]
    assert not any(r.whole for r in rows) and all(r.grid is None for r in rows)


def test_sizes_for_qwen():
    """Those that transformers gives, and never more tokens than allowed."""
    assert near(1200, 800, 32, 64, 16384) == (1216, 800)
    assert near(1920, 1080, 32, 64, 1024) == (1344, 768)
    assert near(100, 50, 32, 64, 1024) == (384, 192)
    rng = np.random.default_rng(0)
    for width, height in [(20000, 100), (100, 20000), *rng.integers(30, 5000, (500, 2)).tolist()]:
        for most in (64, 1024):
            w, h = near(width, height, 32, 64, most)
            assert w % 32 == h % 32 == 0 and 0 < w * h // 1024 <= most
    assert near(30, 5190, 32, 64, 64) == (32, 2048) and near(5190, 30, 32, 64, 64) == (2048, 32)
    with pytest.raises(ImageError, match="200 times"):
        near(2010, 10, 32, 64, 1024)


def test_gelu():
    x = np.linspace(-9, 9, 5001).astype(np.float32)
    want = [v * 0.5 * math.erfc(-v / math.sqrt(2)) for v in x.tolist()]
    np.testing.assert_allclose(gelu(x), want, atol=2e-6)


def test_all_images_of_gemma3_get_the_same_size():
    for size in ((10, 500), (896, 896), (2000, 1000)):
        picture = Picture(picture_of(*size), 14, 4, 256, 896)
        assert (picture.columns, picture.rows, picture.tokens) == (64, 64, 256)


class SmallPatches:
    """The files of a small random model without a tower, and what it should make of images and
    sounds."""

    def __init__(self, folder, bits, dim=128, text=192, patch=48, piece=640):
        rng = np.random.default_rng(bits)
        self.config = {
            "model_type": "gemma4_unified",
            "vision_config": {
                "model_type": "gemma4_unified_vision", "model_patch_size": patch,
                "mm_embed_dim": dim, "mm_posemb_size": 40, "num_soft_tokens": 40,
                "rms_norm_eps": EPS,
            },
            "audio_config": {"audio_samples_per_token": piece, "rms_norm_eps": EPS},
        }  # fmt: skip
        inputs = 3 * patch**2
        self.w, tensors = {}, {}
        shapes = {"patch_dense.bias": (dim,), "pos_embedding": (40, 2, dim)}
        for name, size in [("patch_ln1", inputs), ("patch_ln2", dim), ("pos_norm", dim)]:
            shapes |= {name + ".weight": (size,), name + ".bias": (size,)}
        for name, shape in shapes.items():
            stored = to_bfloat(rng.standard_normal(shape))
            tensors["vision_embedder." + name] = "BF16", stored
            self.w[name] = (stored.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        for name, outputs, size in [
            ("vision_embedder.patch_dense", dim, inputs),
            ("embed_vision.embedding_projection", text, dim),
            ("embed_audio.embedding_projection", text, piece),
        ]:
            codes = rng.integers(0, 2**bits, (outputs, size // 64, 64))
            # Powers of two, which bfloat holds as they are
            scales = 2.0 ** rng.integers(-9, -6, (outputs, size // 64))
            each = 32 // bits
            words = codes.reshape(outputs, -1, each) << (np.arange(each) * bits)
            tensors[name + ".weight"] = "U32", words.sum(-1).astype(np.uint32)
            tensors[name + ".scales"] = "BF16", to_bfloat(scales)
            middle = -(2.0 ** (bits - 1)) * scales
            tensors[name + ".biases"] = "BF16", to_bfloat(middle)
            self.w[name] = (codes * scales[..., None] + middle[..., None]).reshape(outputs, size)
        Small.write(self, folder, tensors)

    def encode(self, image, columns, rows, patch=48):
        w, out = self.w, []

        def norm(x, name):
            x = (x - x.mean()) / math.sqrt(x.var() + 1e-5)
            return x * w[name + ".weight"] + w[name + ".bias"]

        for y in range(rows):
            for x in range(columns):
                part = np.asarray(image)[y * patch : (y + 1) * patch, x * patch : (x + 1) * patch]
                h = norm(part.reshape(-1) / 255.0, "patch_ln1")
                h = w["vision_embedder.patch_dense"] @ h + w["patch_dense.bias"]
                h = norm(h, "patch_ln2") + w["pos_embedding"][x, 0] + w["pos_embedding"][y, 1]
                h = norm(h, "pos_norm")
                h = h / math.sqrt((h * h).mean() + EPS)
                out.append(w["embed_vision.embedding_projection"] @ h)
        return np.array(out)


@pytest.mark.parametrize("bits", [4, 8])
def test_patches(tmp_path, bits):
    small = SmallPatches(tmp_path, bits)
    patches = Patches(tmp_path)
    image = picture_of(48 * 8, 48 * 5)  # needs no other size
    picture = Picture(image, 48, 1, 40)
    want = small.encode(image, 8, 5)
    assert picture.tokens == 40 and difference(patches.encode(picture), want) < 1e-5

    samples = np.random.default_rng(0).uniform(-0.1, 0.1, 1500).astype(np.float32)
    sound = Sound(samples, 640)
    whole = np.concatenate([samples, np.zeros(420)]).reshape(3, 640)
    want = whole / np.sqrt((whole**2).mean(1, keepdims=True) + EPS)
    want = want @ small.w["embed_audio.embedding_projection"].T
    assert sound.tokens == 3 and difference(patches.hear(sound), want) < 1e-5
    # Silence is fine too.
    assert not patches.hear(Sound(np.zeros(640, np.float32), 640)).any()


def test_which_models_see_and_hear(tmp_path):
    SmallPatches(tmp_path, 4)
    both = json.loads((tmp_path / "config.json").read_text())
    assert unsupported(both) is None and deaf(both) is None and vision.tower_bytes(tmp_path) > 0
    assert "cannot hear" in deaf({"model_type": "llama"})
    assert "yet" in deaf({"model_type": "gemma3n", "audio_config": {"model_type": "gemma3n_audio"}})


def test_room_for_both_towers(tmp_path):
    Small(tmp_path, 2, 64, 256, clips=True)
    config = json.loads((tmp_path / "config.json").read_text())
    see = vision.tower_bytes(tmp_path)
    SmallEars(tmp_path, 2, 64)
    config |= json.loads((tmp_path / "config.json").read_text())
    hear = vision.tower_bytes(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert unsupported(config) is None and deaf(config) is None
    assert vision.tower_bytes(tmp_path) == see + hear and min(see, hear) > 0
    config["audio_config"]["attention_context_right"] = 2
    assert "shape" in deaf(config)


def test_models_without_a_tower():
    assert "cannot see" in unsupported({"model_type": "llama"})
    assert "yet" in unsupported({"model_type": "llava", "vision_config": {"model_type": "siglip"}})


# ---------------------------------------------------------------- chats

TEMPLATE = """{% for m in messages %}{% if m.content is string %}{{ m.content }}{% else %}
{% for part in m.content %}{% if part.type == 'image' %}<|image|>{% elif part.type == 'audio' %}<|audio|>{% else %}{{ part.text }}{% endif %}
{% endfor %}{% endif %} . {% endfor %}"""
BEGIN, ONE, END = 901, 902, 903
HEAR, PIECE, STOP = 904, 905, 906
CONFIG = {
    "model_type": "gemma4", "boi_token_id": BEGIN, "image_token_id": ONE, "eoi_token_id": END,
    "vision_config": {
        "model_type": "gemma4_vision", "hidden_size": 64, "num_attention_heads": 1,
        "patch_size": 16, "pooling_kernel_size": 3, "default_output_length": 6,
    },
}  # fmt: skip


def url_of(image, kind="PNG"):
    return f"data:image/{kind.lower()};base64," + base64.b64encode(png(image, kind)).decode()


def image_part(url):
    return {"type": "image_url", "image_url": {"url": url}}


@pytest.fixture
def senses(tmp_path, monkeypatch):
    """With a tower whose vectors have the mean color of a patch, and that counts its work."""
    vocab = {f"w{i}": i for i in range(900)} | {".": 900}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="."))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.decoder = decoders.Fuse()
    tokenizer.add_special_tokens(
        [
            "<|image>",
            "<|image|>",
            "<image|>",
            "<|audio>",
            "<|audio|>",
            "<audio|>",
            "[IMG_BREAK]",
            "[IMG_END]",
        ]
    )
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "chat_template.jinja").write_text(TEMPLATE.replace("\n", ""))
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    worked = []

    class FakeTower:
        def __init__(self, path, tensor):
            pass

        def encode(self, picture):
            worked.append(picture.tokens)
            color = int(picture.pixels.mean())
            return np.arange(picture.tokens)[:, None].repeat(DIM, 1) + color

    monkeypatch.setattr(vision, "Tower", FakeTower)
    model = SimpleNamespace(
        max_context=64,
        can_see=True,
        image_tokens=1024,
        stored=lambda v: v,
        config=SimpleNamespace(tensor=True),
    )
    result = Senses(tmp_path, model)
    result.worked, result.text = worked, Text(tmp_path)
    return result


@pytest.fixture
def hearing(senses, tmp_path, monkeypatch):
    """Hears too, and makes vectors with how many samples of a piece are not zero."""
    config = CONFIG | {
        "model_type": "gemma4_unified", "boa_token_id": HEAR, "audio_token_id": PIECE,
        "eoa_token_index": STOP, "audio_config": {"audio_samples_per_token": 640},
        "text_config": {"use_bidirectional_attention": "vision"},
        "vision_config": {"model_patch_size": 48, "num_soft_tokens": 6},
    }  # fmt: skip
    (tmp_path / "config.json").write_text(json.dumps(config))

    class FakePatches(vision.Tower):
        def hear(self, sound):
            senses.worked.append(sound.tokens)
            return (sound.pieces != 0).sum(1)[:, None].repeat(DIM, 1)

    monkeypatch.setattr(vision, "Patches", FakePatches)
    result = Senses(tmp_path, senses.model)
    result.worked, result.text = senses.worked, senses.text
    return result


def sound_part(raw, kind="wav"):
    data = base64.b64encode(raw).decode()
    return {"type": "input_audio", "input_audio": {"data": data, "format": kind}}


def gray(level, width=300, height=200):
    return Image.new("RGB", (width, height), (level,) * 3)


def test_chats_with_images(senses):
    a, b = gray(10, 300, 200), gray(20, 480, 48)
    messages = [
        {"role": "system", "content": "w1"},
        {"role": "user", "content": [{"type": "text", "text": "w2"}, image_part(url_of(a))]},
        {"role": "user", "content": [image_part(url_of(b)), {"type": "text", "text": "w3"}]},
    ]
    asked, sources = take_media(messages)
    assert messages[1]["content"][1]["type"] == "image_url"  # not changed
    tokens, images = senses.read(senses.text, asked, sources)
    first, second = [BEGIN, *[ONE] * 6, END], [BEGIN, *[ONE] * 6, END]
    assert tokens == [1, 900, 2, *first, 900, *second, 3, 900]
    assert [i.start for i in images] == [4, 13]
    assert [i.vectors[0, 0] for i in images] == [10, 20]
    # Images that it has seen need no work.
    senses.read(senses.text, asked, [*sources[1:], ("image", png(a, "PNG"))])
    assert len(senses.worked) == 2


def test_chats_with_sound(hearing):
    raw = wav(np.full(1500, 0.25))
    parts = [sound_part(raw), {"type": "text", "text": "w4 <|audio|>"}, image_part(url_of(gray(7)))]
    asked, media = take_media([{"role": "user", "content": parts}])
    tokens, (sound, image) = hearing.read(hearing.text, asked, media)
    assert tokens == [HEAR, *[PIECE] * 3, STOP, 4, PIECE, BEGIN, *[ONE] * 6, END, 900]
    assert (sound.start, image.start) == (1, 8)
    assert sound.vectors[:, 0].tolist() == [640, 640, 220]
    assert image.whole and not sound.whole
    # An array has the same samples, so there is nothing to do.
    asked, media = take_media([{"content": [{"type": "audio", "audio": raw}]}], local=True)
    hearing.read(hearing.text, asked, media)
    asked, media = take_media([{"content": [{"type": "audio", "audio": np.float32([1])}]}], True)
    hearing.read(hearing.text, asked, media)
    assert hearing.worked == [3, 6, 1]
    for bad in (np.zeros(0), np.zeros((2, 9)), np.arange(9), np.zeros(480001), np.array([np.nan])):
        with pytest.raises(SoundError):
            hearing.read(hearing.text, [], [("audio", bad)])


def test_small_models_hear_and_see(senses, tmp_path, monkeypatch):
    """E2B and E4B have a tower for each, and tokens of images do not see those after them."""
    config = CONFIG | {
        "boa_token_id": HEAR, "audio_token_id": PIECE, "eoa_token_id": STOP,
        "text_config": {"use_bidirectional_attention": None},
        "audio_config": {
            "model_type": "gemma4_audio", "hidden_size": 64, "num_attention_heads": 1,
            "attention_chunk_size": 12, "attention_context_left": 13,
            "subsampling_conv_channels": [128, 32],
        },
    }  # fmt: skip
    (tmp_path / "config.json").write_text(json.dumps(config))

    class FakeEars(vision.Tower):
        def hear(self, sound):
            senses.worked.append("sound")
            return np.zeros((sound.tokens, DIM))

    monkeypatch.setattr(vision, "Ears", FakeEars)
    small = Senses(tmp_path, senses.model)
    parts = [sound_part(wav(np.full(1500, 0.25))), image_part(url_of(gray(7)))]
    asked, media = take_media([{"role": "user", "content": parts}])
    tokens, (sound, image) = small.read(senses.text, asked, media)
    assert tokens == [HEAR, *[PIECE] * 3, STOP, BEGIN, *[ONE] * 6, END, 900]
    assert not image.whole and not sound.whole and len(sound.vectors) == 3
    assert senses.worked == ["sound", 6]


def test_models_that_only_see(senses):
    asked, media = take_media([{"content": [sound_part(wav(tone(300)))]}])
    with pytest.raises(ValueError, match="cannot hear"):
        senses.read(senses.text, asked, media)


def test_newlines_around_images(senses, tmp_path, monkeypatch):
    """In Gemma 3, they can form one token with those of the text."""
    config = CONFIG | {
        "model_type": "gemma3", "mm_tokens_per_image": 4,
        "vision_config": {
            "model_type": "siglip_vision_model", "image_size": 56, "patch_size": 14,
        },
    }  # fmt: skip
    (tmp_path / "config.json").write_text(json.dumps(config))
    monkeypatch.setattr(vision, "Siglip", vision.Tower)  # the fake one
    gemma, seen = Senses(tmp_path, senses.model), []
    text = SimpleNamespace(
        tokenizer=senses.text.tokenizer,
        encode_media=lambda messages, parts: (seen.extend(parts), ([0] * 9, [2]))[1],
    )
    _, (image,) = gemma.read(text, [], [("image", png(gray(4)))])
    assert seen == [("<|image>", "\n\n", [BEGIN, *[ONE] * 4, END])]
    assert (image.start, len(image.vectors)) == (3, 4)

    read = []
    senses.text._encode_part = lambda part: read.append(part) or [len(read)]
    senses.text._render = lambda messages, kwargs: "a\n<|image>\nb<|image>"
    tokens, starts = senses.text.encode_media(
        [], [("<|image>", "\n\n", [7]), ("<|image>", "", [8])]
    )
    assert read == ["a\n\n\n", "\n\n\nb", ""] and tokens == [1, 7, 2, 8, 3] and starts == [1, 3]


def test_images_of_qwen(senses, tmp_path, monkeypatch):
    """The template writes the tokens around an image, and its tokens have rows and columns."""
    small = SmallGrid(tmp_path, 2, 64, 256)
    made = []

    class FakeGrid(vision.Tower):
        def __init__(self, path, tensor, most):
            made.append(most)

    monkeypatch.setattr(vision, "Grid", FakeGrid)
    model = SimpleNamespace(**vars(senses.model) | {"max_context": 99, "image_tokens": 80})
    qwen, seen = Senses(tmp_path, model), []
    monkeypatch.setattr(FakeGrid, "encode", lambda self, p: np.zeros((p.tokens, 96)))
    text = SimpleNamespace(
        tokenizer=senses.text.tokenizer,
        encode_media=lambda messages, parts: (seen.extend(parts), ([0] * 9, [2]))[1],
    )
    _, (image,) = qwen.read(text, [], [("image", png(gray(4, 640, 256)))])
    assert small.config["image_token_id"] == ONE and made == [80]
    # At least 64 tokens, so it is made larger than its 20 by 8.
    assert image.grid[0] * image.grid[1] == len(image.vectors) and image.grid[1] > image.grid[0]
    assert seen == [("<|image|>", "", [ONE] * len(image.vectors))]
    assert image.start == 2 and not image.whole


def test_typed_marks_are_no_images(senses):
    parts = [{"type": "text", "text": "w5 <|image|> w6"}, {"type": "image", "image": gray(9)}]
    asked, sources = take_media([{"role": "user", "content": parts}], local=True)
    tokens, images = senses.read(senses.text, asked, sources)
    assert len(images) == 1 and tokens[images[0].start - 1] == BEGIN
    assert tokens[:4] == [5, ONE, 6, BEGIN]


def test_images_that_a_template_leaves_out(senses):
    senses.text.template = senses.text.template.environment.from_string("{{ messages[0].content }}")
    asked, sources = take_media([{"role": "user", "content": [image_part(url_of(gray(1)))]}])
    with pytest.raises(ValueError, match="shows 0 of the 1"):
        senses.read(senses.text, asked, sources)


def test_many_images(senses):
    with pytest.raises(ValueError, match="limit"):
        senses.read(senses.text, [], [("image", png(gray(i))) for i in range(20)])
    assert not senses.worked


def test_little_memory_for_images(senses, tmp_path):
    senses.model.can_see = False
    with pytest.raises(ValueError, match="--max-context"):
        Senses(tmp_path, senses.model).read(senses.text, [], [("image", png(gray(1)))])
    senses.model.image_tokens = 0
    with pytest.raises(ValueError, match="turned off"):
        Senses(tmp_path, senses.model).read(senses.text, [], [("image", png(gray(1)))])


def test_sources(tmp_path):
    def take(part, local=False):
        return take_media([{"role": "user", "content": [part]}], local)[1][0][1]

    raw, path = png(gray(3)), tmp_path / "a.png"
    path.write_bytes(raw)
    assert take(image_part(url_of(gray(3)))) == raw
    assert take({"type": "image_url", "image_url": url_of(gray(3))}) == raw
    for source in (path, str(path), raw, gray(3)):
        assert take({"type": "image", "image": source}, True) is source
        with pytest.raises(ImageError):
            take({"type": "image", "image": source})
    # Neither the server nor Python fetches anything.
    for url in (
        "http://a/b.png",
        "https://a/b.png",
        "file:///etc/hosts",
        "data:text/plain,hi",
        None,
    ):
        for local in (True, False):
            with pytest.raises(ImageError):
                take(image_part(url), local)
    with pytest.raises(ImageError, match="broken"):
        take(image_part("data:image/png;base64,!!!!"))
    with pytest.raises(ValueError, match="videos"):
        take({"type": "video_url"})


def test_sources_of_sound(tmp_path):
    def take(part, local=False):
        return take_media([{"role": "user", "content": [part]}], local)[1][0]

    raw = wav(tone(440))
    assert take(sound_part(raw)) == ("audio", raw)
    for source in ("a.wav", tmp_path, raw):
        assert take({"type": "audio", "audio": source}, True) == ("audio", source)
        with pytest.raises(SoundError):
            take({"type": "audio", "audio": source})
    for part, reason in [
        (sound_part(raw, "mp3"), "must be wav"),
        ({"type": "input_audio"}, "needs data"),
        ({"type": "input_audio", "input_audio": {"format": "wav", "data": 5}}, "needs data"),
        ({"type": "input_audio", "input_audio": {"format": "wav", "data": "!!!!"}}, "broken"),
        ({"type": "audio_url", "audio_url": {"url": "https://a/b.wav"}}, "input_audio"),
    ]:
        with pytest.raises(SoundError, match=reason):
            take(part)


def test_server(senses):
    scheduler = Scheduler(FakeModel())
    app = create_app(scheduler, senses.text, "fake", senses)
    client = TestClient(app)

    def ask(*parts, question="w7"):
        content = [*parts, {"type": "text", "text": question}]
        body = {"messages": [{"role": "user", "content": content}], "max_tokens": 3}
        return client.post("/v1/chat/completions", json=body)

    r = ask(image_part(url_of(gray(50)))).json()
    real = [BEGIN, *range(50, 56), END, 7, 900]
    assert r["choices"][0]["message"]["content"] == senses.text.decode(expected(real, 3))
    assert r["usage"]["prompt_tokens"] == len(real)
    again = ask(image_part(url_of(gray(50))), question="w8").json()
    assert again["usage"]["prompt_tokens_details"]["cached_tokens"] == 8
    for url in ("https://example.com/a.png", "/etc/hosts", url_of(gray(1), "BMP"), None, 5):
        r = ask(image_part(url))
        assert r.status_code == 400 and r.json()["error"]["message"]
    app.state.worker.stop()

    blind = create_app(Scheduler(FakeModel()), senses.text, "fake")
    body = {"messages": [{"role": "user", "content": [image_part(url_of(gray(1)))]}]}
    r = TestClient(blind).post("/v1/chat/completions", json=body)
    assert r.status_code == 400 and "only reads text" in r.json()["error"]["message"]
    blind.state.worker.stop()


def test_sound_in_the_server(hearing):
    scheduler = Scheduler(FakeModel())
    app = create_app(scheduler, hearing.text, "fake", hearing)
    client = TestClient(app)

    def ask(raw, kind="wav"):
        content = [sound_part(raw, kind), {"type": "text", "text": "w7"}]
        body = {"messages": [{"role": "user", "content": content}], "max_tokens": 3}
        return client.post("/v1/chat/completions", json=body)

    r = ask(wav(np.full(700, 0.5))).json()
    real = [HEAR, 640, 60, STOP, 7, 900]
    assert r["choices"][0]["message"]["content"] == hearing.text.decode(expected(real, 3))
    assert r["usage"]["prompt_tokens"] == len(real)
    for raw, kind in [(b"hello", "wav"), (wav(tone(440)), "mp3"), (wav(np.zeros(500000)), "wav")]:
        r = ask(raw, kind)
        assert r.status_code == 400 and r.json()["error"]["message"]
    app.state.worker.stop()
