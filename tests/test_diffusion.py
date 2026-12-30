"""Checks the kernels and transformers of image models against NumPy."""

import json

import numpy as np
import pytest

from ulmium.diffusion import PLAIN, Checkpoint, Kernels, Unsupported, padded
from ulmium.gpu import GpuError, Program

DIM, WIDTH, HIDDEN = 256, 128, 768
rng = np.random.default_rng(0)
START = rng.bit_generator.state


@pytest.fixture(autouse=True)
def same_numbers():
    """Every test gets the same random numbers, whichever tests ran before it."""
    rng.bit_generator.state = START


def bf16(a):
    return (np.asarray(a, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def from_bf16(a):
    return (a.astype(np.uint32) << 16).view(np.float32)


class Files:
    """Writes safetensors files and remembers what they mean."""

    def __init__(self):
        self.raw, self.real = {}, {}

    def linear(self, name, outputs, inputs, size=1.0):
        w = rng.integers(0, 256, (outputs, inputs), dtype=np.uint8)
        scale = size * rng.uniform(0.5, 1.5, (outputs, inputs // 64)) / 74 / inputs**0.5
        scales, biases = bf16(scale), bf16(-127.0 * scale)
        self.raw.update({
            name + ".weight": ("U32", w.view(np.uint32)),
            name + ".scales": ("BF16", scales),
            name + ".biases": ("BF16", biases),
        })  # fmt: skip
        s, b = (np.repeat(from_bf16(x), 64, 1) for x in (scales, biases))
        self.real[name] = w * s + b

    def vector(self, name, values):
        self.raw[name] = "BF16", bf16(values)
        self.real[name] = from_bf16(bf16(values))

    def write(self, path):
        header, at = {}, 0
        for name, (kind, a) in self.raw.items():
            end = at + a.nbytes
            header[name] = {"dtype": kind, "shape": a.shape, "data_offsets": [at, end]}
            at = end
        head = json.dumps(header).encode()
        parts = [len(head).to_bytes(8, "little"), head]
        path.write_bytes(b"".join(parts + [a.tobytes() for _, a in self.raw.values()]))


@pytest.fixture(scope="module", params=[False, True], ids=["exact", "int8"])
def kernels(request):
    try:
        return Kernels(int8=request.param)
    except Unsupported as e:
        pytest.skip(str(e))


def off(got, want):
    """How far off a result is, for its size."""
    return np.linalg.norm(got - want) / np.linalg.norm(want)


def layer_norm(x):
    return (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-6)


def rms_norm(x, w, eps=1e-5):
    return x / np.sqrt((x**2).mean(-1, keepdims=True) + eps) * w


def silu(x):
    return x / (1 + np.exp(-x))


def rotate(x, turns):
    """x is [heads][tokens][WIDTH], with the pairs next to each other."""
    a, b = x[..., ::2], x[..., 1::2]
    cos, sin = turns[..., 0], turns[..., 1]
    return np.stack([a * cos - b * sin, a * sin + b * cos], -1).reshape(x.shape)


def attend(q, k, v):
    s = q @ k.transpose(0, 2, 1) / WIDTH**0.5
    s = np.exp(s - s.max(-1, keepdims=True))
    y = s / s.sum(-1, keepdims=True) @ v
    return y.transpose(1, 0, 2).reshape(y.shape[1], -1)


def split(x):
    return x.reshape(len(x), -1, WIDTH).transpose(1, 0, 2)


def flux2(real, latents, text, turns, time):
    """The transformer of FLUX.2 for one point in time."""
    n = len(text)
    half = 1 / 10000 ** (np.arange(128) / 128)
    t = np.concatenate([np.cos(time * half), np.sin(time * half)])
    t = silu(real["time_guidance_embed.linear_2"] @ silu(real["time_guidance_embed.linear_1"] @ t))
    image = latents @ real["x_embedder"].T
    text = text @ real["context_embedder"].T
    mod = [
        (real[f"{x}.linear"] @ t).reshape(-1, 3, DIM)
        for x in (
            "double_stream_modulation_img",
            "double_stream_modulation_txt",
            "single_stream_modulation",
        )
    ]

    def modulated(x, m):
        return layer_norm(x) * (1 + m[1]) + m[0]

    def mlp(x):
        a, b = np.split(x, 2, -1)
        return silu(a) * b

    names = [
        ("to_{}", "to_out", "ff", "norm_{}"),
        ("add_{}_proj", "to_add_out", "ff_context", "norm_added_{}"),
    ]
    for at in ("transformer_blocks.0.", "transformer_blocks.1."):
        sides = [image, text]
        q, k, v = [], [], []
        for x, m, (qkv, _, _, norm) in zip(sides, mod, names, strict=False):
            y = modulated(x, m[0])
            for name, to in zip("qkv", (q, k, v), strict=True):
                z = split(y @ real[f"{at}attn.{qkv.format(name)}"].T)
                if name != "v":
                    z = rms_norm(z, real[f"{at}attn.{norm.format(name)}.weight"])
                to.insert(0, z)
        q, k, v = (np.concatenate(x, 1) for x in (q, k, v))
        y = attend(rotate(q, turns), rotate(k, turns), v)
        for i, (part, m, (_, out, ff, _)) in enumerate(zip((y[n:], y[:n]), mod, names)):
            x = sides[i] + part @ real[f"{at}attn.{out}"].T * m[0][2]
            z = mlp(modulated(x, m[1]) @ real[f"{at}{ff}.linear_in"].T)
            sides[i] = x + z @ real[f"{at}{ff}.linear_out"].T * m[1][2]
        image, text = sides
    x = np.concatenate([text, image])
    for at in ("single_transformer_blocks.0.attn.", "single_transformer_blocks.1.attn."):
        y = modulated(x, mod[2][0]) @ real[at + "to_qkv_mlp_proj"].T
        q, k, v = (split(z) for z in np.split(y[:, : 3 * DIM], 3, -1))
        q, k = (rms_norm(z, real[f"{at}norm_{i}.weight"]) for z, i in ((q, "q"), (k, "k")))
        y = np.concatenate([attend(rotate(q, turns), rotate(k, turns), v), mlp(y[:, 3 * DIM :])], 1)
        x = x + y @ real[at + "to_out"].T * mod[2][0][2]
    scale, shift = np.split(real["norm_out.linear"] @ t, 2)
    return (layer_norm(x[n:]) * (1 + scale) + shift) @ real["proj_out"].T


def flux2_files():
    f = Files()
    f.linear("time_guidance_embed.linear_1", DIM, 256)
    f.linear("time_guidance_embed.linear_2", DIM, DIM)
    f.linear("double_stream_modulation_img.linear", 6 * DIM, DIM)
    f.linear("double_stream_modulation_txt.linear", 6 * DIM, DIM)
    f.linear("single_stream_modulation.linear", 3 * DIM, DIM)
    f.linear("norm_out.linear", 2 * DIM, DIM)
    f.linear("x_embedder", DIM, 128)
    f.linear("context_embedder", DIM, 640)
    f.linear("proj_out", 128, DIM)
    for at in ("transformer_blocks.0.", "transformer_blocks.1."):
        for x in "to_q to_k to_v to_out add_q_proj add_k_proj add_v_proj to_add_out".split():
            f.linear(f"{at}attn.{x}", DIM, DIM)
        for x in "norm_q norm_k norm_added_q norm_added_k".split():
            f.vector(f"{at}attn.{x}.weight", rng.uniform(0.5, 2, WIDTH))
        for x in ("ff", "ff_context"):
            f.linear(f"{at}{x}.linear_in", 2 * HIDDEN, DIM)
            f.linear(f"{at}{x}.linear_out", DIM, HIDDEN)
    for at in ("single_transformer_blocks.0.attn.", "single_transformer_blocks.1.attn."):
        f.linear(at + "to_qkv_mlp_proj", 3 * DIM + 2 * HIDDEN, DIM)
        f.linear(at + "to_out", DIM, DIM + HIDDEN)
        for x in "qk":
            f.vector(f"{at}norm_{x}.weight", rng.uniform(0.5, 2, WIDTH))
    return f


def convolve(x, w, b):
    """x is [height][width][inputs] and w [outputs][size][size][inputs]."""
    size = w.shape[1]
    x = np.pad(x, ((size // 2,) * 2, (size // 2,) * 2, (0, 0)))
    x = np.lib.stride_tricks.sliding_window_view(x, (size, size), (0, 1))
    return np.einsum("yxihw,ohwi->yxo", x, w, optimize=True) + b


def group_norm(x, w, b):
    y = x.reshape(-1, 32, x.shape[-1] // 32)
    mean, var = y.mean((0, 2), keepdims=True), y.var((0, 2), keepdims=True)
    return ((y - mean) / np.sqrt(var + 1e-6)).reshape(x.shape) * w + b


class Layers:
    """Random layers of a decoder or an encoder, and what they compute."""

    def __init__(self, prefix, last=True):
        self.f, self.real, self.prefix, self.last = Files(), {}, prefix, last

    def conv(self, name, outputs, size, inputs):
        w = rng.normal(size=(outputs, size, size, inputs)).astype(np.float32)
        w /= size * inputs**0.5
        self.real[name] = w
        raw = w if self.last else np.ascontiguousarray(w.transpose(0, 3, 1, 2))
        self.f.raw[f"{self.prefix}{name}.weight"] = "F32", raw
        self.f.vector(f"{self.prefix}{name}.bias", rng.normal(size=outputs) / 4)
        self.real[name + ".bias"] = self.f.real[f"{self.prefix}{name}.bias"]

    def norm(self, name, channels):
        for x in ("weight", "bias"):
            self.f.vector(f"{self.prefix}{name}.{x}", rng.uniform(0.5, 1, channels))
            self.real[f"{name}.{x}"] = self.f.real[f"{self.prefix}{name}.{x}"]

    def resnet(self, name, inputs, outputs):
        self.norm(name + ".norm1", inputs)
        self.conv(name + ".conv1", outputs, 3, inputs)
        self.norm(name + ".norm2", outputs)
        self.conv(name + ".conv2", outputs, 3, outputs)
        if inputs != outputs:
            self.conv(name + ".conv_shortcut", outputs, 1, inputs)

    def middle(self, dim):
        self.resnet("mid_block.resnets.0", dim, dim)
        self.resnet("mid_block.resnets.1", dim, dim)
        self.norm("mid_block.attentions.0.group_norm", dim)
        for x in ("to_q", "to_k", "to_v", "to_out"):
            name = f"{self.prefix}mid_block.attentions.0.{x}"
            self.f.linear(name, dim, dim)
            self.f.vector(name + ".bias", rng.normal(size=dim) / 4)

    def run_conv(self, name, x):
        return convolve(x, self.real[name], self.real[name + ".bias"])

    def run_down(self, name, x):
        """Every other pixel, with a border of zeros below and right."""
        w = self.real[name]
        x = np.pad(x, ((0, 1), (0, 1), (0, 0)))
        x = np.lib.stride_tricks.sliding_window_view(x, (3, 3), (0, 1))[::2, ::2]
        return np.einsum("yxihw,ohwi->yxo", x, w, optimize=True) + self.real[name + ".bias"]

    def run_norm(self, name, x):
        return group_norm(x, self.real[name + ".weight"], self.real[name + ".bias"])

    def run_resnet(self, name, x):
        y = self.run_conv(name + ".conv1", silu(self.run_norm(name + ".norm1", x)))
        y = self.run_conv(name + ".conv2", silu(self.run_norm(name + ".norm2", y)))
        short = name + ".conv_shortcut"
        return y + (self.run_conv(short, x) if short in self.real else x)

    def run_middle(self, x):
        x = self.run_resnet("mid_block.resnets.0", x)
        at, real = f"{self.prefix}mid_block.attentions.0.", self.f.real
        y = self.run_norm("mid_block.attentions.0.group_norm", x).reshape(-1, x.shape[-1])
        q, k, v = (y @ real[at + i].T + real[at + i + ".bias"] for i in ("to_q", "to_k", "to_v"))
        s = q @ k.T / x.shape[-1] ** 0.5
        s = np.exp(s - s.max(-1, keepdims=True))
        y = s / s.sum(-1, keepdims=True) @ v @ real[at + "to_out"].T + real[at + "to_out.bias"]
        return self.run_resnet("mid_block.resnets.1", x + y.reshape(x.shape))


@pytest.mark.parametrize("last", [True, False], ids=["channels-last", "channels-first"])
def test_image_decoder(kernels, tmp_path, last):
    from ulmium.vae import Decoder

    l = Layers("decoder.", last)
    l.conv("conv_in", 256, 3, 16)
    l.middle(256)
    l.resnet("up_blocks.0.resnets.0", 256, 256)
    l.conv("up_blocks.0.upsamplers.0.conv", 256, 3, 256)
    l.resnet("up_blocks.1.resnets.0", 256, 128)
    l.norm("conv_norm_out", 128)
    l.conv("conv_out", 3, 3, 128)
    l.f.write(tmp_path / "0.safetensors")

    decoder = Decoder(kernels, Checkpoint(tmp_path))
    for height, width in ((6, 10), (4, 21)):
        latents = rng.normal(size=(height, width, 16)).astype(np.float32)
        x = l.run_middle(l.run_conv("conv_in", latents))
        x = l.run_resnet("up_blocks.0.resnets.0", x)
        x = l.run_conv("up_blocks.0.upsamplers.0.conv", x.repeat(2, 0).repeat(2, 1))
        x = l.run_resnet("up_blocks.1.resnets.0", x)
        x = l.run_conv("conv_out", silu(l.run_norm("conv_norm_out", x)))
        error = off(decoder(latents), x)
        print("error", error)
        assert error < 0.03  # the weights of convolutions have 8 bits


@pytest.mark.parametrize("last", [True, False], ids=["channels-last", "channels-first"])
def test_image_encoder(kernels, tmp_path, last):
    from ulmium.vae import Encoder

    l = Layers("encoder.", last)
    l.conv("conv_in", 128, 3, 3)
    l.resnet("down_blocks.0.resnets.0", 128, 128)
    l.conv("down_blocks.0.downsamplers.0.conv", 128, 3, 128)
    l.resnet("down_blocks.1.resnets.0", 128, 256)
    l.conv("down_blocks.1.downsamplers.0.conv", 256, 3, 256)
    l.resnet("down_blocks.2.resnets.0", 256, 256)
    l.middle(256)
    l.norm("conv_norm_out", 256)
    l.conv("conv_out", 32, 3, 256)
    l.f.write(tmp_path / "0.safetensors")

    encoder = Encoder(kernels, Checkpoint(tmp_path))
    for height, width in ((24, 40), (16, 84), (68, 36)):
        pixels = rng.uniform(-1, 1, (height, width, 3)).astype(np.float32)
        x = l.run_conv("conv_in", pixels)
        for i in range(3):
            x = l.run_resnet(f"down_blocks.{i}.resnets.0", x)
            if i < 2:
                x = l.run_down(f"down_blocks.{i}.downsamplers.0.conv", x)
        x = l.run_conv("conv_out", silu(l.run_norm("conv_norm_out", l.run_middle(x))))
        for _ in range(2):
            made = encoder(pixels)
        assert made.shape == (height // 4, width // 4, 32)
        error = off(made, x)
        print("error", error)
        assert error < 0.03


@pytest.mark.parametrize("sizes", [[], [(6, 4), (3, 11)]], ids=["text", "images"])
def test_flux2_transformer(kernels, tmp_path, sizes):
    from ulmium.flux2 import Transformer

    files = flux2_files()
    files.write(tmp_path / "0.safetensors")
    model = Transformer(kernels, Checkpoint(tmp_path))
    height, width, times = 9, 15, [1000.0, 400.0]
    text = rng.normal(size=(48, 640)).astype(np.float32)
    latents = rng.normal(size=(height * width, 128)).astype(np.float32)
    images = [rng.normal(size=(*size, 128)).astype(np.float32) for size in sizes]
    for _ in range(2):  # the second time with memory that has been used
        model.start(text, height, width, times, images)

    places = np.zeros((48, 4))
    places[:, 3] = np.arange(48)
    for i, (h, w) in enumerate([(height, width), *sizes]):
        more = [np.full(h * w, 10 * i), *np.divmod(np.arange(h * w), w), np.zeros(h * w)]
        places = np.concatenate([places, np.stack(more, 1)])
    everything = np.concatenate([latents, *(x.reshape(-1, 128) for x in images)])
    speed = 1 / 2000 ** (np.arange(16) / 16)
    angles = (places[:, :, None] * speed).reshape(len(places), -1)
    turns = np.stack([np.cos(angles), np.sin(angles)], -1)
    for i, time in enumerate(times):
        want = flux2(files.real, everything, text, turns, time)[: len(latents)]
        error = off(model.step(i, latents), want)
        print("error", error)
        assert error < (0.05 if kernels.fast != kernels.exact else 0.005)


def test_qwen3(kernels, tmp_path):
    from ulmium.qwen3 import TextEncoder

    f, dim, heads, kv = Files(), 256, 4, 2
    f.linear("embed_tokens", 128, dim)
    for i in range(3):
        at = f"layers.{i}."
        f.linear(at + "self_attn.q_proj", heads * WIDTH, dim)
        f.linear(at + "self_attn.k_proj", kv * WIDTH, dim)
        f.linear(at + "self_attn.v_proj", kv * WIDTH, dim)
        f.linear(at + "self_attn.o_proj", dim, heads * WIDTH)
        f.linear(at + "mlp.gate_proj", 2 * dim, dim)
        f.linear(at + "mlp.up_proj", 2 * dim, dim)
        f.linear(at + "mlp.down_proj", dim, 2 * dim)
        for x in ("input_layernorm", "post_attention_layernorm"):
            f.vector(f"{at}{x}.weight", rng.uniform(0.5, 2, dim))
        for x in "qk":
            f.vector(f"{at}self_attn.{x}_norm.weight", rng.uniform(0.5, 2, WIDTH))
    f.write(tmp_path / "0.safetensors")
    count, room = 75, 160
    ids = rng.integers(0, 128, room)
    got = TextEncoder(kernels, Checkpoint(tmp_path), 3)(ids, count, [1, 3])

    real = f.real
    x = real["embed_tokens"][ids]
    angles = np.outer(np.arange(room), 1 / 1e6 ** (np.arange(64) / 64))
    turns = np.stack([np.cos(angles), np.sin(angles)], -1)
    order = np.arange(WIDTH).reshape(2, -1).T.reshape(-1)  # to pairs that are neighbours
    hidden = np.triu(np.ones((room, room), bool), 1)
    hidden[:, count:] = True
    want = []
    for i in range(3):
        at = f"layers.{i}."
        y = rms_norm(x, real[at + "input_layernorm.weight"], 1e-6)
        q, k, v = (split(y @ real[f"{at}self_attn.{j}_proj"].T) for j in "qkv")
        q, k = (
            rotate(rms_norm(z, real[f"{at}self_attn.{j}_norm.weight"], 1e-6)[..., order], turns)
            for z, j in ((q, "q"), (k, "k"))
        )
        s = q @ np.repeat(k, heads // kv, 0).transpose(0, 2, 1) / WIDTH**0.5
        s = np.where(hidden, -np.inf, s)
        s = np.exp(s - s.max(-1, keepdims=True))
        y = s / s.sum(-1, keepdims=True) @ np.repeat(v, heads // kv, 0)
        x = x + y.transpose(1, 0, 2).reshape(room, -1) @ real[at + "self_attn.o_proj"].T
        y = rms_norm(x, real[at + "post_attention_layernorm.weight"], 1e-6)
        y = silu(y @ real[at + "mlp.gate_proj"].T) * (y @ real[at + "mlp.up_proj"].T)
        x = x + y @ real[at + "mlp.down_proj"].T
        want.append(x)
    error = max(off(got[0], want[0]), off(got[1], want[2]))
    print("error", error)
    assert error < (0.05 if kernels.fast != kernels.exact else 0.005)


def zimage_block(real, at, x, turns, time=None):
    m = [1, 1, 1, 1]
    if time is not None:
        name = at + "adaLN_modulation.0"
        m = (real[name] @ time + real[name + ".bias"]).reshape(4, -1)
        m = [1 + m[0], np.tanh(m[1]), 1 + m[2], np.tanh(m[3])]
    y = rms_norm(x, real[at + "attention_norm1.weight"]) * m[0]
    q, k, v = (split(y @ real[f"{at}attention.to_{i}"].T) for i in "qkv")
    q, k = (
        rotate(rms_norm(z, real[f"{at}attention.norm_{i}.weight"]), turns)
        for z, i in ((q, "q"), (k, "k"))
    )
    y = attend(q, k, v) @ real[at + "attention.to_out.0"].T
    x = x + rms_norm(y, real[at + "attention_norm2.weight"]) * m[1]
    y = rms_norm(x, real[at + "ffn_norm1.weight"]) * m[2]
    y = silu(y @ real[at + "feed_forward.w1"].T) * (y @ real[at + "feed_forward.w3"].T)
    y = y @ real[at + "feed_forward.w2"].T
    return x + rms_norm(y, real[at + "ffn_norm2.weight"]) * m[3]


def zimage_files():
    f = Files()

    def dense(name, outputs, inputs):
        """Weights that are not quantized yet."""
        w = rng.normal(size=(outputs, inputs)).astype(np.float32) / inputs**0.5
        f.raw[name + ".weight"], f.real[name] = ("F32", w), w

    def with_bias(name, outputs, inputs):
        dense(name, outputs, inputs)
        f.vector(name + ".bias", rng.normal(size=outputs) / 2)

    with_bias("all_x_embedder.2-1", DIM, 64)
    with_bias("all_final_layer.2-1.linear", 64, DIM)
    with_bias("all_final_layer.2-1.adaLN_modulation.1", DIM, 256)
    with_bias("t_embedder.mlp.0", 512, 256)
    with_bias("t_embedder.mlp.2", 256, 512)
    f.vector("cap_embedder.0.weight", rng.uniform(0.5, 2, 320))
    with_bias("cap_embedder.1", DIM, 320)
    f.vector("x_pad_token", rng.normal(size=DIM))
    f.vector("cap_pad_token", rng.normal(size=DIM))
    for part, count in (("noise_refiner", 2), ("context_refiner", 2), ("layers", 2)):
        for i in range(count):
            at = f"{part}.{i}."
            for x in ("to_q", "to_k", "to_v", "to_out.0"):
                dense(f"{at}attention.{x}", DIM, DIM)
            dense(at + "feed_forward.w1", HIDDEN, DIM)
            dense(at + "feed_forward.w3", HIDDEN, DIM)
            dense(at + "feed_forward.w2", DIM, HIDDEN)
            for x in "qk":
                f.vector(f"{at}attention.norm_{x}.weight", rng.uniform(0.5, 2, WIDTH))
            for x in ("attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2"):
                f.vector(f"{at}{x}.weight", rng.uniform(0.5, 2, DIM))
            if part != "context_refiner":
                with_bias(at + "adaLN_modulation.0", 4 * DIM, 256)
    return f


def test_zimage_transformer(kernels, tmp_path):
    from ulmium.zimage import Transformer

    files = zimage_files()
    files.write(tmp_path / "0.safetensors")
    real = files.real
    height, width, count = 9, 15, 37
    text = rng.normal(size=(count, 320)).astype(np.float32)
    latents = rng.normal(size=(height * width, 64)).astype(np.float32)
    times = [0.0, 700.0]
    model = Transformer(kernels, Checkpoint(tmp_path))
    model.start(text, height, width, times)

    first = 160  # 135 image tokens, padded to a multiple of 32
    places = np.zeros((first + 64, 3))
    places[:135, 0] = 65
    places[:135, 1], places[:135, 2] = np.divmod(np.arange(135), width)
    places[first:, 0] = 1 + np.arange(64)
    angles = np.concatenate(
        [
            np.outer(places[:, i], 1 / 256 ** (np.arange(0, size, 2) / size))
            for i, size in enumerate((32, 48, 48))
        ],
        1,
    )
    turns = np.stack([np.cos(angles), np.sin(angles)], -1)
    texts = np.tile(real["cap_pad_token"], (64, 1))
    x = rms_norm(text, real["cap_embedder.0.weight"])
    texts[:count] = x @ real["cap_embedder.1"].T + real["cap_embedder.1.bias"]
    for i in range(2):
        texts = zimage_block(real, f"context_refiner.{i}.", texts, turns[first:])
    for step, time in enumerate(times):
        angles = time / 10000 ** (np.arange(128) / 128)
        t = np.concatenate([np.cos(angles), np.sin(angles)])
        t = silu(real["t_embedder.mlp.0"] @ t + real["t_embedder.mlp.0.bias"])
        t = real["t_embedder.mlp.2"] @ t + real["t_embedder.mlp.2.bias"]
        image = np.tile(real["x_pad_token"], (first, 1))
        image[:135] = latents @ real["all_x_embedder.2-1"].T + real["all_x_embedder.2-1.bias"]
        for i in range(2):
            image = zimage_block(real, f"noise_refiner.{i}.", image, turns[:first], t)
        x = np.concatenate([image, texts])
        for i in range(2):
            x = zimage_block(real, f"layers.{i}.", x, turns, t)
        at = "all_final_layer.2-1."
        scale = 1 + real[at + "adaLN_modulation.1"] @ silu(t) + real[at + "adaLN_modulation.1.bias"]
        x = (layer_norm(x[:135]) * scale) @ real[at + "linear"].T + real[at + "linear.bias"]
        error = off(model.step(step, latents), -x)
        print("error", error)
        assert error < (0.05 if kernels.fast != kernels.exact else 0.02)


def test_wide_matrix(kernels):
    """A row with more groups than a threadgroup has threads, as in the connector of LTX-2.3."""
    weights = rng.normal(size=(64, 1100 * 64)).astype(np.float32)
    x = rng.normal(size=(3, weights.shape[1])).astype(np.float32)
    linear, made = kernels.quantize(weights), kernels.gpu.memory(padded(3) * 64 * 4)
    p = Program()
    kernels.product(p, kernels.exact, linear, 3, kernels.rounded(x), made, PLAIN)
    kernels.gpu.run(p)
    assert off(made.array(np.float32, padded(3), 64)[:3], x @ weights.T) < 0.02


def test_too_many_threads(kernels):
    p, memory = Program(), kernels.gpu.memory(64)
    p.add(kernels._pipeline(kernels.exact, "copy"), [memory, memory], [0], (1,), 5000)
    with pytest.raises(GpuError):
        kernels.gpu.run(p)
