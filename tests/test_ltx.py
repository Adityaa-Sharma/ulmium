"""Checks the transformers of LTX-2.3 against NumPy."""

import numpy as np
import pytest

from test_diffusion import Files, kernels, layer_norm, off, rng, same_numbers, silu  # noqa: F401
from ulmium import ltx, sound, video
from ulmium.diffusion import Checkpoint, wave

VIDEO, AUDIO, HEADS = 4096, 2048, 32


def rms(x, eps=1e-6):
    return x / np.sqrt((x**2).mean(-1, keepdims=True) + eps)


def turned(x, turns):
    """x is [tokens][all heads]. The halves of each head make the pairs."""
    if turns is None:
        return x
    y = x.reshape(len(x), HEADS, 2, -1)
    t = turns.reshape(len(x), HEADS, -1, 2)
    a, b, cos, sin = y[:, :, 0], y[:, :, 1], t[..., 0], t[..., 1]
    return np.stack([a * cos - b * sin, a * sin + b * cos], 2).reshape(x.shape)


def attention(real, at, x, other, turns, other_turns, out="to_out", eps=1e-6):
    def dense(name, y):
        return y @ real[f"{at}.{name}"].T + real[f"{at}.{name}.bias"]

    q = turned(rms(dense("to_q", x), eps) * real[f"{at}.q_norm.weight"], turns)
    k = turned(rms(dense("to_k", other), eps) * real[f"{at}.k_norm.weight"], other_turns)
    v = dense("to_v", other)
    q, k, v = (y.reshape(len(y), HEADS, -1).transpose(1, 0, 2) for y in (q, k, v))
    s = q @ k.transpose(0, 2, 1) / q.shape[-1] ** 0.5
    s = np.exp(s - s.max(-1, keepdims=True))
    y = s / s.sum(-1, keepdims=True) @ v
    y *= 2 / (1 + np.exp(-dense("to_gate_logits", x))).T[..., None]
    return dense(out, y.transpose(1, 0, 2).reshape(len(x), -1))


def mlp(real, first, last, x):
    x = x @ real[first].T + real[first + ".bias"]
    x = 0.5 * x * (1 + np.tanh((2 / np.pi) ** 0.5 * (x + 0.044715 * x**3)))
    return x @ real[last].T + real[last + ".bias"]


class More(Files):
    def dense(self, name, outputs, inputs, size=1.0):
        self.linear(name, outputs, inputs, size)
        self.vector(name + ".bias", 0.1 * rng.normal(size=outputs))

    def plain(self, name, outputs, inputs, size=1.0):
        self.vector(name + ".weight", size * rng.normal(size=(outputs, inputs)) / inputs**0.5)
        self.real[name] = self.real[name + ".weight"]
        self.vector(name + ".bias", 0.1 * rng.normal(size=outputs))

    def attention(self, at, dim, other, inner, out="to_out"):
        self.dense(at + ".to_q", inner, dim)
        self.dense(at + ".to_k", inner, other)
        self.dense(at + ".to_v", inner, other)
        self.dense(at + "." + out, dim, inner)
        self.plain(at + ".to_gate_logits", HEADS, dim)
        for x in "qk":
            self.vector(f"{at}.{x}_norm.weight", rng.uniform(0.5, 1.5, inner))


def transformer_files():
    f = More()
    for prefix, dim in (("", VIDEO), ("audio_", AUDIO)):
        f.dense(prefix + "patchify_proj", dim, 128)
        f.dense(prefix + "proj_out", 128, dim)
        f.vector(prefix + "scale_shift_table", 0.1 * rng.normal(size=(2, dim)))
    for name, dim, count in (
        ("adaln_single", VIDEO, 9),
        ("audio_adaln_single", AUDIO, 9),
        ("prompt_adaln_single", VIDEO, 2),
        ("audio_prompt_adaln_single", AUDIO, 2),
        ("av_ca_video_scale_shift_adaln_single", VIDEO, 4),
        ("av_ca_audio_scale_shift_adaln_single", AUDIO, 4),
        ("av_ca_a2v_gate_adaln_single", VIDEO, 1),
        ("av_ca_v2a_gate_adaln_single", AUDIO, 1),
    ):
        f.plain(name + ".emb.timestep_embedder.linear1", dim, 256)
        f.plain(name + ".emb.timestep_embedder.linear2", dim, dim)
        f.plain(name + ".linear", count * dim, dim)
    for i in range(2):
        at = f"transformer_blocks.{i}."
        for name, dim, other, inner in (
            ("attn1", VIDEO, VIDEO, VIDEO),
            ("audio_attn1", AUDIO, AUDIO, AUDIO),
            ("attn2", VIDEO, VIDEO, VIDEO),
            ("audio_attn2", AUDIO, AUDIO, AUDIO),
            ("audio_to_video_attn", VIDEO, AUDIO, AUDIO),
            ("video_to_audio_attn", AUDIO, VIDEO, AUDIO),
        ):
            f.attention(at + name, dim, other, inner)
        for name, dim in (("ff", VIDEO), ("audio_ff", AUDIO)):
            f.dense(f"{at}{name}.proj_in", 4 * dim, dim)
            f.dense(f"{at}{name}.proj_out", dim, 4 * dim)
        for name, count, dim in (
            ("scale_shift_table", 9, VIDEO),
            ("audio_scale_shift_table", 9, AUDIO),
            ("prompt_scale_shift_table", 2, VIDEO),
            ("audio_prompt_scale_shift_table", 2, AUDIO),
            ("scale_shift_table_a2v_ca_video", 5, VIDEO),
            ("scale_shift_table_a2v_ca_audio", 5, AUDIO),
        ):
            f.vector(at + name, 0.3 * rng.normal(size=(count, dim)))
    return f


def transformer(real, latents, texts, positions, time, clean=0):
    def modulation(name, count, time=time):
        x = wave(np.array([time * 1000]))[0]
        for i in (1, 2):
            at = f"{name}.emb.timestep_embedder.linear{i}"
            x = real[at] @ (x if i == 1 else silu(x)) + real[at + ".bias"]
        return (real[name + ".linear"] @ silu(x) + real[name + ".linear.bias"]).reshape(
            count, -1
        ), x

    video, audio = (
        x @ real[f"{p}patchify_proj"].T + real[f"{p}patchify_proj.bias"]
        for x, p in zip(latents, ("", "audio_"), strict=True)
    )
    longest = 20, 2048, 2048
    turns = ltx.split_turns(positions[0], longest, VIDEO)
    audio_turns = ltx.split_turns(positions[1], longest, AUDIO)
    cross = ltx.split_turns(positions[0][:, :1], longest, AUDIO)
    made, last = modulation("adaln_single", 9)
    # A row per token. The first ones have no noise.
    still = [modulation("adaln_single", 9, 0)[i][..., None, :].repeat(clean, -2) for i in (0, 1)]
    made, last = (
        np.concatenate([a, b[..., None, :].repeat(len(video) - clean, -2)], -2)
        for a, b in zip(still, (made, last), strict=True)
    )
    audio_made, audio_last = modulation("audio_adaln_single", 9)
    for i in range(2):
        at = f"transformer_blocks.{i}."
        v = made + real[at + "scale_shift_table"][:, None]
        a = audio_made + real[at + "audio_scale_shift_table"]
        x = rms(video) * (1 + v[1]) + v[0]
        video = video + attention(real, at + "attn1", x, x, turns, turns) * v[2]
        x = rms(audio) * (1 + a[1]) + a[0]
        audio = audio + attention(real, at + "audio_attn1", x, x, audio_turns, audio_turns) * a[2]
        m = modulation("prompt_adaln_single", 2)[0] + real[at + "prompt_scale_shift_table"]
        x, t = rms(video) * (1 + v[7]) + v[6], texts[0] * (1 + m[1]) + m[0]
        video = video + attention(real, at + "attn2", x, t, None, None) * v[8]
        m = modulation("audio_prompt_adaln_single", 2)[0]
        m = m + real[at + "audio_prompt_scale_shift_table"]
        x, t = rms(audio) * (1 + a[7]) + a[6], texts[1] * (1 + m[1]) + m[0]
        audio = audio + attention(real, at + "audio_attn2", x, t, None, None) * a[8]
        tables = [real[f"{at}scale_shift_table_a2v_ca_{x}"] for x in ("video", "audio")]
        vm = modulation("av_ca_video_scale_shift_adaln_single", 4)[0] + tables[0][:4]
        am = modulation("av_ca_audio_scale_shift_adaln_single", 4)[0] + tables[1][:4]
        x, y = rms(video), rms(audio)
        z = attention(real, at + "audio_to_video_attn", x * (1 + vm[0]) + vm[1],
                      y * (1 + am[0]) + am[1], cross, audio_turns)  # fmt: skip
        w = attention(real, at + "video_to_audio_attn", y * (1 + am[2]) + am[3],
                      x * (1 + vm[2]) + vm[3], audio_turns, cross)  # fmt: skip
        video = video + z * (modulation("av_ca_a2v_gate_adaln_single", 1)[0][0] + tables[0][4])
        audio = audio + w * (modulation("av_ca_v2a_gate_adaln_single", 1)[0][0] + tables[1][4])
        x = rms(video) * (1 + v[4]) + v[3]
        video = video + mlp(real, at + "ff.proj_in", at + "ff.proj_out", x) * v[5]
        x = rms(audio) * (1 + a[4]) + a[3]
        audio = audio + mlp(real, at + "audio_ff.proj_in", at + "audio_ff.proj_out", x) * a[5]
    results = []
    for x, p, end in ((video, "", last), (audio, "audio_", audio_last)):
        table = real[p + "scale_shift_table"]
        shift, scale = (table[:, None] if end.ndim == 2 else table) + end
        x = layer_norm(x) * (1 + scale) + shift
        results.append(x @ real[p + "proj_out"].T + real[p + "proj_out.bias"])
    return results


@pytest.mark.parametrize("clean", [0, 63], ids=["text", "image"])
def test_transformer(kernels, tmp_path, clean):  # noqa: F811
    f = transformer_files()
    f.write(tmp_path / "model.safetensors")
    t = ltx.Transformer(kernels, Checkpoint(tmp_path))
    frames, height, width, sounds = 3, 7, 9, 21
    grid = np.meshgrid(np.arange(frames) / 3, np.arange(height) * 32 + 16,
                       np.arange(width) * 32 + 16, indexing="ij")  # fmt: skip
    positions = np.stack(grid, -1).reshape(-1, 3), np.arange(sounds)[:, None] / 25
    latents = [rng.normal(size=(len(x), 128)).astype(np.float32) for x in positions]
    texts = [rng.normal(size=(40, dim)).astype(np.float32) for dim in (VIDEO, AUDIO)]
    times = 0.975, 0.4
    t.start(texts, positions, times, clean)
    for i, time in enumerate(times):
        want = transformer(f.real, latents, texts, positions, time, clean)
        for got, w in zip(t.step(i, latents), want, strict=True):
            print(kernels.fast != kernels.exact, off(got, w))
            assert off(got, w) < (0.02 if kernels.fast == kernels.exact else 0.05)


def test_connector(kernels, tmp_path):  # noqa: F811
    f, layers, width = More(), 7, 64
    for kind, dim in (("video", VIDEO), ("audio", AUDIO)):
        f.dense(f"connector.text_embedding_projection.{kind}_aggregate_embed", dim, layers * width)
        at = f"connector.{kind}_embeddings_connector."
        f.vector(at + "learnable_registers", rng.normal(size=(128, dim)))
        for i in range(2):
            block = f"{at}transformer_1d_blocks.{i}."
            f.attention(block + "attn1", dim, dim, dim, "to_out.0")
            f.dense(block + "ff.net.0.proj", 4 * dim, dim)
            f.dense(block + "ff.net.2", dim, 4 * dim)
    f.write(tmp_path / "connector.safetensors")
    count, tokens = 19, 256
    states = 1000 * rng.normal(size=(layers, count, width)).astype(np.float32)
    got = ltx.Connector(kernels, Checkpoint(tmp_path))(states, tokens)
    rows = rms(states).transpose(1, 2, 0).reshape(count, -1)
    for result, kind, dim in zip(got, ("video", "audio"), (VIDEO, AUDIO), strict=True):
        name = f"connector.text_embedding_projection.{kind}_aggregate_embed"
        at = f"connector.{kind}_embeddings_connector."
        x = np.tile(f.real[at + "learnable_registers"], (tokens // 128, 1))
        x[:count] = rows * (dim / width) ** 0.5 @ f.real[name].T + f.real[name + ".bias"]
        turns = ltx.split_turns(np.arange(tokens)[:, None], (4096,), dim)
        for i in range(2):
            block = f"{at}transformer_1d_blocks.{i}."
            y = rms(x)
            x = x + attention(f.real, block + "attn1", y, y, turns, turns, "to_out.0", 1e-5)
            x = x + mlp(f.real, block + "ff.net.0.proj", block + "ff.net.2", rms(x))
        print(kind, off(result, rms(x)))
        assert off(result, rms(x)) < 0.02


def convolve(x, w, b, before, repeat=False):
    """x is [frame][y][x][in] and w [out][frames][y][x][in]. before is the padding there."""
    size = w.shape[1:4]
    pads = [(n, k - 1 - n) for n, k in zip(before, size, strict=True)]
    x = np.pad(x, [pads[0], (0, 0), (0, 0), (0, 0)], "edge" if repeat else "constant")
    x = np.pad(x, [(0, 0), *pads[1:], (0, 0)])
    views = np.lib.stride_tricks.sliding_window_view(x, size, (0, 1, 2))
    return np.einsum("fyxitkl,otkli->fyxo", views, w, optimize=True) + b


class Convolutions(Files):
    def convolution(self, name, outputs, size, inputs):
        w = rng.normal(size=(outputs, *size, inputs)) / (np.prod(size) * inputs) ** 0.5
        self.vector(name + ".weight", w)
        self.vector(name + ".bias", 0.1 * rng.normal(size=outputs))

    def run(self, name, x, before=(1, 1, 1), repeat=False):
        w = self.real[name + ".weight"]
        w = w if w.ndim == 5 else w[:, None]
        before = before if w.shape[2] > 1 else (0, 0, 0)
        return convolve(x, w, self.real[name + ".bias"], before, repeat)


def shuffle(x, wider, longer):
    f, h, w, c = x.shape
    c //= wider * wider * longer
    x = x.reshape(f, h, w, c, longer, wider, wider).transpose(0, 4, 1, 5, 2, 6, 3)
    x = x.reshape(f * longer, h * wider, w * wider, c)
    return x[1:] if longer > 1 else x


def test_upscaler(kernels, tmp_path):  # noqa: F811
    f, dim, cube = Convolutions(), 128, (3, 3, 3)
    f.convolution("up.initial_conv", dim, cube, 128)
    f.convolution("up.upsampler.0", 4 * dim, (3, 3), dim)
    f.convolution("up.final_conv", 128, cube, dim)
    names = ["up.res_blocks.0.", "up.post_upsample_res_blocks.0."]
    for at in names:
        for i in "12":
            f.convolution(f"{at}conv{i}", dim, cube, dim)
    for name in ["up.initial_norm"] + [f"{at}norm{i}" for at in names for i in "12"]:
        f.vector(name + ".weight", rng.uniform(0.5, 1.5, dim))
        f.vector(name + ".bias", 0.1 * rng.normal(size=dim))
    f.write(tmp_path / "up.safetensors")

    def norm(name, x):
        g = x.reshape(-1, 32, dim // 32)
        g = (g - g.mean((0, 2))[:, None]) / np.sqrt(g.var((0, 2))[:, None] + 1e-5)
        return g.reshape(x.shape) * f.real[name + ".weight"] + f.real[name + ".bias"]

    def block(at, x):
        y = silu(norm(at + "norm1", f.run(at + "conv1", x)))
        return silu(x + norm(at + "norm2", f.run(at + "conv2", y)))

    latents = rng.normal(size=(3, 5, 7, 128)).astype(np.float32)
    x = block(names[0], silu(norm("up.initial_norm", f.run("up.initial_conv", latents))))
    x = shuffle(f.run("up.upsampler.0", x, (0, 1, 1)), 2, 1)
    want = f.run("up.final_conv", block(names[1], x))
    got = video.Upscaler(kernels, Checkpoint(tmp_path))(latents)
    print(off(got, want))
    assert got.shape == want.shape and off(got, want) < 0.03


def test_frame_encoder(kernels, tmp_path):  # noqa: F811
    f, cube = Convolutions(), (3, 3, 3)
    f.vector("vae.per_channel_statistics._mean_of_means", rng.normal(size=128))
    f.vector("vae.per_channel_statistics._std_of_means", rng.uniform(0.5, 1.5, 128))
    f.convolution("vae.conv_in.conv", 128, cube, 48)
    sizes = 128, 256, 512, 1024, 1024
    blocks = 2, 1, 3, 1, 1
    shrinks = video.FrameEncoder.SHRINKS
    for i, dim in enumerate(sizes):
        for block in range(blocks[i]):
            for x in "12":
                name = f"vae.down_blocks.{2 * i}.res_blocks.{block}.conv{x}.conv"
                f.convolution(name, dim, cube, dim)
        if i < 4:
            frames, by = shrinks[i]
            outputs = sizes[i + 1] // (frames * by**2)
            f.convolution(f"vae.down_blocks.{2 * i + 1}.conv.conv", outputs, cube, dim)
    f.convolution("vae.conv_out.conv", 129, cube, 1024)
    # The real model has values here that are too large for 16 bits.
    for name in ("down_blocks.7.conv", "down_blocks.8.res_blocks.0.conv2"):
        f.vector(f"vae.{name}.conv.weight", 1e5 * f.real[f"vae.{name}.conv.weight"])
    f.write(tmp_path / "vae.safetensors")

    def run(name, x):
        """As for whole videos: the first frame also stands for the two before it."""
        return f.run(f"vae.{name}.conv", x, (2, 1, 1), repeat=True)

    def fold(x, frames, by):
        n, h, w, c = x.shape
        x = x.reshape(n // frames, frames, h // by, by, w // by, by, c)
        return x.transpose(0, 2, 4, 6, 1, 3, 5).reshape(n // frames, h // by, w // by, -1)

    pixels = rng.uniform(-1, 1, (64, 96, 3)).astype(np.float32)
    x = np.zeros((1, 16, 24, 48))
    for color in range(3):
        for i in range(16):
            x[..., color * 16 + i] = pixels[i % 4 :: 4, i // 4 :: 4, color]
    x = run("conv_in", x)
    for i in range(5):
        for block in range(blocks[i]):
            at = f"down_blocks.{2 * i}.res_blocks.{block}.conv"
            x = x + run(at + "2", silu(rms(run(at + "1", silu(rms(x, 1e-8))), 1e-8)))
        if i < 4:
            if shrinks[i][0] == 2:
                x = np.concatenate([x[:1], x])
            made = fold(run(f"down_blocks.{2 * i + 1}.conv", x), *shrinks[i])
            x = made + fold(x, *shrinks[i]).reshape(*made.shape, -1).mean(-1)
    x = run("conv_out", silu(rms(x, 1e-8)))[0, :, :, :128]
    want = x - f.real["vae.per_channel_statistics._mean_of_means"]
    want = want / f.real["vae.per_channel_statistics._std_of_means"]
    got = video.FrameEncoder(kernels, Checkpoint(tmp_path))(pixels)
    print(off(got, want))
    assert got.shape == want.shape == (2, 3, 128) and off(got, want) < 0.03


def test_video_decoder(kernels, tmp_path):  # noqa: F811
    f, cube = Convolutions(), (3, 3, 3)
    f.vector("vae.per_channel_statistics.mean", rng.normal(size=128))
    f.vector("vae.per_channel_statistics.std", rng.uniform(0.5, 1.5, 128))
    f.convolution("vae.conv_in.conv", 256, cube, 128)
    sizes = 256, 256, 128, 128, 128
    for i, dim in enumerate(sizes):
        for x in "12":
            f.convolution(f"vae.up_blocks.{2 * i}.res_blocks.0.conv{x}.conv", dim, cube, dim)
        if i < 4:
            wider, longer = video.VideoDecoder.GROWS[i]
            f.convolution(f"vae.up_blocks.{2 * i + 1}.conv.conv",
                          sizes[i + 1] * wider**2 * longer, cube, dim)  # fmt: skip
    f.convolution("vae.conv_out.conv", 48, cube, 128)
    f.write(tmp_path / "vae.safetensors")

    def run(name, x):
        return f.run(f"vae.{name}.conv", x, repeat=True)

    latents = rng.normal(size=(2, 2, 3, 128)).astype(np.float32)
    x = latents * f.real["vae.per_channel_statistics.std"]
    x = run("conv_in", x + f.real["vae.per_channel_statistics.mean"])
    for i in range(5):
        at = f"up_blocks.{2 * i}.res_blocks.0.conv"
        x = x + run(at + "2", silu(rms(run(at + "1", silu(rms(x, 1e-8))), 1e-8)))
        if i < 4:
            x = shuffle(run(f"up_blocks.{2 * i + 1}.conv", x), *video.VideoDecoder.GROWS[i])
    x = run("conv_out", silu(rms(x, 1e-8)))
    n, h, w, _ = x.shape
    x = x.reshape(n, h, w, 3, 4, 4).transpose(0, 1, 5, 2, 4, 3).reshape(n, h * 4, w * 4, 3)
    want = (np.clip(x, -1, 1) + 1) * 127.5
    got = video.VideoDecoder(kernels, Checkpoint(tmp_path))(latents)
    print(np.abs(got - want).mean(), want.std())
    assert got.shape == want.shape == (9, 64, 96, 3)
    assert np.abs(got - want).mean() < 0.03 * want.std()


def test_audio_decoder(kernels, tmp_path):  # noqa: F811
    f, square = Convolutions(), (3, 3)
    f.vector("audio.per_channel_statistics._mean_of_means", rng.normal(size=128))
    f.vector("audio.per_channel_statistics._std_of_means", rng.uniform(0.5, 1.5, 128))
    f.convolution("audio.decoder.conv_in.conv", 256, square, 8)
    blocks = [("mid.block_1", 256, 256), ("mid.block_2", 256, 256)]
    blocks += [("up.2.block.0", 256, 256), ("up.1.block.0", 256, 256), ("up.0.block.0", 256, 128)]
    for at, inputs, outputs in blocks:
        f.convolution(f"audio.decoder.{at}.conv1.conv", outputs, square, inputs)
        f.convolution(f"audio.decoder.{at}.conv2.conv", outputs, square, outputs)
        if inputs != outputs:
            f.convolution(f"audio.decoder.{at}.nin_shortcut.conv", outputs, (1, 1), inputs)
    for i in (1, 2):
        f.convolution(f"audio.decoder.up.{i}.upsample.conv.conv", 256, square, 256)
    f.convolution("audio.decoder.conv_out.conv", 2, square, 128)
    f.write(tmp_path / "audio.safetensors")

    def run(name, x):
        return f.run(f"audio.decoder.{name}.conv", x, (0, 2, 1))

    latents = rng.normal(size=(5, 128)).astype(np.float32)
    x = latents * f.real["audio.per_channel_statistics._std_of_means"]
    x = x + f.real["audio.per_channel_statistics._mean_of_means"]
    x = run("conv_in", x.reshape(1, 5, 8, 16).transpose(0, 1, 3, 2))
    for at, inputs, outputs in blocks:
        y = run(at + ".conv2", silu(rms(run(at + ".conv1", silu(rms(x))))))
        x = y + (run(at + ".nin_shortcut", x) if inputs != outputs else x)
        if at[:4] in ("up.2", "up.1"):
            x = run(at[:4] + ".upsample.conv", x.repeat(2, 1).repeat(2, 2))[:, 1:]
    want = run("conv_out", silu(rms(x)))[0]
    got = video.AudioDecoder(kernels, Checkpoint(tmp_path))(latents)
    print(off(got, want), got.shape)
    assert got.shape == want.shape == (17, 64, 2) and off(got, want) < 0.03


class Sounds(Files):
    def convolution(self, name, outputs, taps, inputs, bias=True):
        w = rng.normal(size=(outputs, taps, inputs)) / (taps * inputs) ** 0.5
        self.vector(name + ".weight", w)
        if bias:
            self.vector(name + ".bias", 0.1 * rng.normal(size=outputs))

    def activation(self, at, channels):
        self.vector(at + ".act.alpha", 0.3 * rng.normal(size=channels))
        self.vector(at + ".act.beta", 0.3 * rng.normal(size=channels))
        for x in ("upsample.filter", "downsample.lowpass.filter"):
            self.vector(f"{at}.{x}", rng.uniform(0, 1 / 6, (1, 12, 1)))

    def generator(self, root, channels, rates, sizes):
        self.convolution(root + "conv_pre", channels, 7, 128)
        for i, taps in enumerate(sizes):
            self.convolution(f"{root}ups.{i}", channels // 2, taps, channels)
            channels //= 2
            for j, size in enumerate((3, 7, 11)):
                at = f"{root}resblocks.{i * 3 + j}."
                for n in "12":
                    for d in range(3):
                        self.convolution(f"{at}convs{n}.{d}", channels, size, channels)
                        self.activation(f"{at}acts{n}.{d}", channels)
        self.activation(root + "act_post", channels)
        self.convolution(root + "conv_post", 2, 7, channels, bias=False)


def run_generator(real, root, x, rates):
    """x is [time][channels]."""

    def convolution(name, x, dilation=1):
        w, b = real[name + ".weight"], real.get(name + ".bias", 0)
        reach = w.shape[1] // 2 * dilation
        x = np.pad(x, ((reach, reach), (0, 0)))
        views = np.lib.stride_tricks.sliding_window_view(x, 2 * reach + 1, 0)[..., ::dilation]
        return np.einsum("tik,oki->to", views, w, optimize=True) + b

    def transposed(name, x, rate):
        w = real[name + ".weight"]
        y = np.zeros(((len(x) - 1) * rate + w.shape[1], len(w)))
        for i, row in enumerate(x):
            y[i * rate : i * rate + w.shape[1]] += np.einsum("i,oki->ko", row, w)
        cut = (w.shape[1] - rate) // 2
        return y[cut : cut + len(x) * rate] + real[name + ".bias"]

    def activation(at, x):
        up, down = (
            real[f"{at}.{n}"].reshape(-1) for n in ("upsample.filter", "downsample.lowpass.filter")
        )
        y = np.zeros((2 * len(x), x.shape[1]))
        y[::2] = x
        y = np.pad(y, ((6, 5), (0, 0)), "edge")
        y = 2 * np.lib.stride_tricks.sliding_window_view(y, 12, 0) @ up
        a, b = np.exp(real[at + ".act.alpha"]), np.exp(real[at + ".act.beta"])
        y = y + np.sin(a * y) ** 2 / (b + 1e-9)
        y = np.pad(y, ((5, 6), (0, 0)), "edge")
        return np.lib.stride_tricks.sliding_window_view(y, 12, 0)[::2] @ down

    x = convolution(root + "conv_pre", x)
    for i, rate in enumerate(rates):
        x = transposed(f"{root}ups.{i}", x, rate)
        total = 0
        for j in range(3):
            y, at = x, f"{root}resblocks.{i * 3 + j}."
            for d, dilation in enumerate((1, 3, 5)):
                z = convolution(f"{at}convs1.{d}", activation(f"{at}acts1.{d}", y), dilation)
                y = y + convolution(f"{at}convs2.{d}", activation(f"{at}acts2.{d}", z))
            total = total + y / 3
        x = total
    return convolution(root + "conv_post", activation(root + "act_post", x))


def test_generator(kernels, tmp_path):  # noqa: F811
    f, rates = Sounds(), (5, 2, 6)
    f.generator("", 192, rates, (11, 4, 12))
    f.write(tmp_path / "sound.safetensors")
    x = rng.normal(size=(23, 128)).astype(np.float32)
    want = run_generator(f.real, "", x, rates)
    got = sound.Generator(kernels, Checkpoint(tmp_path), "", rates)(x)
    print(off(got, want), got.shape)
    assert got.shape == want.shape and off(got, want) < 0.003


def test_three_times():
    t = np.arange(400) / 16000
    x = np.stack([np.sin(2 * np.pi * hz * t) for hz in (440, 3000)])
    y = sound.three_times(x)
    want = np.stack([np.sin(2 * np.pi * hz * np.arange(1200) / 48000) for hz in (440, 3000)])
    assert y.shape == want.shape and off(y[:, 60:-60], want[:, 60:-60]) < 0.01
