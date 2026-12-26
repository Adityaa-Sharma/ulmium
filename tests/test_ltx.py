"""Checks the transformers of LTX-2.3 against NumPy."""

import numpy as np

from test_diffusion import Files, kernels, layer_norm, off, rng, silu  # noqa: F401
from ulmium import ltx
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


def transformer(real, latents, texts, positions, time):
    def modulation(name, count):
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
    audio_made, audio_last = modulation("audio_adaln_single", 9)
    for i in range(2):
        at = f"transformer_blocks.{i}."
        v = made + real[at + "scale_shift_table"]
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
        shift, scale = real[p + "scale_shift_table"] + end
        x = layer_norm(x) * (1 + scale) + shift
        results.append(x @ real[p + "proj_out"].T + real[p + "proj_out.bias"])
    return results


def test_transformer(kernels, tmp_path):  # noqa: F811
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
    t.start(texts, positions, times)
    for i, time in enumerate(times):
        want = transformer(f.real, latents, texts, positions, time)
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
