"""Compares the trained guesser with a plain NumPy implementation on a tiny random one."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

import ulmium
from test_metal import DIM, VOCAB, Checkpoint, Hybrid, bfloat, close, from_bfloat, norm, table
from ulmium.engine import BEST, EngineError, Model
from ulmium.gpu import Gpu, Program
from ulmium.guess import Guesser, Trained, noise
from ulmium.scheduler import Request, Scheduler

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="needs Metal")

HEADS, KV_HEADS, HEAD_DIM, INNER, LAYERS, RANK = 4, 2, 64, 192, 2, 64
SOURCES, BLOCK, MASK = [2, 0], 8, 5  # layers in an order of their own


class Small:
    """Writes a random guesser and keeps its weights as the engine rounds them."""

    def __init__(self, path, window=300, **changes):
        rng = np.random.default_rng(1)
        self.window, self.w, self.raw = window, {}, {}

        def add(name, *shape, gain=1.0, start=0.0):
            self.raw[name] = bfloat(start + gain * rng.normal(size=shape))
            self.w[name] = from_bfloat(self.raw[name])

        def matrix(name, out, width):
            add(name + ".weight", out, width, gain=1 / np.sqrt(width))
            self.w[name] = self.rounded(self.w.pop(name + ".weight"))

        matrix("fc", DIM, len(SOURCES) * DIM)
        matrix("candidate_selector.hidden_projection", RANK, DIM)
        for name in ("predecessor", "successor"):
            add(f"candidate_selector.{name}_codebook", VOCAB, RANK, gain=0.5)
        for name in ("hidden_norm.weight", "norm.weight"):
            add(name, DIM, gain=0.2, start=1)
        for i in range(LAYERS):
            p = f"layers.{i}."
            for name in ("input_layernorm", "post_attention_layernorm"):
                add(f"{p}{name}.weight", DIM, gain=0.2, start=1)
            for name in ("q_norm", "k_norm"):
                add(f"{p}self_attn.{name}.weight", HEAD_DIM, gain=0.2, start=1)
            matrix(p + "self_attn.q_proj", HEADS * HEAD_DIM, DIM)
            matrix(p + "self_attn.k_proj", KV_HEADS * HEAD_DIM, DIM)
            matrix(p + "self_attn.v_proj", KV_HEADS * HEAD_DIM, DIM)
            matrix(p + "self_attn.o_proj", DIM, HEADS * HEAD_DIM)
            matrix(p + "mlp.gate_proj", INNER, DIM)
            matrix(p + "mlp.up_proj", INNER, DIM)
            matrix(p + "mlp.down_proj", DIM, INNER)
            for name in ("attention_conv", "mlp_conv"):
                matrix(f"{p}{name}.kernel_projection", 4 * DIM // 16, DIM)
                add(f"{p}{name}.base_kernel", 2, 2, DIM, gain=0.3, start=0.5)
        cfg = {
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "dtype": "bfloat16",
            "is_causal": False,
            "hidden_size": DIM,
            "intermediate_size": INNER,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "layer_types": ["sliding_attention"] * LAYERS,
            "sliding_window": window,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_type": "default", "rope_theta": 1e6},
            "vocab_size": VOCAB,
            "max_position_embeddings": 1024,
            "num_target_layers": 4,
            "dflash_config": {
                "block_size": BLOCK,
                "mask_token_id": MASK,
                "target_layer_ids": SOURCES,
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": RANK,
                "selector_top_k": BEST,
            },
        }
        path.mkdir()
        (path / "config.json").write_text(json.dumps(cfg | changes))
        self.raw = {name: ("BF16", a) for name, a in self.raw.items()}
        Checkpoint.save(self, path / "model.safetensors")

    @staticmethod
    def rounded(a):
        """4 bits per weight, with a scale and a bias for every 64."""
        groups = a.reshape(len(a), -1, 64)
        least = groups.min(-1, keepdims=True)
        scale = from_bfloat(bfloat((groups.max(-1, keepdims=True) - least) / 15))
        bias = from_bfloat(bfloat(least))
        return (np.clip(np.rint((groups - bias) / scale), 0, 15) * scale + bias).reshape(a.shape)

    def turn(self, x, pos):
        half = HEAD_DIM // 2
        angle = np.asarray(pos)[:, None, None] * 1e6 ** (-np.arange(half) / half)
        a, b = np.split(x, 2, axis=-1)
        cos, sin = np.cos(angle), np.sin(angle)
        return np.concatenate([a * cos - b * sin, a * sin + b * cos], -1)

    def keys(self, x, layer, pos):
        w, p = self.w, f"layers.{layer}.self_attn."
        k = self.store(x @ w[p + "k_proj"].T).reshape(len(x), KV_HEADS, HEAD_DIM)
        v = self.store(x @ w[p + "v_proj"].T).reshape(len(x), KV_HEADS, HEAD_DIM)
        k = self.store(self.turn(norm(k, w[p + "k_norm.weight"]), pos))
        return (np.repeat(a, HEADS // KV_HEADS, axis=1) for a in (k, v))

    def mix(self, x, factors, base):
        before = np.concatenate([np.zeros((1, DIM)), x[:-1]])
        now, last = (np.repeat(factors[:, i], 16, axis=-1) + base[i] for i in range(2))
        return now * x + last * before

    def store(self, a):
        return from_bfloat(bfloat(a)) if self.coarse else a

    def layer(self, i, h, context, at):
        w, size, store = self.w, len(h), self.store
        first = max(0, at + size - self.window)
        p = f"layers.{i}."

        def around(h, name, part, between):
            x = store(norm(h, w[p + name]))
            factors = store(x @ w[f"{p}{part}.kernel_projection"].T).reshape(size, 2, 2, -1)
            base = w[f"{p}{part}.base_kernel"]
            y = store(between(store(self.mix(x, factors[:, 0], base[0]))))
            return store(h + store(self.mix(y, factors[:, 1], base[1])))

        def attend(x):
            q = store(x @ w[p + "self_attn.q_proj"].T).reshape(size, HEADS, HEAD_DIM)
            q = store(self.turn(norm(q, w[p + "self_attn.q_norm.weight"]), range(at, at + size)))
            kv = self.keys(context, i, range(at)), self.keys(x, i, range(at, at + size))
            k, v = (np.concatenate(a)[first:] for a in zip(*kv))
            score = np.einsum("ihd,jhd->hij", q, k) / np.sqrt(HEAD_DIM)
            score = np.exp(score - score.max(-1, keepdims=True))
            score /= score.sum(-1, keepdims=True)
            y = store(np.einsum("hij,jhd->ihd", score, v).reshape(size, -1))
            return y @ w[p + "self_attn.o_proj"].T

        def mlp(x):
            g, u = (store(x @ w[f"{p}mlp.{name}_proj"].T) for name in ("gate", "up"))
            return store(g / (1 + np.exp(-g)) * u) @ w[p + "mlp.down_proj"].T

        h = around(h, "input_layernorm.weight", "attention_conv", attend)
        return around(h, "post_attention_layernorm.weight", "mlp_conv", mlp)

    def __call__(self, model, tokens, size, coarse=False):
        """Logits and vectors for what comes after tokens, size - 1 of each.

        coarse rounds what the engine stores between its kernels to 16 bits, like the engine.
        """
        w, self.coarse = self.w, coarse
        store = self.store
        at = len(tokens) - 1
        model.hidden(tokens)
        seen = store(np.concatenate([model.trace[i + 1][:at] for i in SOURCES], -1))
        context = store(norm(store(seen @ w["fc"].T), w["hidden_norm.weight"]))
        h = model.w["model.embed_tokens"][[tokens[-1]] + [MASK] * (size - 1)]
        for i in range(LAYERS):
            h = self.layer(i, h, context, at)
        x = store(norm(h, w["norm.weight"]))[1:]
        return x @ model.w["lm_head"].T, x @ w["candidate_selector.hidden_projection"].T


@pytest.fixture(params=[True, False])
def path(request):
    return {"tensor": request.param}


@pytest.fixture
def pair(tmp_path, path):
    def load(window=300, **options):
        large = Hybrid(tmp_path, "BF16", layers=4)
        small = Small(tmp_path / "small", window)
        options = {"max_context": 256, "max_seqs": 8, "max_tokens": 128, "kv_gb": 0.05} | options
        return large, small, Model(tmp_path, guesser=tmp_path / "small", **path, **options)

    return load


def feed(model, tokens, at, blocks=(3, 1, 4, 0, 6, 2)):
    n = len(tokens)
    states = [(0, -1, 0, 0)]
    slot = model.submit(
        tokens, np.arange(at, at + n), [0] * n, table(model, *blocks), [], [], [], states=states
    )
    model.wait(slot, 0)


@pytest.mark.parametrize("window", [20, 33, 300])
def test_guesses(pair, window):
    """After steps of all sizes, some of which took tokens back."""
    large, small, model = pair(window)
    rng = np.random.default_rng(2)
    tokens = rng.integers(0, VOCAB, 130)
    at = 0
    for n, right in [(1, 1), (3, 1), (4, 4), (40, 40), (4, 2), (1, 1), (2, 1), (70, 70)]:
        size = int(rng.integers(2, BLOCK + 1))
        if at:
            count = int(rng.integers(1, size))
            blocks = table(model, 3, 1, 4, 0, 6, 2)[0]
            found, scores, vectors, _ = model.guess(int(tokens[at]), at, blocks, size, count)
            logits, want = small(large, tokens[: at + 1], size)
            near = small(large, tokens[: at + 1], size, coarse=True)
            for i in range(count):
                best = np.sort(logits[i])[::-1][:BEST]
                room = 0.03 * np.abs(logits[i]).max() + 2 * np.abs(near[0][i] - logits[i]).max()
                assert len(set(found[i])) == BEST
                assert np.all(np.abs(logits[i][found[i]] - scores[i]) < room)
                assert np.all(np.abs(best - scores[i]) < room)
                close(vectors[i], want[i], near[1][i])
        step = tokens[at : at + n].copy()
        step[right:] = rng.integers(0, VOCAB, n - right)
        feed(model, step, at)
        at += right
    model.close()


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_answers_stay_the_same(pair, temperature):
    _, _, model = pair(kv_gb=None)  # so that the KV cache has to grow
    rng = np.random.default_rng(3)
    start = rng.integers(0, VOCAB, 70).tolist()
    prompts = [start[:9], start, start + [7, 8, 9], start[:65] + rng.integers(0, 9, 90).tolist()]

    def run(guesser):
        scheduler = Scheduler(model, guesser=guesser)
        out = []
        for together in (False, True):
            requests = [Request(p, 80, temperature=temperature, seed=7) for p in prompts]
            for r in requests:
                scheduler.add(r)
                while scheduler.busy and not together:
                    scheduler.step()
            while scheduler.busy:
                scheduler.step()
            out += [r.output for r in requests]
        return out, scheduler

    guesser = Guesser(Trained(model))
    guesser.repeats.guess = lambda *_: []
    got, scheduler = run(guesser)
    assert scheduler.guessed > 100
    assert got == run(None)[0]
    model.close()


def test_noise_is_that_of_the_large_model(pair):
    """The token that the kernel samples must be the best one here too."""
    _, _, model = pair()
    seeds = range(1000, 1008)
    states = [(0, -1, 0, 0)]
    slot = model.submit([3], [0], [0], table(model, 0), [0] * 8, [1.5] * 8, seeds, states=states)
    out, _ = model.wait(slot, 8)
    logits = model.logits(slot, 0)
    for seed, token in zip(seeds, out):
        assert (logits / 1.5 + noise(seed, np.arange(VOCAB))).argmax() == token
    model.close()


def test_bad_guesses_are_refused(pair):
    _, _, model = pair()
    feed(model, [1, 2, 3], 0)
    blocks = table(model, 3, 1)[0]
    for wrong in [(VOCAB, 3, 4, 1), (1, 254, 4, 1), (1, -1, 4, 1), (1, 3, 9, 1), (1, 3, 4, 4)]:
        token, at, size, count = wrong
        with pytest.raises(EngineError):
            model.guess(token, at, blocks, size, count)
    with pytest.raises(EngineError):
        model.guess(1, 3, np.full_like(blocks, 10**6), 4, 1)
    model.close()


def test_a_guesser_for_another_model_is_refused(tmp_path):
    Hybrid(tmp_path, "BF16", layers=4)
    for name, value in {"hidden_size": 64, "is_causal": True, "vocab_size": 512}.items():
        Small(tmp_path / name, **{name: value})
        with pytest.raises(EngineError, match="guesser"):
            Model(tmp_path, guesser=tmp_path / name, max_context=256, kv_gb=0.05)


def test_halves_round_to_even():
    """Weights exactly between two of the 16 levels must not depend on how a GPU divides."""
    source = (Path(ulmium.__file__).parent / "kernels.metal").read_text()
    kernel = source[source.index("kernel void quantize(") :]
    kernel = kernel[: kernel.index("\n}\n") + 3]
    start = """
        using namespace metal;
        #define T bfloat
        #define BITS 4
        #define GROUP 64
        constant int IN [[function_constant(0)]];
        constant int OUT [[function_constant(1)]];
    """
    gpu = Gpu()
    if not gpu.has_accelerators:
        pytest.skip("Gpu.compile needs neural accelerators")
    pipeline = gpu.pipeline(gpu.compile(start + kernel), "quantize", 64, 128)
    # Every group has a scale that bfloat holds exactly, and all levels and halves of it.
    scale = (np.arange(3, 18, 2) * 2.0 ** np.arange(-14, 2)[:, None]).reshape(-1, 1)
    half_steps = np.resize(np.r_[0:31], 64)
    raw = bfloat((half_steps / 2 - 8) * scale)
    assert np.array_equal(from_bfloat(raw), (half_steps / 2 - 8) * scale)
    rows, sizes = len(raw), (len(raw) * 32, len(raw) * 2, len(raw) * 2)
    made = [gpu.memory(size) for size in sizes]
    program = Program()
    program.add(pipeline, [gpu.put(raw), *made], [], (1, rows), 1)
    gpu.run(program)
    assert np.array_equal(from_bfloat(made[1].array(np.uint16)), scale[:, 0])
    assert np.array_equal(from_bfloat(made[2].array(np.uint16)), -8 * scale[:, 0])
    packed = made[0].array(np.uint8, rows, 32)
    levels = np.stack([packed & 15, packed >> 4], -1).reshape(rows, 64)
    assert np.array_equal(levels, np.tile(np.rint(half_steps / 2), (rows, 1)))
