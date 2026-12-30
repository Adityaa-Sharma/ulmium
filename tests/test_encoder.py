"""Compares encoders with a plain NumPy implementation on tiny random models."""

import json
import math
import sys

import numpy as np
import pytest
from starlette.testclient import TestClient

from ulmium.encoder import Batches, Encoder, is_encoder
from ulmium.engine import EngineError
from ulmium.llm import LLM
from ulmium.scheduler import Request
from ulmium.server import create_app

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="needs Metal")

VOCAB, DIM, HIDDEN, LAYERS, POSITIONS = 300, 128, 192, 5, 700
WINDOW = 40  # of Gemma, half of it on each side
LENGTHS = [3, 1, 16, 17, 130, 31, 32, 33, 64, 2]
erf = np.vectorize(math.erf, otypes=[np.float64])
STORED = {"F32": np.float32, "F16": np.float16}


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def softmax(x):
    x = np.exp(x - x.max(-1, keepdims=True))
    return x / x.sum(-1, keepdims=True)


def save(path, tensors):
    """tensors has (type, array) by name."""
    header, data = {}, b""
    for name, (kind, a) in tensors.items():
        end = len(data) + a.nbytes
        header[name] = {"dtype": kind, "shape": a.shape, "data_offsets": [len(data), end]}
        data += a.tobytes()
    text = json.dumps(header).encode()
    path.write_bytes(len(text).to_bytes(8, "little") + text + data)


class Checkpoint:
    """Writes a random checkpoint, and keeps its weights as float32."""

    def __init__(self, path, model="bert", kind="F32", bits=0, prefix="", pooling="mean", rank=0):
        self.path, self.kind, self.bits, self.prefix = path, kind, bits, prefix
        self.model, self.pooling, self.rank = model, pooling, rank
        self.gemma, self.bert = model == "gemma3_text", model == "bert"
        self.rng = np.random.default_rng(1)
        self.raw, self.w = {}, {}
        self.heads, self.width = {"bert": (4, 32), "gemma3_text": (3, 64)}.get(model, (2, 64))
        self.first = 0 if self.bert or self.gemma else 2  # position
        if self.gemma:
            self.make_gemma()
        else:
            self.make_bert()
        if rank:
            for name, outputs in zip(self.head_names(), (DIM, rank)):
                self.matrix(name, outputs, DIM, bias=True)
        path.mkdir(exist_ok=True)
        self.write()

    def head_names(self):
        if self.bert:
            return self.prefix + "pooler.dense", "classifier"
        return "classifier.dense", "classifier.out_proj"

    def write(self):
        (self.path / "config.json").write_text(json.dumps(self.cfg))
        save(self.path / "model.safetensors", self.raw)
        modules = [("Transformer", ""), ("Pooling", "1_Pooling"), ("Normalize", "2_Normalize")]
        self.modules([(f"sentence_transformers.models.{kind}", at) for kind, at in modules])
        folder = self.path / "1_Pooling"
        folder.mkdir(exist_ok=True)
        names = {"mean": "mean_tokens", "cls": "cls_token", "lasttoken": "lasttoken"}
        own = {f"pooling_mode_{names[p]}": p == self.pooling for p in names}
        (folder / "config.json").write_text(json.dumps(own))

    def modules(self, modules):
        text = json.dumps([{"type": kind, "path": at} for kind, at in modules])
        (self.path / "modules.json").write_text(text)

    def make_bert(self):
        bert = self.bert
        self.cfg = {
            "model_type": self.model,
            "architectures": ["XForSequenceClassification" if self.rank else "XModel"],
            "vocab_size": VOCAB,
            "hidden_size": DIM,
            "intermediate_size": HIDDEN,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": self.heads,
            "max_position_embeddings": POSITIONS + self.first,
            "type_vocab_size": 2 if bert else 1,
            "pad_token_id": 0 if bert else 1,
            "layer_norm_eps": 1e-12 if bert else 1e-5,
            "hidden_act": "gelu",
            "id2label": {str(i): f"LABEL_{i}" for i in range(self.rank or 2)},
        }
        p = self.prefix
        self.tensor(p + "embeddings.word_embeddings.weight", (VOCAB, DIM))
        self.tensor(p + "embeddings.position_embeddings.weight", (POSITIONS + self.first, DIM))
        self.tensor(p + "embeddings.token_type_embeddings.weight", (2 if bert else 1, DIM))
        self.norm_weights(p + "embeddings.LayerNorm")
        for i in range(LAYERS):
            at = f"{p}encoder.layer.{i}."
            for x in ("query", "key", "value"):
                self.matrix(f"{at}attention.self.{x}", DIM, DIM, bias=True)
            self.matrix(at + "attention.output.dense", DIM, DIM, bias=True)
            self.norm_weights(at + "attention.output.LayerNorm")
            self.matrix(at + "intermediate.dense", HIDDEN, DIM, bias=True)
            self.matrix(at + "output.dense", DIM, HIDDEN, bias=True)
            self.norm_weights(at + "output.LayerNorm")

    def make_gemma(self):
        self.cfg = {
            "model_type": self.model,
            "architectures": ["Gemma3TextModel"],
            "use_bidirectional_attention": True,
            "vocab_size": VOCAB,
            "hidden_size": DIM,
            "intermediate_size": HIDDEN,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": self.heads,
            "num_key_value_heads": 1,
            "head_dim": self.width,
            "max_position_embeddings": POSITIONS,
            "rms_norm_eps": 1e-6,
            "query_pre_attn_scalar": 50,
            "sliding_window": WINDOW,
            "layer_types": ["sliding_attention", "full_attention"] * 2 + ["sliding_attention"],
            "rope_theta": 1000000.0,
            "rope_local_base_freq": 10000.0,
            "hidden_activation": "gelu_pytorch_tanh",
        }
        p = self.prefix
        self.matrix(p + "embed_tokens", VOCAB, DIM)
        self.tensor(p + "norm.weight", (DIM,), 0.3)
        size = self.heads * self.width
        for i in range(LAYERS):
            at = f"{p}layers.{i}."
            self.matrix(at + "self_attn.q_proj", size, DIM)
            self.matrix(at + "self_attn.k_proj", self.width, DIM)
            self.matrix(at + "self_attn.v_proj", self.width, DIM)
            self.matrix(at + "self_attn.o_proj", DIM, size)
            self.matrix(at + "mlp.gate_proj", HIDDEN, DIM)
            self.matrix(at + "mlp.up_proj", HIDDEN, DIM)
            self.matrix(at + "mlp.down_proj", DIM, HIDDEN)
            for x in ("self_attn.q_norm", "self_attn.k_norm"):
                self.tensor(f"{at}{x}.weight", (self.width,), 0.3)
            for x in ("input", "post_attention", "pre_feedforward", "post_feedforward"):
                self.tensor(f"{at}{x}_layernorm.weight", (DIM,), 0.3)

    def tensor(self, name, shape, spread=1.0, middle=0.0):
        a = self.rng.normal(middle, spread, shape).astype(STORED[self.kind])
        self.raw[name] = self.kind, a
        self.w[name] = a.astype(np.float32)

    def norm_weights(self, name):
        self.tensor(name + ".weight", (DIM,), 0.2, 1.0)
        self.tensor(name + ".bias", (DIM,), 0.2)

    def matrix(self, name, outputs, inputs, bias=False):
        if bias:
            self.tensor(name + ".bias", (outputs,), 0.3)
        if not self.bits:
            self.tensor(name + ".weight", (outputs, inputs), 1.5 / math.sqrt(inputs))
            return
        q = self.rng.integers(0, 2**self.bits, (outputs, inputs), np.uint8)
        spread = 2.5 / math.sqrt(inputs) * self.rng.uniform(0.5, 1.5, (outputs, inputs // 64))
        scales = (2 * spread / 2**self.bits).astype(np.float16)
        biases = (-spread).astype(np.float16)
        packed = q if self.bits == 8 else q[:, ::2] | q[:, 1::2] << 4
        self.raw[name + ".weight"] = "U32", packed.copy().view(np.uint32)
        self.raw[name + ".scales"] = "F16", scales
        self.raw[name + ".biases"] = "F16", biases
        scales, biases = (np.repeat(a.astype(np.float32), 64, 1) for a in (scales, biases))
        self.w[name + ".weight"] = scales * q + biases

    # ------------------------------------------------------------ the same in NumPy

    def linear(self, x, name):
        return x @ self.w[name + ".weight"].T + self.w.get(name + ".bias", 0)

    def layer_norm(self, x, name):
        x = x - x.mean(-1, keepdims=True)
        x = x / np.sqrt((x**2).mean(-1, keepdims=True) + self.cfg["layer_norm_eps"])
        return x * self.w[name + ".weight"] + self.w[name + ".bias"]

    def rms(self, x, name):
        x = x / np.sqrt((x**2).mean(-1, keepdims=True) + 1e-6)
        return x * (1 + self.w[name + ".weight"])

    def split(self, x):
        return x.reshape(len(x), -1, self.width).swapaxes(0, 1)

    def hidden(self, ids, types=None):
        return self.gemma_hidden(ids) if self.gemma else self.bert_hidden(ids, types)

    def bert_hidden(self, ids, types):
        p = self.prefix
        x = self.w[p + "embeddings.word_embeddings.weight"][ids]
        x = x + self.w[p + "embeddings.position_embeddings.weight"][self.first :][: len(ids)]
        types = np.zeros(len(ids), int) if types is None or not self.bert else types
        x = x + self.w[p + "embeddings.token_type_embeddings.weight"][types]
        x = self.layer_norm(x, p + "embeddings.LayerNorm")
        for i in range(LAYERS):
            at = f"{p}encoder.layer.{i}."
            q, k, v = (
                self.split(self.linear(x, f"{at}attention.self.{n}"))
                for n in ("query", "key", "value")
            )
            y = softmax(q @ k.swapaxes(1, 2) / math.sqrt(self.width)) @ v
            y = self.linear(y.swapaxes(0, 1).reshape(len(x), -1), at + "attention.output.dense")
            x = self.layer_norm(x + y, at + "attention.output.LayerNorm")
            y = self.linear(x, at + "intermediate.dense")
            y = self.linear(y * (1 + erf(y / math.sqrt(2))) / 2, at + "output.dense")
            x = self.layer_norm(x + y, at + "output.LayerNorm")
        return x

    def turn(self, x, kind):
        base = 1e6 if kind == "full_attention" else 1e4
        speeds = base ** (-np.arange(0, self.width, 2) / self.width)
        angles = np.arange(x.shape[1])[:, None] * speeds
        a, b = np.split(x, 2, -1)
        sine, cosine = np.sin(angles), np.cos(angles)
        return np.concatenate([a * cosine - b * sine, a * sine + b * cosine], -1)

    def gemma_hidden(self, ids):
        p = self.prefix
        x = self.w[p + "embed_tokens.weight"][ids] * math.sqrt(DIM)
        far = np.abs(np.subtract.outer(np.arange(len(ids)), np.arange(len(ids))))
        for i, kind in enumerate(self.cfg["layer_types"]):
            at = f"{p}layers.{i}."
            y = self.rms(x, at + "input_layernorm")
            q, k, v = (self.split(self.linear(y, f"{at}self_attn.{n}_proj")) for n in "qkv")
            q = self.turn(self.rms(q, at + "self_attn.q_norm"), kind)
            k = self.turn(self.rms(k, at + "self_attn.k_norm"), kind)
            scores = q @ k.swapaxes(1, 2) / math.sqrt(50)
            if kind == "sliding_attention":
                scores = np.where(far <= WINDOW // 2, scores, -np.inf)
            y = (softmax(scores) @ v).swapaxes(0, 1).reshape(len(x), -1)
            y = self.linear(y, at + "self_attn.o_proj")
            x = x + self.rms(y, at + "post_attention_layernorm")
            y = self.rms(x, at + "pre_feedforward_layernorm")
            gate = self.linear(y, at + "mlp.gate_proj")
            gate = gate * (1 + np.tanh(math.sqrt(2 / math.pi) * (gate + 0.044715 * gate**3))) / 2
            y = self.linear(gate * self.linear(y, at + "mlp.up_proj"), at + "mlp.down_proj")
            x = x + self.rms(y, at + "post_feedforward_layernorm")
        return self.rms(x, p + "norm")

    def result(self, ids, types=None):
        x = self.hidden(ids, types)
        if self.rank:
            first, second = self.head_names()
            return sigmoid(self.linear(np.tanh(self.linear(x[0], first)), second))
        x = {"mean": x.mean(0), "cls": x[0], "lasttoken": x[-1]}[self.pooling]
        return x / np.linalg.norm(x)


def texts(lengths, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, VOCAB, n).tolist() for n in lengths]


def embed(model, prompts, size=None):
    batches = Batches(model)
    requests = [Request(p, embed=size or model.config.dim) for p in prompts]
    for r in requests:
        batches.add(r)
    while batches.busy:
        batches.step()
    return np.array([r.vector for r in requests])


CASES = {
    "bert": {},
    "bert-cls-f16": {"pooling": "cls", "kind": "F16", "prefix": "bert."},
    "roberta": {"model": "roberta", "prefix": "roberta."},
    "xlm-roberta-last": {"model": "xlm-roberta", "pooling": "lasttoken"},
    "gemma": {"model": "gemma3_text", "prefix": "model."},
    "gemma-4-bits": {"model": "gemma3_text", "bits": 4},
    "gemma-8-bits": {"model": "gemma3_text", "bits": 8, "prefix": "model."},
}


@pytest.fixture(params=[True, False], ids=["tensor", "older"])
def tensor(request):
    return request.param


@pytest.mark.parametrize("case", CASES)
def test_embeddings(tmp_path, case, tensor):
    checkpoint = Checkpoint(tmp_path, **CASES[case])
    model = Encoder(tmp_path, tensor=tensor)
    prompts = texts(LENGTHS)
    got = embed(model, prompts)
    want = np.array([checkpoint.result(p) for p in prompts])
    assert np.abs(got - want).max() < 1e-3
    assert (got * want).sum(1).min() > 0.99999
    # Later steps leave nothing behind, and neighbors make no difference.
    again = embed(model, prompts[3:5])
    assert np.abs(again - got[3:5]).max() < 1e-5


@pytest.mark.parametrize("name", ["bert", "gemma"])
def test_longest(tmp_path, name, tensor):
    checkpoint = Checkpoint(tmp_path, **CASES[name])
    model = Encoder(tmp_path, tensor=tensor)
    assert model.max_context == POSITIONS
    prompts = texts([5, POSITIONS, 9])
    want = [checkpoint.result(p) for p in prompts]
    assert (embed(model, prompts) * want).sum(1).min() > 0.99999
    with pytest.raises(ValueError, match=f"{POSITIONS + 1} tokens, the limit is {POSITIONS}"):
        embed(model, texts([POSITIONS + 1]))


@pytest.mark.parametrize("name", ["bert", "xlm-roberta"])
def test_scores(tmp_path, name, tensor):
    checkpoint = Checkpoint(tmp_path, name, rank=1, prefix=name.split("-")[-1] + ".")
    model = Encoder(tmp_path, tensor=tensor)
    prompts = texts([12, 40, 7])
    types = [[0] * 5 + [1] * (len(p) - 5) for p in prompts]
    batches = Batches(model)
    requests = [Request(p, rank=True, types=t) for p, t in zip(prompts, types)]
    for r in requests:
        batches.add(r)
    assert len(batches.step()) == 3 and not batches.busy
    want = [checkpoint.result(p, t)[0] for p, t in zip(prompts, types)]
    assert np.abs(np.array([r.score for r in requests]) - want).max() < 1e-3
    for wrong in (Request([1]), Request([1], embed=DIM)):
        with pytest.raises(ValueError, match="only ranks documents"):
            batches.add(wrong)


def test_scores_without_sigmoid(tmp_path):
    checkpoint = Checkpoint(tmp_path, rank=1)
    prompt = texts([9])[0]
    score = Encoder(tmp_path).encode([(prompt, None)])[0, 0]
    name = "torch.nn.modules.linear.Identity"
    checkpoint.cfg["sentence_transformers"] = {"activation_fn": name}
    checkpoint.write()
    raw = Encoder(tmp_path).encode([(prompt, None)])[0, 0]
    assert abs(sigmoid(raw) - score) < 1e-6 and abs(raw - score) > 1e-3


def test_steps(tmp_path):
    """Texts are packed into steps, and a text that is longer than a step runs alone."""
    Checkpoint(tmp_path)
    model = Encoder(tmp_path)
    batches = Batches(model, max_tokens=100)
    requests = [Request(p, embed=DIM) for p in texts([60, 40, 30, 300, 5])]
    for r in requests:
        batches.add(r)
    batches.cancel(requests[2])
    assert requests[2].finish_reason == "cancelled"
    assert [len(batches.step()) for _ in range(3)] == [2, 1, 1]
    assert not batches.busy and batches.step() == []
    assert batches.gpu_seconds > 0


def test_dimensions(tmp_path):
    Checkpoint(tmp_path)
    model = Encoder(tmp_path)
    prompts = texts([8, 20])
    long, short = embed(model, prompts), embed(model, prompts, 32)
    long = long[:, :32] / np.linalg.norm(long[:, :32], axis=1, keepdims=True)
    assert np.abs(long - short).max() < 1e-6
    for request, message in [
        (Request([1], embed=DIM + 1), "dimensions must be"),
        (Request([], embed=DIM), "empty"),
        (Request([1]), "only makes embeddings"),
        (Request([1], rank=True), "cannot rank"),
    ]:
        with pytest.raises(ValueError, match=message):
            Batches(model).add(request)


def test_dense(tmp_path):
    """Matrices after the pooling, in folders of their own."""
    checkpoint = Checkpoint(tmp_path)
    rng = np.random.default_rng(2)
    prompts = texts([8, 20])
    x = np.array([checkpoint.hidden(p).mean(0) for p in prompts])
    names = [("Transformer", ""), ("Pooling", "1_Pooling")]
    for i, (size, own) in enumerate([(256, {"bias": False}), (64, {})]):
        folder = tmp_path / f"{i + 2}_Dense"
        folder.mkdir()
        weight = rng.normal(0, 0.1, (size, x.shape[1])).astype(np.float32)
        bias = rng.normal(0, 0.1, size).astype(np.float32)
        tensors = {"linear.weight": ("F32", weight)}
        if i == 0:
            own["activation_function"] = "torch.nn.modules.linear.Identity"
            x = x @ weight.T
        else:  # the defaults are a bias and tanh
            tensors["linear.bias"] = "F32", bias
            x = np.tanh(x @ weight.T + bias)
        save(folder / "model.safetensors", tensors)
        (folder / "config.json").write_text(json.dumps(own))
        names.append(("Dense", folder.name))
    checkpoint.modules(names)
    model = Encoder(tmp_path)
    assert model.config.dim == 64 and not model.normalize
    assert np.abs(embed(model, prompts) - x).max() < 1e-2  # weights are rounded to 16 bits


def test_unknown(tmp_path):
    """What is not supported gives an error, not wrong vectors."""
    checkpoint = Checkpoint(tmp_path)
    known = dict(checkpoint.cfg)
    for change, message in [
        ({"hidden_act": "relu"}, "activation function"),
        ({"position_embedding_type": "relative_key"}, "position_embedding_type"),
        ({"is_decoder": True}, "is_decoder"),
        ({"num_attention_heads": 8}, "size of heads"),
        ({"architectures": ["BertForSequenceClassification"]}, "2 classes"),
    ]:
        checkpoint.cfg = known | change
        checkpoint.write()
        with pytest.raises(EngineError, match=message):
            Encoder(tmp_path)
    checkpoint.cfg = known
    checkpoint.write()
    pooling = tmp_path / "1_Pooling" / "config.json"
    for own, message in [
        ({"pooling_mode_max_tokens": True}, "max pooling"),
        ({"pooling_mode_mean_tokens": True, "pooling_mode_cls_token": True}, "mean and cls"),
        ({"pooling_mode": "weightedmean"}, "weightedmean pooling"),
        ({}, "does not say how"),
    ]:
        pooling.write_text(json.dumps(own))
        with pytest.raises(EngineError, match=message):
            Encoder(tmp_path)
    pooling.write_text(json.dumps({"pooling_mode": "mean"}))
    assert Encoder(tmp_path).pooling == "mean"
    checkpoint.modules([("Transformer", ""), ("Pooling", "1_Pooling"), ("LSTM", "2_LSTM")])
    with pytest.raises(EngineError, match="module LSTM"):
        Encoder(tmp_path)


def test_limits(tmp_path):
    Checkpoint(tmp_path)
    assert Encoder(tmp_path, max_context=100).max_context == 100
    (tmp_path / "sentence_bert_config.json").write_text(json.dumps({"max_seq_length": 256}))
    assert Encoder(tmp_path).max_context == 256
    assert Encoder(tmp_path, max_context=9999).max_context == 256


def test_is_encoder():
    assert is_encoder({"model_type": "bert"})
    assert is_encoder({"model_type": "gemma3_text", "use_bidirectional_attention": True})
    assert not is_encoder({"model_type": "gemma3_text"})
    assert not is_encoder({"model_type": "qwen3"})


START, END = VOCAB - 2, VOCAB - 1


def add_tokenizer(path):
    """Words are w0 to w297. Like that of all-MiniLM-L6-v2, it asks to cut and fill up texts."""
    vocab = {f"w{i}": i for i in range(START)} | {"[CLS]": START, "[SEP]": END}

    def special(name, kind=0):
        return {"SpecialToken": {"id": name, "type_id": kind}}

    first, second = ({"Sequence": {"id": x, "type_id": i}} for i, x in enumerate("AB"))
    single = [special("[CLS]"), first, special("[SEP]")]
    tokenizer = {
        "version": "1.0",
        "truncation": {
            "direction": "Right",
            "max_length": 8,
            "strategy": "LongestFirst",
            "stride": 0,
        },
        "padding": {
            "strategy": {"Fixed": 8},
            "direction": "Right",
            "pad_to_multiple_of": None,
            "pad_id": 0,
            "pad_type_id": 0,
            "pad_token": "w0",
        },
        "added_tokens": [],
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": single,
            "pair": [*single, second, special("[SEP]", 1)],
            "special_tokens": {
                name: {"id": name, "ids": [vocab[name]], "tokens": [name]}
                for name in ("[CLS]", "[SEP]")
            },
        },
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "w0"},
    }
    (path / "tokenizer.json").write_text(json.dumps(tokenizer))


def client_of(llm):
    return TestClient(create_app(llm.scheduler, llm.text, "tiny"))


def test_embedding_texts(tmp_path):
    checkpoint = Checkpoint(tmp_path)
    add_tokenizer(tmp_path)
    (tmp_path / "sentence_bert_config.json").write_text(json.dumps({"do_lower_case": True}))
    llm = LLM(str(tmp_path), max_seqs=4)  # options for generating make no difference
    words = " ".join(f"w{i}" for i in range(1, 21))
    want = [[START, 5, 6, END], [START, *range(1, 21), END]]
    want = np.array([checkpoint.result(ids) for ids in want])
    assert np.abs(llm.embed(["W5 w6", words]) - want).max() < 1e-3
    client = client_of(llm)
    try:
        r = client.post("/v1/embeddings", json={"input": ["w5 w6", words]}).json()
        assert np.abs(np.array([d["embedding"] for d in r["data"]]) - want).max() < 1e-3
        assert r["usage"]["prompt_tokens"] == 26
        for path, body, message in [
            ("chat/completions", {"messages": [{"role": "user", "content": "w1"}]}, "only makes"),
            ("completions", {"prompt": "w1"}, "only makes embeddings"),
            ("rerank", {"query": "w1", "documents": ["w2"]}, "cannot rank"),
            ("embeddings", {"input": "w1 " * POSITIONS}, f"limit is {POSITIONS}"),
        ]:
            r = client.post("/v1/" + path, json=body)
            assert r.status_code == 400 and message in r.json()["error"]["message"]
    finally:
        client.app.state.worker.stop()
    for call in (lambda: llm.generate(["w1"]), lambda: llm.rerank("w1", ["w2"])):
        with pytest.raises(ValueError, match="only makes|cannot rank"):
            call()
    with pytest.raises(ValueError, match="language models"):
        llm.hidden_states("w1")
    with pytest.raises(EngineError, match="cannot rank"):
        LLM(str(tmp_path), rerank=True)
    with pytest.raises(EngineError, match="draft"):
        LLM(str(tmp_path), draft=str(tmp_path))


def test_reranking_texts(tmp_path):
    checkpoint = Checkpoint(tmp_path, rank=1, prefix="bert.")
    add_tokenizer(tmp_path)
    llm = LLM(str(tmp_path))
    documents = ["w3", "w4 w5 w6 w7 w8 w9 w10", ""]
    pairs = [[3], [4, 5, 6, 7, 8, 9, 10], []]
    want = [
        checkpoint.result([START, 1, 2, END, *d, END], [0] * 4 + [1] * (len(d) + 1))[0]
        for d in pairs
    ]
    assert np.abs(llm.rerank("w1 w2", documents) - want).max() < 1e-3
    with pytest.raises(ValueError, match="does not take an instruction"):
        llm.rerank("w1", ["w2"], instruction="Be kind")
    with pytest.raises(ValueError, match="only ranks"):
        llm.embed(["w1"])
    client = client_of(llm)
    try:
        body = {"query": "w1 w2", "documents": documents}
        r = client.post("/v1/rerank", json=body).json()
        got = {d["index"]: d["relevance_score"] for d in r["results"]}
        assert list(got) == np.argsort(want)[::-1].tolist()
        assert np.abs(np.array([got[i] for i in range(3)]) - want).max() < 1e-3
        assert r["usage"]["prompt_tokens"] == 5 * 3 + 8
        r = client.post("/v1/rerank", json=body | {"instruction": "Be kind"})
        assert r.status_code == 400 and "instruction" in r.json()["error"]["message"]
    finally:
        client.app.state.worker.stop()
