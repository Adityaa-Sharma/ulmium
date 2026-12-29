import base64
import json
from types import SimpleNamespace

import numpy as np
import pytest
from starlette.testclient import TestClient
from tokenizers import Tokenizer, decoders, models

from test_scheduler import DIM, FakeModel, expected, expected_vector
from ulmium.scheduler import Scheduler
from ulmium.server import create_app
from ulmium.text import Detokenizer, StopStrings, Text


class FakeText:
    stop_ids = frozenset()

    def __init__(self):
        vocab = {f"<{i}>": i for i in range(1000)}
        tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<0>"))
        tokenizer.decoder = decoders.Fuse()
        self.tokenizer = tokenizer.compile()
        self.marks, self.channels = {}, None
        self.thinking_marks, self.thought = None, []
        self.call_marks, self.calls = {}, None

    def encode(self, text):
        return [ord(c) for c in text]

    def encode_chat(self, messages, **kwargs):
        return self.encode(messages[-1]["content"])


@pytest.fixture
def client():
    app = create_app(Scheduler(FakeModel()), FakeText(), "fake")
    yield TestClient(app)
    app.state.worker.stop()


def words(tokens):
    return "".join(f"<{t}>" for t in tokens)


def test_completion(client):
    r = client.post("/v1/completions", json={"prompt": "hi", "max_tokens": 5}).json()
    assert r["choices"][0]["text"] == words(expected([104, 105], 5))
    assert r["choices"][0]["finish_reason"] == "length"
    assert r["usage"]["completion_tokens"] == 5


def test_chat_stream(client):
    body = {
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 5,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    lines = client.post("/v1/chat/completions", json=body).text.strip().split("\n\n")
    assert lines[-1] == "data: [DONE]"
    events = [json.loads(line[6:]) for line in lines[:-1]]
    text = "".join(e["choices"][0]["delta"]["content"] for e in events[:-1])
    assert text == words(expected([104, 105], 5))
    assert events[0]["choices"][0]["delta"]["role"] == "assistant"
    assert events[-2]["choices"][0]["finish_reason"] == "length"
    assert events[-1]["usage"]["completion_tokens"] == 5


def test_stop_string(client):
    want = expected([104, 105], 20)
    body = {"prompt": "hi", "max_tokens": 20, "stop": f"<{want[3]}>"}
    r = client.post("/v1/completions", json=body).json()
    assert r["choices"][0] == {
        "index": 0,
        "finish_reason": "stop",
        "logprobs": None,
        "text": words(want[: want.index(want[3])]),
    }


@pytest.mark.parametrize(
    "body",
    [
        {"prompt": ""},
        {"prompt": "x" * 100},
        {"prompt": [5000]},
        {"prompt": [-1]},
        {"prompt": "hi", "temperature": "hot"},
        {"prompt": "hi", "max_tokens": 0},
        {"prompt": "hi", "n": 2},
        [],
    ],
)
def test_bad_requests(client, body):
    r = client.post("/v1/completions", json=body)
    assert r.status_code == 400 and r.json()["error"]["message"]


@pytest.mark.parametrize(
    "value, prompts",
    [
        ("hi", [[104, 105]]),
        (["hi", "a"], [[104, 105], [97]]),
        ([5, 6, 7], [[5, 6, 7]]),
        ([[5, 6], [7]], [[5, 6], [7]]),
        ([f"text {i}" for i in range(200)], [[ord(c) for c in f"text {i}"] for i in range(200)]),
    ],
)
def test_embeddings(client, value, prompts):
    r = client.post("/v1/embeddings", json={"input": value, "model": "x"}).json()
    assert r["object"] == "list" and r["model"] == "fake"
    assert [d["index"] for d in r["data"]] == list(range(len(prompts)))
    for item, prompt in zip(r["data"], prompts):
        np.testing.assert_allclose(item["embedding"], expected_vector(prompt), rtol=1e-6)
    count = sum(map(len, prompts))
    assert r["usage"] == {"prompt_tokens": count, "total_tokens": count}


def test_embedding_formats(client):
    body = {"input": "hi", "encoding_format": "base64", "dimensions": 3}
    r = client.post("/v1/embeddings", json=body).json()
    vector = np.frombuffer(base64.b64decode(r["data"][0]["embedding"]), "<f4")
    np.testing.assert_allclose(vector, expected_vector([104, 105], 3), rtol=1e-6)


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"input": ""},
        {"input": []},
        {"input": ["hi", ""]},
        {"input": ["hi", 5]},
        {"input": [[]]},
        {"input": [5000]},
        {"input": ["hi", "x" * 100]},
        {"input": "hi", "encoding_format": "int8"},
        {"input": "hi", "dimensions": 0},
        {"input": "hi", "dimensions": DIM + 1},
        [],
    ],
)
def test_bad_embedding_requests(client, body):
    r = client.post("/v1/embeddings", json=body)
    assert r.status_code == 400 and r.json()["error"]["message"]
    # One bad text must not leave the server stuck.
    assert client.post("/v1/embeddings", json={"input": "hi"}).status_code == 200


def test_stop_strings_across_pieces():
    s = StopStrings(["END"])
    assert s.add("abcE") == "abc"
    assert s.add("N") == ""
    assert s.add("X") == "ENX"
    assert s.add("yEND more") == "y"
    assert s.hit and s.add("z") == ""


def test_detokenizer_holds_back_partial_characters():
    pieces = {(1,): "\ufffd", (1, 2): "é", (1, 2, 3): "é!"}

    tokenizer = SimpleNamespace(decode=lambda ids: pieces.get(tuple(ids), ""))
    d = Detokenizer(
        SimpleNamespace(tokenizer=tokenizer, marks={}, channels=None, thought=[], call_marks={})
    )
    assert d.add([1]) == ""
    assert d.add([2]) == "é"


def test_marks_of_thinking_stay_in_the_text():
    """In Qwen4 they are special tokens, which decoding leaves out."""

    words = {1: "Hm", 2: ".", 3: "Yes"}
    tokenizer = SimpleNamespace(decode=lambda ids: "".join(words[i] for i in ids))
    text = SimpleNamespace(
        tokenizer=tokenizer, marks={9: "</think>"}, channels=None, thought=[], call_marks={}
    )
    d = Detokenizer(text)
    assert [d.add([1]), d.add([2, 9, 3]), d.add([2], True)] == ["Hm", ".</think>Yes", "."]
    assert Detokenizer(text).add([9, 9], True) == "</think></think>"


def test_channels_of_gpt_oss():
    """Its thinking comes out between the marks of other models, in pieces of any size."""
    words = ["analysis", "Hm", ".", "assistant", "final", "Yes", "commentary", " json", "{}"]
    tokenizer = SimpleNamespace(decode=lambda ids: "".join(words[i] for i in ids))
    text = SimpleNamespace(
        tokenizer=tokenizer, marks={}, channels=[90, 91, 92, 93], thought=[], call_marks={}
    )
    tokens = [91, 0, 92, 1, 2, 93, 90, 3, 91, 4, 92, 5, 2]
    for size in (1, 2, 5, 13):
        d = Detokenizer(text)
        pieces = [d.add(tokens[i : i + size], i + size >= 13) for i in range(0, 13, size)]
        assert "".join(pieces) == "<think>Hm.</think>\n\nYes."
    assert Detokenizer(text).add([91, 6, 7, 92, 8], True) == "{}"
    assert Detokenizer(text).add([91, 0, 92, 1], True) == "<think>Hm"  # cut off

    old = {"role": "assistant", "content": "<think>Hm.</think>\n\nYes."}
    assert Text._without_thinking(old) == {"role": "assistant", "content": "Yes."}
    user = {"role": "user", "content": "<think>a</think>b"}
    assert Text._without_thinking(user) == user
