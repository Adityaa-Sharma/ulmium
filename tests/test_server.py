import json

import pytest
from starlette.testclient import TestClient
from tokenizers import Tokenizer, decoders, models

from metal_vllm.scheduler import Scheduler
from metal_vllm.server import create_app
from metal_vllm.text import Detokenizer, StopStrings
from test_scheduler import FakeModel, expected


class FakeText:
    stop_ids = frozenset()

    def __init__(self):
        vocab = {f"<{i}>": i for i in range(1000)}
        tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<0>"))
        tokenizer.decoder = decoders.Fuse()
        self.tokenizer = tokenizer.compile()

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


def test_stop_strings_across_pieces():
    s = StopStrings(["END"])
    assert s.add("abcE") == "abc"
    assert s.add("N") == ""
    assert s.add("X") == "ENX"
    assert s.add("yEND more") == "y"
    assert s.hit and s.add("z") == ""


def test_detokenizer_holds_back_partial_characters():
    pieces = {(1,): "\ufffd", (1, 2): "é", (1, 2, 3): "é!"}

    class Tok:
        class tokenizer:
            @staticmethod
            def decode(ids):
                return pieces.get(tuple(ids), "")

    d = Detokenizer(Tok)
    assert d.add([1]) == ""
    assert d.add([2]) == "é"
