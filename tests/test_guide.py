"""Structured output on a fake model with random logits, so that it wants to write nonsense."""

import json
import random

import jsonschema
import numpy as np
import pytest
from starlette.testclient import TestClient

from test_scheduler import FakeModel, assert_no_leak, run
from ulmium.guess import Guesser, noise
from ulmium.guide import GuideError, Guides
from ulmium.scheduler import Request, Scheduler, sample_cpu
from ulmium.server import create_app
from ulmium.text import Text, Thinking

VOCAB = 1000  # with tokens at the end that stand for nothing, as many models have
SPECIAL = {
    "plain": ["<eos>"],
    "qwen": ["<eos>", "<think>", "</think>", "<tool_call>", "</tool_call>"],
    "gemma": ["<eos>", "<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", '<|"|>'],
    "mistral": ["<eos>", "[TOOL_CALLS]"],
    "mistral-args": ["<eos>", "[TOOL_CALLS]", "[ARGS]"],
    "gpt-oss": ["<eos>", "<|start|>", "<|channel|>", "<|message|>", "<|end|>", "<|return|>"]
    + ["<|constrain|>", "<|call|>"],
}
WORDS = [
    "thought",
    "assistant",
    "analysis",
    "final",
    "comment",
    "\n</parameter>\n",
    "ary",
    "name",
    "true",
    '{"',
    '":',
    '",',
    "\n\n",
    ' "',
]
SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "maxLength": 8},
        "age": {"type": "integer", "minimum": 0, "maximum": 150},
        "tags": {"type": "array", "items": {"enum": ["a", "b", "é"]}, "maxItems": 3},
        "more": {"anyOf": [{"type": "null"}, {"$ref": "#/$defs/more"}]},
    },
    "required": ["name", "age", "more"],
    "additionalProperties": False,
    "$defs": {
        "more": {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": False,
        }
    },
}


def byte_letters():
    """The letters that stand for the 256 bytes in the vocabulary of most models."""
    shown = {*range(33, 127), *range(161, 173), *range(174, 256)}
    hidden = [b for b in range(256) if b not in shown]
    return [chr(b if b in shown else 256 + hidden.index(b)) for b in range(256)]


@pytest.fixture(scope="module")
def texts(tmp_path_factory):
    def make(kind):
        path = tmp_path_factory.mktemp(kind)
        letters = byte_letters()
        vocab = {c: i for i, c in enumerate(letters)}
        merges = []
        for word in WORDS:
            word = "".join(letters[b] for b in word.encode())
            for i in range(1, len(word)):
                if word[: i + 1] not in vocab:
                    vocab[word[: i + 1]] = len(vocab)
                    merges.append([word[:i], word[i]])
        level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True}
        level["use_regex"] = False
        flags = dict.fromkeys(["single_word", "lstrip", "rstrip", "normalized"], False)
        tokenizer = {
            "version": "1.0",
            "added_tokens": [
                {"id": len(vocab) + i, "content": mark, "special": True, **flags}
                for i, mark in enumerate(SPECIAL[kind])
            ],
            "pre_tokenizer": level,
            "decoder": level,
            "model": {"type": "BPE", "vocab": vocab, "merges": merges},
        }
        (path / "tokenizer.json").write_text(json.dumps(tokenizer))
        # gpt-oss ends its calls with a token of its own.
        ends = ["<|return|>", "<|call|>"] if kind == "gpt-oss" else ["<eos>"]
        ends = [len(vocab) + SPECIAL[kind].index(mark) for mark in ends]
        (path / "generation_config.json").write_text(json.dumps({"eos_token_id": ends}))
        eos = "<|return|>" if kind == "gpt-oss" else "<eos>"
        template = "{{ messages[-1].content }}{{ tail or '' }}"
        config = {"eos_token": eos, "chat_template": template}
        (path / "tokenizer_config.json").write_text(json.dumps(config))
        return Text(path)

    made = {}
    return lambda kind: made.get(kind) or made.setdefault(kind, make(kind))


class Babbler(FakeModel):
    """Its logits are random, but depend on every token of the text."""

    def __init__(self, liked=(), **options):
        super().__init__(**{"blocks": 400, "max_blocks": 100, **options})
        self.liked = list(liked)  # tokens that it often wants
        self.rows = {}

    def wants(self, tokens):
        logits = np.random.default_rng([len(tokens), *tokens[-9:]]).normal(size=VOCAB)
        logits[self.liked] += 2
        return logits.astype(np.float32)

    def submit(self, *args, **more):
        self.rows[self.slot] = []
        self.rows.pop(self.slot - 4, None)
        return super().submit(*args, **more)

    def sample(self, tokens, temperature, seed):
        logits = self.wants(tokens)
        self.rows[self.slot].append(logits)
        if temperature > 0:
            logits = logits / temperature + noise(seed, np.arange(VOCAB))
        return int(logits.argmax())

    def logits(self, slot, row):
        return self.rows[slot][row].copy()


def alone(model, text, r, guide):
    """What a request should get, one token after the other."""
    tokens, output = list(r.prompt), []
    twin = Request(r.prompt, temperature=r.temperature, top_k=r.top_k, top_p=r.top_p, seed=r.seed)
    twin.guide = guide
    while len(output) < r.max_tokens:
        logits, seed = model.wants(tokens), twin.rng.getrandbits(32)
        if r.on_cpu:
            token = sample_cpu(logits, twin)
        else:
            if r.temperature > 0:
                logits = logits / r.temperature + noise(seed, np.arange(VOCAB))
            token = int(logits.argmax())
            # The mask can be stricter, as it splits words that must follow in the usual way.
            if not guide.allows(token):
                token = int(np.where(guide.mask(), logits, -np.inf).argmax())
        if token in text.stop_ids:
            return output, "stop"
        assert guide.allows(token)
        guide.take(token)
        output.append(token)
        tokens.append(token)
        if guide.done:
            return output, "stop"
    return output, "length"


class Sometimes:
    """Guesses what the model wants, whether or not that is allowed, and also nonsense."""

    ahead = 0

    def __init__(self, model, rng):
        self.model, self.rng = model, rng

    def guess(self, request, seeds, most):
        tokens = list(request.tokens)
        for _ in range(min(most, 4)):
            wild = self.rng.random() < 0.2
            wants = self.model.wants(tokens).argmax()
            tokens.append(self.rng.randrange(VOCAB) if wild else int(wants))
        return tokens[len(request.tokens) :]


@pytest.mark.parametrize("seed", range(24))
@pytest.mark.parametrize("kind", SPECIAL)
def test_answers_follow_the_schema(texts, kind, seed):
    """Next to requests without one, when they run out of memory, and with wrong guesses."""
    rng = random.Random(seed)
    text = texts(kind)
    guides = Guides(text, VOCAB)
    liked = [i for m in SPECIAL[kind] if (i := text.tokenizer.token_to_id(m)) not in text.stop_ids]
    liked += text.encode('"}],:0truefalsn{ ')
    options = {"max_tokens": rng.choice([8, 64]), "states": rng.choice([0, 12])}
    if rng.random() < 0.3:
        options |= {"blocks": 101}
    model = Babbler(liked, **options)
    guesser = Sometimes(model, rng) if rng.random() < 0.5 else None
    scheduler = Scheduler(model, rng.choice([1, 2] if options["states"] else [1, 2, 3]), guesser)
    requests = []
    for _ in range(rng.choice([1, 8])):
        prompt = [rng.randrange(256) for _ in range(rng.randint(1, 20))]
        how = {"temperature": rng.choice([0, 0.7, 1.5]), "seed": rng.randrange(100)}
        how |= rng.choice([{}, {}, {"top_k": 20}, {"top_p": 0.9}])
        r = Request(prompt, 200, stop_ids=text.stop_ids, **how)
        if rng.random() < 0.8:
            r.guide = guides.make(SCHEMA, prompt)
        requests.append(r)
    run(scheduler, requests)
    for r in requests:
        if not r.guide:
            continue
        assert (r.output, r.finish_reason) == alone(model, text, r, guides.make(SCHEMA, r.prompt))
        _, answer = Thinking().add(text.decode(r.output))
        if r.finish_reason == "stop":
            jsonschema.validate(json.loads(answer), SCHEMA)
    assert_no_leak(scheduler)


def test_most_answers_end(texts):
    """So that the test above checks something."""
    text = texts("plain")
    model = Babbler(text.encode('"}],:0truefalsn{ '))
    requests = [Request([i], 200, stop_ids=text.stop_ids) for i in range(8)]
    for r in requests:
        r.guide = Guides(text, VOCAB).make(SCHEMA, r.prompt)
    run(Scheduler(model), requests)
    assert sum(r.finish_reason == "stop" for r in requests) >= 6


def test_allowed_tokens_cost_no_steps(texts):
    """A model that writes the right thing by itself is as fast with a schema as without."""
    text = texts("plain")
    answer = text.encode('{"name": "Bo", "age": 7, "more": null}')

    class Good(Babbler):
        def wants(self, tokens):
            logits = np.zeros(VOCAB, np.float32)
            logits[answer[min(len(tokens) - 1, len(answer) - 1)]] = 1
            return logits

    sizes = []
    for schema in (None, SCHEMA):
        model = Good()
        r = Request([1], len(answer), stop_ids=text.stop_ids)
        r.guide = schema and Guides(text, VOCAB).make(schema, r.prompt)
        run(Scheduler(model), [r])
        assert r.output == answer
        sizes.append(len(model.sizes))
    assert sizes[1] <= sizes[0] + 1


def test_thinking_stays_free(texts):
    """The prompt may have begun or ended it. Afterwards only the answer can follow."""
    text = texts("qwen")
    guides = Guides(text, VOCAB)
    opened, closed = text.thinking_marks
    eos = next(iter(text.stop_ids))
    a, brace = text.encode("a{")

    guide = guides.make(SCHEMA, [a])
    assert guide.allows(opened) and guide.allows(brace)
    assert not guide.allows(a) and not guide.allows(eos) and not guide.allows(closed)
    guide.take(opened)
    assert guide.allows(a) and not guide.allows(eos)
    assert guide.count_allowed([a, a, closed, brace, a]) == 4
    assert guide.count_allowed([a, eos, a]) == 1
    guide.take(closed)
    assert guide.allows(brace) and not guide.allows(a) and not guide.allows(opened)

    begun = guides.make(SCHEMA, text.encode("a<think>\n"))
    assert begun.allows(a) and begun.allows(closed)
    ended = guides.make(SCHEMA, text.encode("<think>\n\n</think>\n\n"))
    assert not ended.allows(opened) and ended.allows(brace)


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "strange"},
        {"not": {"type": "string"}},
        {"$ref": "#/$defs/missing"},
        {"type": "array", "uniqueItems": True},
        {"type": "array", "uniqueItems": True, "x-guidance": {"lenient": True}},
        {"type": "string", "pattern": "(?=a)b"},
        [],
        False,
    ],
)
def test_schemas_that_it_cannot_follow(texts, schema):
    with pytest.raises(GuideError):
        Guides(texts("plain"), VOCAB).make(schema, [1])


def test_guesser_is_told_only_what_is_known(texts):
    """A guesser from the text itself works with a schema too."""
    text = texts("plain")
    model = Babbler(text.encode('"}],:0truefalsn{ '))
    outputs = []
    for guesser in (None, Guesser(None, 4)):
        r = Request([1, 2, 3], 200, stop_ids=text.stop_ids)
        r.guide = Guides(text, VOCAB).make(SCHEMA, r.prompt)
        run(Scheduler(model, guesser=guesser), [r])
        outputs.append(r.output)
    assert outputs[0] == outputs[1]


def test_thinking_is_split_off():
    whole = "<think>\nHm. \n A {\n</think>\n\n<think>more</think>\n\n{ }\n"
    for size in (1, 3, 100):
        # The marks are single tokens.
        pieces = [whole] if size == 100 else []
        rest = whole
        while rest and pieces[:1] != [whole]:
            mark = next((m for m in ("<think>", "</think>") if rest.startswith(m)), None)
            n = len(mark) if mark else min(size, (rest + "<").index("<"))
            pieces.append(rest[:n])
            rest = rest[n:]
        split = Thinking()
        parts = [split.add(p) for p in pieces]
        assert "".join(t for t, _ in parts) == "Hm. \n A {more"
        assert "".join(a for _, a in parts) == "{ }\n"
    assert Thinking(True).add("a</think>b") == ("a", "b")
    assert Thinking().add(' {"<think>": 1}') == ("", '{"<think>": 1}')


@pytest.fixture
def client(texts):
    text = texts("qwen")
    app = create_app(Scheduler(Babbler(text.encode('"}],:0truefalsn{ '))), text, "fake")
    with TestClient(app) as client:
        yield client
    app.state.worker.stop()


def ask(client, form, **more):
    body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 300, "temperature": 0}
    body |= {"response_format": form, **more}
    return client.post("/v1/chat/completions", json=body)


FORM = {"type": "json_schema", "json_schema": {"name": "person", "schema": SCHEMA}}


def test_response_format(client):
    choice = ask(client, FORM).json()["choices"][0]
    assert choice["finish_reason"] == "stop"
    jsonschema.validate(json.loads(choice["message"]["content"]), SCHEMA)
    assert "reasoning_content" not in choice["message"]

    lines = ask(client, FORM, stream=True).text.strip().split("\n\n")
    deltas = [json.loads(line[6:])["choices"][0]["delta"] for line in lines[:-1]]
    assert "".join(d.get("content", "") for d in deltas) == choice["message"]["content"]

    plain = ask(client, None).json()["choices"][0]
    assert ask(client, {"type": "text"}).json()["choices"][0] == plain
    # Some JSON object, which may not end by itself.
    content = ask(client, {"type": "json_object"}).json()["choices"][0]["message"]["content"]
    assert content.startswith("{")


def test_response_format_after_thinking(client):
    r = ask(client, FORM, chat_template_kwargs={"tail": "<think>"}, max_tokens=5).json()
    message = r["choices"][0]["message"]
    assert message["content"] == "" and message["reasoning_content"]
    r = ask(client, FORM, chat_template_kwargs={"tail": "<think></think>"}).json()
    message = r["choices"][0]["message"]
    jsonschema.validate(json.loads(message["content"]), SCHEMA)
    assert "reasoning_content" not in message


@pytest.mark.parametrize(
    "form",
    [
        "json",
        {},
        {"type": "xml"},
        {"type": "json_schema"},
        {"type": "json_schema", "json_schema": {"name": "x"}},
        {"type": "json_schema", "json_schema": {"schema": {"type": "strange"}}},
    ],
)
def test_bad_response_format(client, form):
    r = ask(client, form)
    assert r.status_code == 400 and r.json()["error"]["message"]
    assert ask(client, FORM).status_code == 200
