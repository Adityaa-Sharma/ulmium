"""Checks how models that rank documents are found, and what they are asked."""

import json

import pytest

from test_guide import byte_letters
from ulmium.engine import EngineError
from ulmium.rerank import INSTRUCTION, PROMPT, answers_yes_or_no, prepare
from ulmium.text import Text

TEMPLATE = """{%- set task = messages | selectattr("role", "eq", "system")
 | map(attribute="content") | first | default("Find it") -%}
{%- set query = messages | selectattr("role", "eq", "query") | map(attribute="content") | first -%}
The answer can only be "yes" or "no". {{ task }} {{ query }} {{ messages[-1].content }}"""
CHAT = "{% for m in messages %}{% if m.role == 'user' %}{{ m.content }}{% endif %}{% endfor %}"


@pytest.fixture
def folder(tmp_path):
    """A model with one token per byte, but for yes and no."""
    vocab = {c: i for i, c in enumerate([*byte_letters(), "yes", "no"])}
    level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True}
    level["use_regex"] = False
    model = {"type": "BPE", "vocab": vocab, "merges": []}
    tokenizer = {"version": "1.0", "added_tokens": [], "pre_tokenizer": level, "decoder": level}
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer | {"model": model}))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    return tmp_path


def asked(folder, *pair):
    text = Text(folder)
    prepare(folder, text)
    return text.decode(text.encode_pair(*pair)[0])


def test_name(folder):
    """Most copies of Qwen3-Reranker have the chat template of Qwen3, and no other sign."""
    (folder / "chat_template.jinja").write_text(CHAT)
    text = Text(folder)
    assert not answers_yes_or_no("some/Qwen3-4B", folder, text)
    assert answers_yes_or_no("some/Qwen3-Reranker-4B-mlx", folder, text)
    want = PROMPT.format(instruction=INSTRUCTION, query="q {x}", document="d\n")
    assert asked(folder, "q {x}", "d\n", None) == want
    assert "<Instruct>: Be kind\n<Query>: q\n" in asked(folder, "q", "d", "Be kind")
    (folder / "config.json").write_text(json.dumps({"model_type": "llama"}))
    assert not answers_yes_or_no("some/Qwen3-Reranker-4B-mlx", folder, text)
    with pytest.raises(EngineError, match="cannot rank"):
        prepare(folder, text)


def test_template(folder):
    (folder / "chat_template.jinja").write_text(TEMPLATE)
    assert answers_yes_or_no("model", folder, Text(folder))
    start = 'The answer can only be "yes" or "no".'
    assert asked(folder, "q", "d", None) == f"{start} Find it q d"
    assert asked(folder, "q", "d", "Look") == f"{start} Look q d"


def test_score_module(folder):
    module = {"type": "sentence_transformers.cross_encoder.modules.logit_score.LogitScore"}
    (folder / "modules.json").write_text(json.dumps([module | {"path": "1_LogitScore"}]))
    (folder / "1_LogitScore").mkdir()
    ids = {"true_token_id": 7, "false_token_id": 8}
    (folder / "1_LogitScore" / "config.json").write_text(json.dumps(ids))
    text = Text(folder)
    assert answers_yes_or_no("model", folder, text)
    assert prepare(folder, text) == (7, 8)
    (folder / "modules.json").unlink()
    assert prepare(folder, text) == (256, 257)
    ids["false_token_id"] = None  # a score from yes alone
    (folder / "modules.json").write_text(json.dumps([module | {"path": "1_LogitScore"}]))
    (folder / "1_LogitScore" / "config.json").write_text(json.dumps(ids))
    with pytest.raises(EngineError, match="cannot rank"):
        prepare(folder, text)
