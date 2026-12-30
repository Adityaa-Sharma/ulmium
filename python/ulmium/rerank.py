"""Language models that rank documents by saying whether they answer a query, yes or no."""

import json
import re
from pathlib import Path

from . import gguf
from .engine import EngineError
from .text import Text

# From the model card of Qwen3-Reranker. Not every copy of it has this as its chat template.
INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
PROMPT = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and "
    'the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}"
    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
)
# How a template picks the message with the query: by role, with a filter or a comparison.
ROLE = re.compile(r"""role["']?\]?\s*(,\s*["']\w+["']\s*,|==)\s*["']query["']""")


def _read(path: Path):
    return json.loads(path.read_text()) if path.exists() else {}


def _score_module(path: Path) -> dict | None:
    """What sentence-transformers writes for models that score with two tokens."""
    for module in _read(path / "modules.json") or []:
        if module["type"].endswith(".LogitScore"):
            return _read(path / module["path"] / "config.json")
    return None


def answers_yes_or_no(name: str, path: Path | gguf.File, text: Text) -> bool:
    """Whether a language model was made for ranking.

    Its config looks like that of any chat model. So this looks for the module that scores, or
    a template for a query and a document. Many copies have neither, but only a name.
    """
    if isinstance(path, gguf.File):
        return "qwen3-reranker" in name.lower()  # which gets an error, see prepare
    if _score_module(path) is not None or _has_template(text):
        return True
    kind = _read(path / "config.json").get("model_type")
    return kind == "qwen3" and "qwen3-reranker" in f"{name} {path.name}".lower()


def _has_template(text: Text) -> bool:
    return bool(ROLE.search(text.template_source)) and '"yes" or "no"' in text.template_source


def prepare(path: Path | gguf.File, text: Text) -> tuple[int, int]:
    """Lets text encode pairs for this model, and returns its tokens for yes and no."""
    if isinstance(path, gguf.File):
        raise EngineError("ranking documents needs an MLX checkpoint, not a GGUF file")
    module = _score_module(path) or {}
    find = text.tokenizer.token_to_id
    yes = module.get("true_token_id", find("yes"))
    no = module.get("false_token_id", find("no"))
    kind = _read(path / "config.json").get("model_type")
    if yes is None or no is None or not (_has_template(text) or kind == "qwen3"):
        raise EngineError("this model cannot rank documents, but for example Qwen3-Reranker can")

    def encode_pair(query: str, document: str, instruction: str | None) -> tuple:
        if _has_template(text):
            messages = [{"role": "system", "content": instruction}] if instruction else []
            messages.append({"role": "query", "content": query})
            messages.append({"role": "document", "content": document})
            return text.encode_chat(messages), None
        prompt = PROMPT.format(
            instruction=instruction or INSTRUCTION, query=query, document=document
        )
        return text.tokenizer.encode(prompt, add_special_tokens=False).ids, None

    text.encode_pair = encode_pair
    return yes, no
