"""Tokenizer, chat template and incremental detokenization."""

import json
import re
import secrets
from datetime import datetime
from pathlib import Path

import jinja2
from jinja2.ext import Extension, loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from . import gguf
from .tools import CLOSE, OPEN, QUOTE, with_objects


def _raise(message):
    raise ValueError(message)


class Generation(Extension):
    """Templates may mark what the model said, for training. Here it is text like any other."""

    tags = frozenset({"generation"})

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(["name:endgeneration"], drop_needle=True)


# Some models have these as special tokens, which decoding leaves out. But without them, nobody
# can tell where the answer starts.
MARKS = ("<think>", "</think>", "<tool_call>", "</tool_call>")

# gpt-oss writes "<|channel|>analysis<|message|>...<|end|><|start|>assistant<|channel|>final
# <|message|>...". Its thinking is put between the marks of other models instead.
CHANNELS = ("<|start|>", "<|channel|>", "<|message|>", "<|end|>")

# Gemma 4 writes "<|channel>thought\n...<channel|>", which gets the marks of other models too.
THOUGHT = ("<|channel>", "<channel|>", "thought\n")

# Special tokens in and around tool calls, which only those who look for calls want to see.
CALL_MARKS = ("<|tool_call>", "<tool_call|>", QUOTE, "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]")
CALL_MARKS += ("<|python_tag|>", "<|constrain|>")


class Text:
    def __init__(self, path: str | Path | gguf.File):
        lower = False
        if isinstance(path, gguf.File) or str(path).endswith(".gguf"):
            source = path if isinstance(path, gguf.File) else gguf.File(path)
            self.json, cfg, ids = source.tokenizer()
        else:
            path = Path(path)
            lower = self._read(path / "sentence_bert_config.json").get("do_lower_case")
            self.json = (path / "tokenizer.json").read_text()
            cfg = self._read(path / "tokenizer_config.json")
            if (path / "chat_template.jinja").exists():
                cfg["chat_template"] = (path / "chat_template.jinja").read_text()
            elif not cfg.get("chat_template"):  # some older files only have it here
                cfg |= self._read(path / "chat_template.json")
            generation = self._read(path / "generation_config.json")
            eos = generation.get("eos_token_id")
            eos = eos or self._read(path / "config.json").get("eos_token_id")
            ids = set(eos if isinstance(eos, list) else [] if eos is None else [eos])
        tokenizer = Tokenizer.from_str(self.json)
        # Some files ask to cut or fill up every text. Too long ones get an error instead.
        tokenizer.truncation = tokenizer.padding = None
        self.tokenizer = tokenizer.compile()
        self.lower = bool(lower)
        self.special = {}
        for name in ("bos_token", "eos_token"):
            token = cfg.get(name)
            self.special[name] = token["content"] if isinstance(token, dict) else token
        if self.special["eos_token"]:
            ids.add(self.tokenizer.token_to_id(self.special["eos_token"]))
        self.stop_ids = frozenset(ids - {None})
        found = {self.tokenizer.token_to_id(mark): mark for mark in MARKS}
        self.marks = {i: mark for i, mark in found.items() if i is not None}
        self.channels = [self.tokenizer.token_to_id(mark) for mark in CHANNELS]
        if None in self.channels:
            self.channels = None
        # The tokens before and after what a model thinks, if it does.
        self.thinking_marks, self.thought = None, []
        first, last = (self.tokenizer.token_to_id(mark) for mark in THOUGHT[:2])
        if None not in (first, last):
            self.marks |= {first: "<think>", last: "</think>"}
            self.thinking_marks = first, last
            self.thought = self.tokenizer.encode(THOUGHT[2], add_special_tokens=False).ids
        elif {"<think>", "</think>"} <= {*found.values()} - {found.get(None)}:
            self.thinking_marks = tuple(self.tokenizer.token_to_id(mark) for mark in MARKS[:2])

        template = cfg.get("chat_template")
        if isinstance(template, list):
            template = {t["name"]: t["template"] for t in template}.get("default")
        self.template, self.template_source = None, template or ""
        self.calls = self._call_format(template or "")  # how it writes tool calls, if it can
        found = {self.tokenizer.token_to_id(mark): mark for mark in CALL_MARKS}
        self.call_marks = {i: mark for i, mark in found.items() if i is not None}
        if template:
            env = ImmutableSandboxedEnvironment(
                trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols, Generation]
            )
            env.filters["tojson"] = lambda v, indent=None: json.dumps(
                v, ensure_ascii=False, indent=indent
            )
            env.globals["raise_exception"] = _raise
            env.globals["strftime_now"] = lambda f: datetime.now().strftime(f)
            self.template = env.from_string(template)

    def _call_format(self, template: str) -> str | None:
        if "tools" not in template:
            return None
        if self.channels:
            return "gpt-oss"
        for sign, kind in [
            ("<|tool_call>", "gemma"),
            ("<function=", "xml"),
            ("<tool_call>", "json"),
            ("[TOOL_CALLS]", "mistral"),
            ("ipython", "llama"),
        ]:
            if sign in template:
                return kind
        return None

    @staticmethod
    def _read(path: Path) -> dict:
        return json.loads(path.read_text()) if path.exists() else {}

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text.lower() if self.lower else text).ids

    def encode_pair(self, query: str, document: str, instruction: str | None = None) -> tuple:
        """Returns the tokens and their types. Language models replace this, see rerank.py."""
        if instruction:
            raise ValueError("this model does not take an instruction")
        encoding = self.tokenizer.encode((query, document))
        return encoding.ids, encoding.type_ids

    def decode(self, tokens: list[int]) -> str:
        return Detokenizer(self).add(tokens, True)

    def encode_chat(self, messages: list[dict], **kwargs) -> list[int]:
        # The template already wrote the special tokens.
        return self._encode_part(self._render(messages, kwargs))

    def _encode_part(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def encode_media(self, messages: list[dict], media: list[tuple[str, str, list[int]]], **kwargs):
        """Like encode_chat, for messages with images and sounds. The template writes a mark for
        every one, and its tokens take the place of that. media has both, and between them the
        text that belongs around the tokens. Also returns where the tokens start."""
        # Someone may have typed a mark, and that is no image.
        typed = {mark: f"\ue000{secrets.token_hex(16)}\ue000" for mark, _, _ in media}

        def hide(value):
            if isinstance(value, str):
                for mark, hidden in typed.items():
                    value = value.replace(mark, hidden)
                return value
            if isinstance(value, dict):
                return {hide(k): hide(v) for k, v in value.items()}
            return [hide(v) for v in value] if isinstance(value, list) else value

        found = "|".join(re.escape(mark) for mark in typed)
        parts = re.split(f"({found})", self._render(hide(messages), hide(kwargs)))
        if parts[1::2] != [mark for mark, _, _ in media]:
            raise ValueError(
                f"the chat template of this model shows {len(parts) // 2} of the {len(media)} "
                "images and sounds, or in another order"
            )
        tokens, starts = [], []
        for i, part in enumerate(parts[::2]):
            for mark, hidden in typed.items():
                part = part.replace(hidden, mark)
            # Its newlines can form one token with those of the text next to it.
            before = media[i - 1][1] if i else ""
            after = media[i][1] if i < len(media) else ""
            tokens += self._encode_part(before + part + after)
            if i < len(media):
                starts.append(len(tokens))
                tokens += media[i][2]
        return tokens, starts

    def _render(self, messages: list[dict], kwargs: dict) -> str:
        if self.template is None:
            raise ValueError("this model has no chat template")
        if self.channels or self.thought:
            messages = [self._without_thinking(m) for m in messages]
        messages = [with_objects(m) for m in messages]
        try:
            return self.template.render(
                messages=messages, add_generation_prompt=True, **self.special, **kwargs
            )
        except jinja2.TemplateError as error:
            raise ValueError(f"the chat template rejected the messages: {error}") from error

    def is_thinking(self, prompt: list[int]) -> bool | None:
        """Whether a prompt ends in the thinking of the model, or after it. None if it has not
        begun to think."""
        for token in reversed(prompt[-8:]):
            if self.thinking_marks and token in self.thinking_marks:
                return token == self.thinking_marks[0]
            if self.tokenizer.decode([token]).strip():
                break
        return None

    @staticmethod
    def _without_thinking(message: dict) -> dict:
        """Clients send back what they got. Other models' templates remove the thinking."""
        if message.get("role") != "assistant" or not isinstance(message.get("content"), str):
            return message
        answer = re.sub(r"^\s*<think>.*?</think>\s*", "", message["content"], flags=re.DOTALL)
        return message | {"content": answer}


class Detokenizer:
    """Turns tokens into text as they arrive, holding back incomplete characters."""

    def __init__(self, text: Text, calls: bool = False):
        """calls is whether to keep the marks of tool calls, see tools.py."""
        self._decode = text.tokenizer.decode
        self._marks = text.marks | text.call_marks if calls else text.marks
        self._channels = text.channels
        self._calls = calls
        # What a message is, while that is being read. The prompt has the start of the first one.
        self._header: list[int] | None = [] if calls and self._channels else None
        self._to = ""  # whom it is for, which stands before or after its channel
        self._calling = False
        self._thinking = False
        self._thought = text.thought
        self._skip: list[int] = []  # tokens that say that this is thinking, not part of it
        self._clear()

    def _clear(self):
        self._ids: list[int] = []
        self._start = 0  # first token of the decoding window
        self._sent = 0  # tokens whose text has been returned

    def add(self, tokens: list[int], final: bool = False) -> str:
        out = ""
        for token in tokens:
            if self._channels and (token in self._channels or self._header is not None):
                out += self._new_text(True) + self._channel(token)
                self._clear()
            elif token in self._marks:
                out += self._new_text(True) + self._marks[token]
                self._clear()
                self._skip = list(self._thought) if self._marks[token] == "<think>" else []
            elif self._skip and token == self._skip[0]:
                self._skip.pop(0)
            else:
                self._skip = []
                self._ids.append(token)
        return out + self._new_text(final)

    def _channel(self, token: int) -> str:
        """Follows the parts of a message of gpt-oss, and returns the mark to show."""
        start, channel, message, _ = self._channels
        if token in (start, channel):
            self._to = self._decode(self._header or []) if token == channel else ""
            self._header = []
        elif self._header is not None and self._marks.get(token) == "<|constrain|>":
            self._to += f" {self._decode(self._header)}"  # the format of a call follows
            self._header = []
        elif token == message:
            header = self._decode(self._header or [])
            kind, self._header = header.split(), None
            name = re.search(r"to=functions\.([^\s<]+)", f"{self._to} {header}")
            if self._calls and name:
                self._calling = True
                return f"{OPEN}{name[1]}\n"
            if kind[:1] == ["analysis"]:
                self._thinking = True
                return "<think>"
        elif self._header is not None:
            self._header.append(token)
        elif self._thinking:  # and this is the end
            self._thinking = False
            return "</think>\n\n"
        elif self._calling:
            self._calling = False
            return CLOSE
        return ""

    def _new_text(self, final: bool) -> str:
        before = self._decode(self._ids[self._start : self._sent])
        after = self._decode(self._ids[self._start :])
        if after.endswith("\ufffd") and not final:
            return ""
        self._start, self._sent = self._sent, len(self._ids)
        return after[len(before) :]


class StopStrings:
    """Cuts text at the first stop string, even one split across pieces."""

    def __init__(self, stops: list[str]):
        self.stops = [s for s in stops if s]
        self.hit = False
        self._held = ""

    def add(self, piece: str, final: bool = False) -> str:
        if self.hit:
            return ""
        text = self._held + piece
        found = [i for i in (text.find(s) for s in self.stops) if i >= 0]
        if found:
            self.hit = True
            return text[: min(found)]
        hold = 0
        if not final:
            for s in self.stops:
                for n in range(min(len(s) - 1, len(text)), hold, -1):
                    if text.endswith(s[:n]):
                        hold = n
                        break
        self._held = text[len(text) - hold :]
        return text[: len(text) - hold]


class Thinking:
    """Separates what a model thinks from its answer, in text as it arrives.

    The marks around the thinking must arrive whole, as Detokenizer returns them.
    """

    def __init__(self, begun: bool = False):
        """begun is whether the prompt ends in the thinking."""
        self._state = "thinking" if begun else "before"
        self._started = False  # the thinking, with more than space
        self._held = ""

    def add(self, piece: str) -> tuple[str, str]:
        """Returns the new parts of the thinking and of the answer, without space around them."""
        thinking = ""
        text, self._held = self._held + piece, ""
        while text:
            if self._state == "answer":
                return thinking, text
            if self._state == "before":
                text = text.lstrip()
                if text.startswith("<think>"):
                    text = text.removeprefix("<think>")
                    self._state, self._started = "thinking", False
                elif text:
                    self._state = "answer"
                continue
            part, mark, text = text.partition("</think>")
            if not self._started:
                part = part.lstrip()
            shown = part.rstrip()
            thinking += shown
            self._started |= bool(shown)
            if mark:
                self._state = "before"
            else:
                self._held = part[len(shown) :]  # shown only if something follows it
        return thinking, ""
