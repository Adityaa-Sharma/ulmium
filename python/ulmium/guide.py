"""Structured output: which tokens a request may get next, so that its answer follows a schema.

llguidance turns a JSON schema into a grammar and knows which tokens go on with it. A guide
applies that to the answer only. What a model thinks before it stays free.
"""

import json
import threading

import numpy as np
from llguidance import LLMatcher, LLTokenizer

# Models like to indent JSON. But some would write spaces forever if they could.
SPACE = r"[ \t\n\r]{1,40}"
JSON = {"type": "object"}  # any JSON object


class GuideError(ValueError):
    pass


class Guides:
    """Makes the guides for requests to one model."""

    def __init__(self, text, vocab: int):
        self.text, self.vocab = text, vocab
        self.lock = threading.Lock()
        self._tokenizer = None

    @property
    def tokenizer(self) -> LLTokenizer:
        """Takes up to a second to make, so only the first guide does that."""
        with self.lock:
            if self._tokenizer is None:
                self._tokenizer = LLTokenizer(
                    self.text.file, n_vocab=self.vocab, eos_token=sorted(self.text.stop_ids)
                )
        return self._tokenizer

    def make(self, schema: dict | bool, prompt: list[int]) -> "Guide":
        """A guide for one answer to this prompt. Raises GuideError if it cannot follow the
        schema."""
        if isinstance(schema, bool):
            schema = {} if schema else {"not": {}}
        if not isinstance(schema, dict):
            raise GuideError("the JSON schema must be an object")
        # Options of llguidance would let a schema ignore parts of itself.
        schema = {**schema, "x-guidance": {"whitespace_pattern": SPACE}}
        try:
            schema = json.dumps(schema)
        except (TypeError, ValueError) as error:
            raise GuideError(f"the schema is not valid JSON: {error}") from None
        # Many models put a line break or a space before their answer.
        grammar = LLMatcher.grammar_from_lark(
            f"start: SPACE? answer\nSPACE: /[ \\n]{{1,4}}/\nanswer: %json {schema}"
        )
        error, messages = LLMatcher.validate_grammar_with_warnings(grammar, self.tokenizer)
        if error or messages:
            raise GuideError(f"cannot follow this JSON schema: {'; '.join(messages)}")
        return Guide(self.text, self.vocab, LLMatcher(self.tokenizer, grammar), prompt)


class Guide:
    """Follows one request. It is somewhere in what comes before the answer, or in the answer."""

    def __init__(self, text, vocab: int, matcher: LLMatcher, prompt: list[int]):
        self.vocab, self.matcher = vocab, matcher
        self.stops = text.stop_ids
        self.marks = text.thinking_marks
        self.channels = text.channels
        if self.channels:
            start, channel, message, end = self.channels
            role, thinking, answer = (
                text.tokenizer.token_to_id(word) for word in ("assistant", "analysis", "final")
            )
            # What may follow each token between the messages of gpt-oss.
            self.paths = {
                None: {channel},
                end: {start},
                start: {role},
                role: {channel},
                channel: {thinking, answer},
                thinking: {message},
                answer: {message},
            }
            self.answer = answer
            self.state = ("between", None)
        elif self.marks:
            opened = text.is_thinking(prompt)
            self.state = {None: "start", True: "thinking", False: "answer"}[opened]
        else:
            self.state = "answer"

    @property
    def done(self) -> bool:
        """Whether the answer is complete and nothing can follow it."""
        return self.state == "answer" and self.matcher.is_stopped()

    def allows(self, token: int) -> bool:
        if self.state == "answer":
            if token in self.stops:
                return self.matcher.is_accepting()
            return self.matcher.validate_tokens([token]) == 1
        if self.state == "start":
            return token == self.marks[0] or self._begins(token)
        if self.state == "thinking":
            return token not in self._not_thoughts()
        return token in self.paths[self.state[1]]

    def _begins(self, token: int) -> bool:
        return token not in self.stops and self.matcher.validate_tokens([token]) == 1

    def _not_thoughts(self) -> set[int]:
        """Tokens that would end the answer, or a message in the wrong way."""
        return {*self.stops, *(self.channels[:3] if self.channels else ())}

    def mask(self) -> np.ndarray:
        """Whether each token of the vocabulary is allowed."""
        if self.state in ("answer", "start"):
            bits = np.frombuffer(self.matcher.compute_bitmask(), np.uint8)
            allowed = np.unpackbits(bits, bitorder="little")[: self.vocab].astype(bool)
            if self.state == "start":
                allowed[self.marks[0]] = True
        elif self.state == "thinking":
            allowed = np.ones(self.vocab, bool)
            allowed[list(self._not_thoughts())] = False
        else:
            allowed = np.zeros(self.vocab, bool)
            allowed[list(self.paths[self.state[1]])] = True
        self._check()
        if not allowed.any():
            raise GuideError("no token can go on with this JSON schema")
        return allowed

    def _next(self, token: int):
        """The state after a token that is allowed and not part of the answer."""
        if self.state == "start":
            return "thinking" if token == self.marks[0] else "answer"
        if self.state == "thinking":
            if self.channels:
                return ("between", token) if token == self.channels[3] else "thinking"
            return "answer" if token == self.marks[1] else "thinking"
        if token == self.channels[2]:
            return "answer" if self.state[1] == self.answer else "thinking"
        return ("between", token)

    def take(self, token: int):
        """Goes on after a token that is allowed, and does not end the request."""
        before = self.state
        if before != "answer":
            self.state = self._next(token)
        if before == "answer" or (before == "start" and self.state == "answer"):
            self.matcher.consume_token(token)
            self._check()

    def _check(self):
        if self.matcher.is_error():
            raise GuideError(f"cannot follow this JSON schema: {self.matcher.get_error()}")

    def count_allowed(self, tokens: list[int]) -> int:
        """How many of these tokens could come next, one after the other."""
        state, count = self.state, 0
        try:
            for token in tokens:
                if self.state == "answer" or (self.state == "start" and token != self.marks[0]):
                    return count + self.matcher.validate_tokens(tokens[count:])
                if not self.allows(token):
                    break
                self.state = self._next(token)
                count += 1
            return count
        finally:
            self.state = state
