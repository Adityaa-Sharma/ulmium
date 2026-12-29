"""Structured output: which tokens a request may get next, so that its answer follows a schema.

llguidance turns the grammars of grammar.py into sets of tokens. A guide applies them to the
answer and to tool calls only. What a model thinks before, and says besides its calls, stays free.
"""

import threading

import numpy as np
from llguidance import LLMatcher, LLTokenizer

from .grammar import JSON, GuideError, calls, first_mark, json_rule, one_call

__all__ = ["JSON", "Guide", "GuideError", "Guides"]

# Many models put a line break or a space before their answer.
BEFORE = "SPACE: /[ \\n]{1,4}/"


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

    def _matcher(self, *rules: str) -> LLMatcher:
        grammar = LLMatcher.grammar_from_lark("\n".join(rules))
        error, messages = LLMatcher.validate_grammar_with_warnings(grammar, self.tokenizer)
        if error or messages:
            raise GuideError(f"cannot follow this JSON schema: {'; '.join(messages)}")
        return LLMatcher(self.tokenizer, grammar)

    def _functions(self, tools: list[dict]) -> list[list[str]]:
        """The rules for a call of each. If a schema is not supported, only strict functions
        need it."""
        kind, token, found = self.text.calls, self.text.tokenizer.token_to_id, []
        for i, tool in enumerate(tools):
            function = tool["function"]
            try:
                rules = one_call(kind, function, i, token, True)
                self._matcher(f"start: f{i}_", *rules)
            except GuideError as error:
                if function.get("strict"):
                    raise GuideError(f"the function {function['name']}: {error}") from None
                rules = one_call(kind, function, i, token, False)
            found.append(rules)
        return found

    def make(
        self,
        schema: dict | None,
        prompt: list[int],
        tools: list[dict] | tuple = (),
        must: bool = False,
        many: bool = True,
    ) -> "Guide":
        """A guide for one answer to this prompt, which follows the schema or calls these tools.

        must asks for at least one call, and many allows more than one. Raises GuideError if it
        cannot follow a schema.
        """
        if schema is not None and not isinstance(schema, dict):
            raise GuideError("the JSON schema must be an object")
        kind, answer, call = self.text.calls, None, None
        many = many and kind not in ("llama", "gpt-oss")  # they make one call at a time
        rules = []
        if tools:
            token = self.text.tokenizer.token_to_id
            rules = calls(kind, self._functions(tools), token, many)
        if kind == "gpt-oss" and tools:  # its header says what follows
            call = self._matcher("start: body", *rules)
            if schema is not None:
                answer = self._matcher(f"start: {json_rule(schema)}")
        elif tools and (must or schema is not None):
            ways = [f"SPACE? call{' (SPACE? call)*' if many and kind != 'mistral' else ''}"]
            if schema is not None and not must:
                ways.append("SPACE? answer")
                rules.append(f"answer: {json_rule(schema)}")
            answer = self._matcher(f"start: {' | '.join(ways)}", BEFORE, *rules)
        elif tools:
            if not first_mark(kind):
                raise GuideError("this model can only call strict tools if tool_choice asks for it")
            call = self._matcher("start: body", *rules)
        elif schema is not None:
            answer = self._matcher("start: SPACE? answer", BEFORE, f"answer: {json_rule(schema)}")
        return Guide(self.text, self.vocab, prompt, answer, call, must, many)


class Guide:
    """Follows one request, which is in one of these states:

    start     before the first token, which may begin to think
    thinking  anything goes until the thinking ends
    between   in what gpt-oss writes between its messages. The last token is in self.last.
    answer    follows the grammar for answers, which can include calls
    text      anything goes until a call begins or the answer ends
    to        after the start of a commentary of gpt-oss, which may be a call
    call      follows the grammar for calls
    """

    def __init__(
        self,
        text,
        vocab: int,
        prompt: list[int],
        answer: LLMatcher | None,
        call: LLMatcher | None,
        must: bool,
        many: bool,
    ):
        self.vocab, self.answer, self.call = vocab, answer, call
        self.must, self.many = must, many
        self.stops = text.stop_ids
        self.marks = text.thinking_marks
        self.channels = text.channels
        self.last = None
        self.after = "answer" if answer else "text"  # the thinking
        mark = first_mark(text.calls) if call else None
        self.first = text.tokenizer.token_to_id(mark) if mark else None
        if self.channels:
            start, channel, message, end = self.channels
            role, thinking, final = (
                text.tokenizer.token_to_id(word) for word in ("assistant", "analysis", "final")
            )
            comment, rest = text.encode("commentary")
            kinds = {thinking} | ({comment} if call else set()) | (set() if must else {final})
            self.paths = {
                None: {channel},
                end: {start},
                start: {role},
                role: {channel},
                channel: kinds,
                comment: {rest},
                thinking: {message},
                final: {message},
            }
            self.final, self.comment = final, rest
            self.state = "between"
        elif self.marks:
            opened = text.is_thinking(prompt)
            self.state = {None: "start", True: "thinking", False: self.after}[opened]
        else:
            self.state = self.after

    @property
    def done(self) -> bool:
        """Whether the answer is complete and nothing can follow it."""
        if self.state == "answer":
            return self.answer.is_stopped()
        return self.state == "call" and self.call.is_stopped()

    def _blocked(self) -> set[int]:
        """Tokens that cannot come where anything else goes."""
        blocked = set(self.channels[:3]) if self.channels else set()
        return blocked | self.stops if self.state == "thinking" else blocked

    def _grammar(self, state: str) -> LLMatcher | None:
        return {"answer": self.answer, "call": self.call, "to": self.call}.get(state)

    def _begin(self) -> set[int]:
        """Tokens that are allowed next to those of the grammar."""
        if self.state == "start":
            return {self.marks[0]}
        if self.state == "to" and not self.must and not self.answer:
            return {self.channels[2]}  # words for the user, which would not be JSON
        return set()

    def allows(self, token: int) -> bool:
        if self.state == "between":
            return token in self.paths[self.last]
        if self.state in ("thinking", "text"):
            return token not in self._blocked()
        if token in self._begin():
            return True
        grammar = self._grammar(self.after if self.state == "start" else self.state)
        if not grammar:
            return True
        if token in self.stops:
            return self.state == "answer" and grammar.is_accepting()
        return grammar.validate_tokens([token]) == 1

    def mask(self) -> np.ndarray:
        """Whether each token of the vocabulary is allowed."""
        grammar = self._grammar(self.after if self.state == "start" else self.state)
        if self.state == "between":
            allowed = np.zeros(self.vocab, bool)
            allowed[list(self.paths[self.last])] = True
        elif grammar:
            bits = np.frombuffer(grammar.compute_bitmask(), np.uint8)
            allowed = np.unpackbits(bits, bitorder="little")[: self.vocab].astype(bool)
            allowed[list(self._begin())] = True
            self._check(grammar)
        else:
            allowed = np.ones(self.vocab, bool)
            allowed[list(self._blocked())] = False
        if not allowed.any():
            raise GuideError("no token can go on with this JSON schema")
        return allowed

    def _next(self, token: int) -> str:
        """The state after a token that is allowed, unless a grammar decides that."""
        if self.state == "start":
            if token == self.marks[0]:
                return "thinking"
            return "call" if token == self.first else self.after
        if self.state == "text":
            return "call" if token == self.first else "text"
        if self.state == "thinking":
            if self.channels:
                return "between" if token == self.channels[3] else "thinking"
            return self.after if token == self.marks[1] else "thinking"
        if self.state == "to":  # a commentary for the user
            return "thinking"
        if token == self.channels[2]:
            return self.after if self.last == self.final else "thinking"
        return "to" if token == self.comment else "between"

    def _in_grammar(self, token: int) -> LLMatcher | None:
        """The grammar that this token is a part of."""
        if token in self._begin():
            return None
        return self._grammar(self.after if self.state == "start" else self.state)

    def take(self, token: int):
        """Goes on after a token that is allowed, and does not end the request."""
        grammar = self._in_grammar(token)
        if not grammar:
            self.state, self.last = self._next(token), token
            return
        grammar.consume_token(token)
        self._check(grammar)
        self.state = "answer" if grammar is self.answer else "call"
        if self.state == "call" and grammar.is_stopped() and self.many:
            grammar.reset()
            self.state = "text"

    @staticmethod
    def _check(grammar: LLMatcher):
        if grammar.is_error():
            raise GuideError(f"cannot follow this JSON schema: {grammar.get_error()}")

    def count_allowed(self, tokens: list[int]) -> int:
        """How many of these tokens could come next, one after the other, as far as it can see."""
        state, last, count = self.state, self.last, 0
        for token in tokens:
            if grammar := self._in_grammar(token):
                count += grammar.validate_tokens(tokens[count:])
                break
            if not self.allows(token):
                break
            self.state, self.last = self._next(token), token
            count += 1
        self.state, self.last = state, last
        return count
