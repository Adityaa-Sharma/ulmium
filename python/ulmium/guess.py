"""Speculative decoding: guesses at the next tokens of a request, which the model then checks.

One request alone mostly waits for memory to deliver the weights, and a step reads them once
however many tokens it has. So checking a few guesses takes hardly longer than making one token.
"""

import math
import sys

import numpy as np

from .engine import EngineError, from_bfloat

MATCH = 3  # tokens that must have come before in the same order to guess what follows them
# Steps of up to 4 tokens take the large models hardly longer than those of 1, 5 tokens about 5%
# and 6 about 25% longer. All of them round the same way, so that guesses do not change the
# answers. Steps of 7 and 8 round differently, except with models whose config is exact: there,
# steps of 3 to 8 tokens take about 15% longer than those of 1.
GUESSES, MOST_GUESSES = 4, 7
# A draft model makes this many in any case, and more while it is sure of them: if all guesses so
# far are right with a probability above SURE.
ALWAYS, SURE = 3, 0.5


class Draft:
    """A small model that guesses what a larger one with the same tokens will say.

    It keeps the text of one request in its KV cache. When the larger model says something
    else, it goes on from there, and writes over what came after.
    """

    ahead = 0  # it needs no room in the KV cache of the larger model

    def __init__(self, model):
        self.model = model
        self.limit = model.config.max_blocks
        self.request = None
        self.fed: list[int] = []  # tokens whose keys and values are in the KV cache
        self.known = 0  # the first of them that are known to be the request's

    def _reuse(self, request) -> int:
        """How many of the request's tokens need not go through the model again."""
        tokens, most = request.tokens, len(request.tokens) - 1
        start = self.known if request is self.request else 0
        end = min(len(self.fed), most)
        differ = np.not_equal(self.fed[start:end], tokens[start:end])
        return start + int(differ.argmax()) if differ.any() else end

    def _best(self, slot: int) -> float:
        """How likely the most likely token of a finished step is."""
        logits = self.model.logits(slot, 0)
        return 1 / float(np.exp(logits - logits.max()).sum())

    def guess(self, request, seeds: list[int], count: int) -> list[int]:
        """Makes ALWAYS guesses, and up to count while they are likely to be right.

        seeds are those of the next tokens. With the same ones, both models make the same
        random choices, so they agree nearly as often as without any."""
        model, c = self.model, self.model.config
        tokens = request.tokens
        size = len(tokens) + count - 1  # the last guess is not fed
        blocks = -(-size // c.block_tokens)
        if blocks > self.limit:
            return []
        if blocks > c.blocks:
            try:
                model.grow(min(max(blocks, 2 * c.blocks), self.limit))
            except EngineError as error:
                print(f"ulmium: no more guesses for texts this long: {error}", file=sys.stderr)
                self.limit = c.blocks
                return []
        table = np.arange(c.max_blocks) % c.blocks
        temperature = 0.0 if request.on_cpu else request.temperature

        def submit(part, start, seed=None):
            rows = [] if seed is None else [len(part) - 1]
            return model.submit(
                part,
                np.arange(start, start + len(part)),
                [0] * len(part),
                table[None],
                rows,
                [temperature] * len(rows),
                [seed] * len(rows),
            )

        at = self._reuse(request)
        self.request, self.known = None, 0  # until all of it worked
        while len(tokens) - at > c.max_tokens:
            model.wait(submit(tokens[at : at + c.max_tokens], at), 0)
            at += c.max_tokens
        slots, guesses = [submit(tokens[at:], at, seeds[0])], []
        for i in range(1, min(count, ALWAYS)):  # each step takes the token of the last one
            slots.append(submit([-1], len(tokens) + i - 1, seeds[i]))
        for slot in slots:
            guesses += model.wait(slot, 1)[0]
        if count > ALWAYS:
            likely = math.prod(self._best(slot) for slot in slots)
            while likely > SURE and len(guesses) < count:
                i = len(guesses)
                slot = submit([guesses[-1]], len(tokens) + i - 1, seeds[i])
                guesses += model.wait(slot, 1)[0]
                if len(guesses) < count:
                    likely *= self._best(slot)
        self.request, self.known = request, len(tokens)
        self.fed = tokens + guesses[:-1]
        return guesses


def noise(seed: int, tokens: np.ndarray) -> np.ndarray:
    """The random numbers that kernels.metal adds to the logits of these tokens, see sample."""

    def mix(x):
        x = x ^ x >> 16
        x = x * 0x7FEB352D & 0xFFFFFFFF
        x = x ^ x >> 15
        x = x * 0x846CA68B & 0xFFFFFFFF
        return x ^ x >> 16

    bits = mix(mix(np.uint64(seed)) + tokens.astype(np.uint64) & 0xFFFFFFFF) >> 9
    return -np.log(-np.log((bits + 0.5) * 2.0**-23))


class Trained:
    """A small model that was trained to guess the next tokens of the large one (DFlash 2).

    It is part of the large model's engine, as it reads what some of its layers make of the
    text. It guesses all tokens at the same time: the most likely ones for each place, and
    which of them fit to each other.
    """

    def __init__(self, model):
        self.model = model
        self.ahead = model.config.guesser.block
        self.limit = model.config.max_blocks * model.config.block_tokens

    def guess(self, request, seeds: list[int], count: int) -> list[int]:
        """The request must have blocks for as many tokens as ahead, or up to the limit."""
        model, at = self.model, len(request.tokens) - 1
        size = min(self.ahead, self.limit - at)
        count = min(count, size - 1)
        if count < 1:
            return []
        blocks = request.blocks
        table = blocks + [0] * (model.config.max_blocks - len(blocks))
        found, scores, vectors, _ = model.guess(request.tokens[-1], at, table, size, count)
        temperature = 0.0 if request.on_cpu else request.temperature
        before, after = model.books
        guesses = [request.tokens[-1]]
        for tokens, score, vector, seed in zip(found, scores, vectors, seeds):
            score = score + from_bfloat(after[tokens]) @ (vector * from_bfloat(before[guesses[-1]]))
            if temperature > 0:  # with the same random choice as the large model
                score = score / temperature + noise(seed, tokens)
            guesses.append(int(tokens[score.argmax()]))
        return guesses[1:]


class Repeats:
    """Guesses that a text goes on as it did where its last tokens came before."""

    def __init__(self):
        self.request = None

    def guess(self, request, count: int) -> list[int]:
        tokens = request.tokens
        if request is not self.request:
            self.request, self.after, self.seen = request, {}, MATCH
        for end in range(self.seen, len(tokens)):  # not the last ones, nothing follows them
            self.after[tuple(tokens[end - MATCH : end])] = end
        self.seen = max(self.seen, len(tokens))
        start = self.after.get(tuple(tokens[-MATCH:]))
        if start is None:
            return []
        # If it reaches the end of the text, it goes round again.
        period = len(tokens) - start
        return [tokens[start + i % period] for i in range(count)]


class Guesser:
    """Guesses from the text where it repeats itself, and otherwise from the draft model.

    A trained guesser always does it itself: it is right more often than the text is."""

    def __init__(self, draft: Draft | Trained | None = None, most: int = GUESSES):
        """most is the number of guesses at a time, up to MOST_GUESSES."""
        self.draft = draft
        self.most = most
        self.ahead = draft.ahead if draft else 0  # tokens that need room in the KV cache
        self.repeats = None if isinstance(draft, Trained) else Repeats()

    def guess(self, request, seeds: list[int], most: int) -> list[int]:
        """Up to this many tokens that may come next. seeds has at least as many."""
        if most < 1:
            return []
        count = min(most, self.most)
        found = self.repeats.guess(request, count) if self.repeats else []
        if found or not self.draft:
            return found
        return self.draft.guess(request, seeds, count)
