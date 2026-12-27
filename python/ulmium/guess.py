"""Speculative decoding: guesses at the next tokens of a request, which the model then checks.

One request alone mostly waits for memory to deliver the weights, and a step reads them once
however many tokens it has. So checking a few guesses takes hardly longer than making one token.
"""

import math
import sys

import numpy as np

from .engine import EngineError

MATCH = 3  # tokens that must have come before in the same order to guess what follows them
# Steps of up to 4 tokens take the large models hardly longer than those of 1, and they round
# the same way, so that guesses do not change the answers. Those of up to 8 take about 10%
# longer and round differently, so more guesses must be likely to be right.
GUESSES, MOST_GUESSES = 3, 7
SURE = 0.5  # how likely all guesses so far have to be right for another one


class Draft:
    """A small model that guesses what a larger one with the same tokens will say.

    It keeps the text of one request in its KV cache. When the larger model says something
    else, it goes on from there, and writes over what came after.
    """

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
        """Makes GUESSES guesses, and up to count while they are likely to be right.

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
        for i in range(1, min(count, GUESSES)):  # each step takes the token of the last one
            slots.append(submit([-1], len(tokens) + i - 1, seeds[i]))
        for slot in slots:
            guesses += model.wait(slot, 1)[0]
        if count > GUESSES:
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
    def __init__(self, draft: Draft | None = None, exact: bool = False):
        """exact keeps to as many guesses as do not change how the large models round."""
        self.draft = draft
        self.most = GUESSES if exact else MOST_GUESSES
        self.repeats = Repeats()

    def guess(self, request, seeds: list[int], most: int) -> list[int]:
        """Up to this many tokens that may come next. seeds has at least as many."""
        if most < 1:
            return []
        count = min(most, self.most)
        found = self.repeats.guess(request, count)
        if found or not self.draft:
            return found
        return self.draft.guess(request, seeds, count)
