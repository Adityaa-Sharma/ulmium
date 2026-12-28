"""Where Qwen4 looks up what it knows about the last two and three tokens of a text.

Each token gets a row from every one of some large tables. Half of the tables go by the last two
tokens, and the others by the last three. A hash of the tokens picks the row.
"""

import math

import numpy as np

MASK, GAMMA = 2**64 - 1, 0x9E3779B97F4A7C15


def splitmix(value: int) -> int:
    value = (value + GAMMA) & MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK
    return value ^ (value >> 31)


def primes_from(start: int, count: int) -> list[int]:
    """The first primes that are not below start, which is at least 3."""
    found, value = [], start | 1
    while len(found) < count:
        if all(value % d for d in range(3, math.isqrt(value) + 1, 2)):
            found.append(value)
        value += 2
    return found


class Ngrams:
    def __init__(self, cfg: dict):
        """cfg is the text part of a config.json. Only one layer may use the tables."""
        self.size = cfg.get("ngram_size", 3)
        self.each = cfg.get("heads_per_ngram", 8)
        eos = cfg["eos_token_id"]
        self.eos = eos[0] if isinstance(eos, list) else eos
        base = cfg.get("ngram_vocab_size_base", 20_000_000)
        self.tables = primes_from(base, (self.size - 1) * self.each)  # the rows of each
        # Small enough that a token times one of these fits in 63 bits.
        half = max(1, (2**63 - 1) // cfg["vocab_size"] // 2)
        seed = cfg.get("seed", 1234)
        self.factors = [
            2 * (splitmix((seed + GAMMA * (i + 1)) & MASK) % half) + 1 for i in range(self.size)
        ]

    def rows(self, tokens, before=()) -> np.ndarray:
        """Returns the row of every token in every table, as [tokens][tables].

        before has the tokens of the text that come first, of which the last size - 1 matter.
        """
        context = self.size - 1
        start = [self.eos] * context + list(before)
        text = np.array(start[-context:] + list(tokens), np.int64)
        out = np.empty((len(tokens), len(self.tables)), np.int64)
        mixed = text[context:] * self.factors[0]
        ended = np.zeros(len(tokens), bool)
        for i in range(1, self.size):
            earlier = text[context - i : len(text) - i]
            # Nothing from before the end of a text counts.
            mixed = mixed ^ np.where(ended, self.eos, earlier) * self.factors[i]
            ended = ended | (earlier == self.eos)
            columns = slice((i - 1) * self.each, i * self.each)
            out[:, columns] = mixed[:, None] % np.array(self.tables[columns])
        return out
