"""The rows that Qwen4 reads for the last tokens of a text. Runs without a GPU."""

import numpy as np

from ulmium.ngrams import Ngrams

QWEN4 = {  # Qwen4-35B-A3B
    "vocab_size": 248320,
    "eos_token_id": 248044,
    "ngram_size": 3,
    "heads_per_ngram": 8,
    "ngram_vocab_size_base": 10_000_000,
}
EOS = QWEN4["eos_token_id"]


def test_tables_are_as_long_as_in_the_checkpoint():
    ends = [19, 79, 103, 121, 139, 141, 169, 189, 223, 229, 247, 253, 261, 271, 303, 339]
    assert Ngrams(QWEN4).tables == [10_000_000 + end for end in ends]


def one_by_one(ngrams, text):
    """The same in plain Python, token by token."""
    rows = []
    for t in range(len(text)):
        last, mixed, row = [text[t]], text[t] * ngrams.factors[0], []
        for i in range(1, 3):
            stop = t - i < 0 or EOS in text[t - i + 1 : t]
            last.append(EOS if stop else text[t - i])
            mixed ^= last[i] * ngrams.factors[i]
            row += [mixed % size for size in ngrams.tables[8 * i - 8 : 8 * i]]
        rows.append(row)
    return np.array(rows)


def test_rows():
    ngrams, rng = Ngrams(QWEN4), np.random.default_rng(0)
    text = rng.integers(0, QWEN4["vocab_size"], 60)
    text[[0, 7, 8, 20, 22, 40]] = EOS
    text = text.tolist()
    want = one_by_one(ngrams, text)
    np.testing.assert_array_equal(ngrams.rows(text), want)
    assert (want >= 0).all() and (want < ngrams.tables).all()
    for step in (1, 2, 5):  # in steps, with what came before
        parts = [ngrams.rows(text[i : i + step], text[:i]) for i in range(0, 60, step)]
        np.testing.assert_array_equal(np.concatenate(parts), want)


def test_an_end_hides_what_came_before():
    ngrams = Ngrams(QWEN4)
    np.testing.assert_array_equal(ngrams.rows([5, 6], [1, 2, EOS]), ngrams.rows([5, 6]))
    assert (ngrams.rows([5], [2, 3])[0, :8] == ngrams.rows([5], [1, 3])[0, :8]).all()
    assert (ngrams.rows([5], [2, 3])[0, 8:] != ngrams.rows([5], [1, 3])[0, 8:]).all()
