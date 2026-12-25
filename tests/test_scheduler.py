"""Scheduler tests on a fake model that runs anywhere.

The fake stores tokens in paged "KV" memory and derives each output from every
token it reads back through the block table, so a wrong block, position or
stale token changes the output.
"""

import random
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from metal_vllm.blocks import BlockPool
from metal_vllm.scheduler import Request, Scheduler, sample_cpu

VOCAB = 1000


def next_token(tokens):
    value = 7
    for t in tokens:
        value = (value * 31 + t + 1) % 1_000_003
    return value % VOCAB


def expected(prompt, count):
    tokens = list(prompt)
    for _ in range(count):
        tokens.append(next_token(tokens))
    return tokens[len(prompt) :]


class FakeModel:
    def __init__(self, blocks=64, max_blocks=16, max_tokens=64, max_seqs=8, block_tokens=4):
        self.config = SimpleNamespace(
            blocks=blocks,
            max_blocks=max_blocks,
            max_tokens=max_tokens,
            max_seqs=max_seqs,
            block_tokens=block_tokens,
            vocab=VOCAB,
        )
        self.kv = np.full((blocks, block_tokens), -1)
        self.flight = deque()
        self.previous = []
        self.fed = 0
        self.slot = 0

    def submit(self, tokens, pos, seq, tables, rows, temperatures, seeds):
        c = self.config
        assert 0 < len(tokens) <= c.max_tokens
        assert len(tables) <= c.max_seqs and len(rows) <= c.max_seqs
        assert len(self.flight) < 3
        self.fed += len(tokens)
        tokens = [self.previous[-1 - t] if t < 0 else int(t) for t in tokens]
        for t, p, s in zip(tokens, pos, seq):
            self.kv[tables[s][p // c.block_tokens], p % c.block_tokens] = t
        out = []
        for row in rows:
            p, table = pos[row], tables[seq[row]]
            read = [self.kv[table[i // c.block_tokens], i % c.block_tokens] for i in range(p + 1)]
            assert -1 not in read
            out.append(next_token([int(t) for t in read]))
        self.previous = out
        self.flight.append((self.slot, out))
        self.slot += 1
        return self.slot - 1

    def wait(self, slot, n_out):
        expected_slot, out = self.flight.popleft()
        assert slot == expected_slot and n_out == len(out)
        return list(out), 0.0


def run(scheduler, requests):
    for r in requests:
        scheduler.add(r)
    for _ in range(100_000):
        if not scheduler.busy:
            return
        scheduler.step()
    raise AssertionError("the scheduler did not finish")


def assert_no_leak(scheduler):
    assert scheduler.pool.free == scheduler.model.config.blocks


@pytest.mark.parametrize("in_flight", [1, 2, 3])
def test_batch_matches_sequential(in_flight):
    rng = random.Random(0)
    scheduler = Scheduler(FakeModel(blocks=256), in_flight)
    requests = [
        Request([rng.randrange(VOCAB) for _ in range(rng.randint(1, 40))], rng.randint(1, 20))
        for _ in range(30)
    ]
    run(scheduler, requests)
    for r in requests:
        assert r.output == expected(r.prompt, r.max_tokens)
        assert r.finish_reason == "length"
    assert_no_leak(scheduler)


@pytest.mark.parametrize("seed", range(20))
def test_preemption_keeps_outputs_right(seed):
    rng = random.Random(seed)
    model = FakeModel(blocks=17, max_blocks=16, max_tokens=rng.choice([3, 8, 64]))
    scheduler = Scheduler(model, rng.choice([1, 2, 3]))
    prefix = [rng.randrange(VOCAB) for _ in range(12)]
    requests = [
        Request(prefix[: rng.randint(0, 12)] + [rng.randrange(VOCAB)], rng.randint(1, 40))
        for _ in range(15)
    ]
    run(scheduler, requests)
    for r in requests:
        assert r.output == expected(r.prompt, r.max_tokens)
    assert_no_leak(scheduler)


def test_prefix_is_reused():
    model = FakeModel()
    scheduler = Scheduler(model)
    prompt = list(range(33))
    run(scheduler, [Request(prompt, 1)])
    model.fed = 0
    again = Request(prompt + [5], 1)
    run(scheduler, [again])
    assert again.cached_tokens == 32
    assert model.fed == 2
    assert again.output == expected(again.prompt, 1)


def test_stop_token_ends_the_request():
    prompt = [1, 2, 3]
    want = expected(prompt, 10)
    at = next(i for i in range(1, 10) if want[i] not in want[:i])
    r = Request(prompt, 10, stop_ids=frozenset([want[at]]))
    scheduler = Scheduler(FakeModel())
    run(scheduler, [r])
    assert r.output == want[:at] and r.finish_reason == "stop"
    assert_no_leak(scheduler)


def test_cancel_frees_blocks():
    scheduler = Scheduler(FakeModel())
    a, b = Request([1, 2, 3], 30), Request([4, 5, 6], 30)
    scheduler.add(a)
    scheduler.add(b)
    scheduler.step()
    scheduler.cancel(a)
    while scheduler.busy:
        scheduler.step()
    assert a.finish_reason == "cancelled" and b.output == expected(b.prompt, 30)
    assert_no_leak(scheduler)


def test_prompt_does_not_stall_decoding():
    model = FakeModel(max_tokens=8)
    scheduler = Scheduler(model, in_flight=1)
    a = Request([1], 30)
    scheduler.add(a)
    scheduler.step()
    scheduler.add(Request(list(range(60)), 1))
    for _ in range(5):
        before = len(a.output)
        scheduler.step()
        assert len(a.output) == before + 1


def test_limits():
    scheduler = Scheduler(FakeModel())
    for bad in (Request([]), Request([1] * 64), Request([1], 0)):
        with pytest.raises(ValueError):
            scheduler.add(bad)
    r = Request([1] * 60, 1000)
    run(scheduler, [r])
    assert len(r.output) == 4


def test_pool_evicts_the_end_of_a_prefix_first():
    pool = BlockPool(2)
    a, b = pool.allocate(), pool.allocate()
    parent = pool.publish(a, 0, (1,))
    pool.publish(b, parent, (2,))
    pool.release([a, b])
    assert pool.allocate() == b
    assert pool.lookup(0, (1,)) == (a, parent)


def test_cpu_sampling_respects_top_k_and_top_p():
    logits = np.log(np.array([0.5, 0.3, 0.15, 0.05], dtype=np.float32))
    k = Request([1], temperature=1.0, top_k=2, seed=0)
    p = Request([1], temperature=1.0, top_p=0.7, seed=0)
    assert {sample_cpu(logits, k) for _ in range(200)} == {0, 1}
    assert {sample_cpu(logits, p) for _ in range(200)} == {0, 1}
