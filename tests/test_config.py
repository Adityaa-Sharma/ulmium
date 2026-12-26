"""What the engine makes of a model's config.json. Runs without a GPU."""

import numpy as np
import pytest

from ulmium.engine import EngineError, attention_kinds, inverse_frequencies, router_bits

GEMMA = {  # the attention of Gemma 4 26B-A4B, with fewer layers
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 256,
    "num_global_key_value_heads": 2,
    "global_head_dim": 512,
    "attention_k_eq_v": True,
    "sliding_window": 1024,
    "num_hidden_layers": 6,
    "layer_types": ["sliding_attention"] * 5 + ["full_attention"],
    "rope_parameters": {
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        "full_attention": {
            "rope_type": "proportional",
            "rope_theta": 1000000.0,
            "partial_rotary_factor": 0.25,
        },
    },
}
QWEN = {"num_attention_heads": 32, "hidden_size": 4096, "num_hidden_layers": 3}


def sizes(kinds):
    return [(k.kv_heads, k.head_dim, k.window, k.shared_values) for k in kinds]


def test_attention_kinds():
    names, kinds, layers = attention_kinds(GEMMA)
    assert names == ["sliding_attention", "full_attention"]
    assert sizes(kinds) == [(8, 256, 1024, 0), (2, 512, 0, 1)]
    assert layers == [0, 0, 0, 0, 0, 1]

    names, kinds, layers = attention_kinds(QWEN | {"num_key_value_heads": 8})
    assert sizes(kinds) == [(8, 128, 0, 0)] and layers == [0, 0, 0]


@pytest.mark.parametrize(
    "change",
    [
        {"layer_types": ["full_attention"]},
        {"layer_types": ["linear_attention"] * 3},
        {"layer_types": ["sliding_attention"] * 3},  # without a window
        {"num_key_value_heads": 5},
        {"head_dim": 100},
    ],
)
def test_other_attention_is_refused(change):
    with pytest.raises(EngineError):
        attention_kinds(QWEN | change)


def test_rotary_frequencies():
    sliding = inverse_frequencies(GEMMA, 256, "sliding_attention")
    np.testing.assert_allclose(sliding, 10000.0 ** (-np.arange(128) / 128), rtol=1e-6)
    full = inverse_frequencies(GEMMA, 512, "full_attention")
    np.testing.assert_allclose(full[:64], 1000000.0 ** (-np.arange(64) / 256), rtol=1e-6)
    assert not full[64:].any()  # the other elements of a head are not rotated


def test_router_bits():
    model = {"bits": 4, "group_size": 64}
    router = {"bits": 8, "group_size": 64}
    names = [f"model.layers.{i}.mlp.gate" for i in range(3)]
    assert router_bits(model) == 4
    assert router_bits(model | dict.fromkeys(names, router)) == 8
    for others in (
        {names[0]: router, "lm_head": router},
        {names[0]: router | {"bits": 6}},
        {names[0]: router | {"group_size": 32}},
        {names[0]: router, names[1]: router | {"bits": 4}},
    ):
        with pytest.raises(EngineError):
            router_bits(model | others)
