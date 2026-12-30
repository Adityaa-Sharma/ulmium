"""What the engine makes of a model's config.json. Runs without a GPU."""

import jinja2
import numpy as np
import pytest

from ulmium.engine import (
    Config,
    EngineError,
    attention_kinds,
    delta_gate,
    gemma3_config,
    gpt_oss_config,
    inverse_frequencies,
    router_bits,
    small_gemma_parts,
    state_bytes,
    yarn_scale,
)
from ulmium.text import Generation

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
HYBRID = {  # Qwen3.6-35B-A3B, also with fewer layers
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "hidden_size": 2048,
    "num_hidden_layers": 4,
    "layer_types": ["linear_attention"] * 3 + ["full_attention"],
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10000000.0,
        "partial_rotary_factor": 0.25,
    },
}


def test_gate_of_linear_attention():
    assert not delta_gate({}) and not delta_gate({"output_gate_type": "swish"})
    assert delta_gate({"output_gate_type": "sigmoid"})
    with pytest.raises(EngineError, match="output_gate_type=tanh"):
        delta_gate({"output_gate_type": "tanh"})


def test_templates_that_mark_answers():
    template = "a{% if x %}{%- generation -%} {{ x }} {%- endgeneration -%}{% endif %}c"
    assert jinja2.Environment(extensions=[Generation]).from_string(template).render(x="b") == "abc"


def sizes(kinds):
    return [(k.kv_heads, k.head_dim, k.window, k.shared_values) for k in kinds]


def test_attention_kinds():
    names, kinds, layers = attention_kinds(GEMMA)
    assert names == ["sliding_attention", "full_attention"]
    assert sizes(kinds) == [(8, 256, 1024, 0), (2, 512, 0, 1)]
    assert layers == [0, 0, 0, 0, 0, 1]

    names, kinds, layers = attention_kinds(QWEN | {"num_key_value_heads": 8})
    assert sizes(kinds) == [(8, 128, 0, 0)] and layers == [0, 0, 0]

    names, kinds, layers = attention_kinds(HYBRID)
    assert names == ["full_attention"] and sizes(kinds) == [(2, 256, 0, 0)]
    assert layers == [-1, -1, -1, 0]  # linear attention has no sizes of this kind


@pytest.mark.parametrize(
    "change",
    [
        {"layer_types": ["full_attention"]},
        {"layer_types": ["linear_attention"] * 3},  # nothing else is not supported
        {"rope_parameters": {"partial_rotary_factor": 0.01}},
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
    # Here the ones that are rotated together lie next to each other, in the first quarter.
    part = inverse_frequencies(HYBRID, 256, "full_attention")
    np.testing.assert_allclose(part[:32], 10000000.0 ** (-np.arange(32) / 32), rtol=1e-6)
    assert not part[32:].any()
    assert [attention_kinds(c)[1][0].rotary for c in (HYBRID, QWEN)] == [64, 128]
    assert [k.rotary for k in attention_kinds(GEMMA)[1]] == [256, 512]


def test_small_gemma_parts():
    """What the config of Gemma 4 E2B says, with fewer layers."""
    cfg = {
        "vocab_size": 512,
        "intermediate_size": 6144,
        "hidden_size_per_layer_input": 256,
        "num_kv_shared_layers": 3,
        "use_double_wide_mlp": True,
    }
    want = {"shared": 3, "shared_hidden": 12288, "layer_input": 256}
    assert small_gemma_parts(cfg, [0, 1, 0, 1, 0]) == want
    assert small_gemma_parts(cfg | {"use_double_wide_mlp": False}, [0, 1, 0, 1, 0]) == want | {
        "shared_hidden": 6144
    }
    assert small_gemma_parts({"num_kv_shared_layers": 0}, [0, 1]) == {}
    with pytest.raises(EngineError, match="share"):  # nobody has a cache of kind 1
        small_gemma_parts(cfg, [0, 0, 0, 1, 0])
    with pytest.raises(EngineError, match="share"):
        small_gemma_parts(cfg, [0, 1, 0])
    for change in (
        {"enable_moe_block": True},
        {"hidden_size_per_layer_input": 100},
        {"hidden_size_per_layer_input": None},
        {"num_kv_shared_layers": None},
        {"vocab_size_per_layer_input": 256},
    ):
        with pytest.raises(EngineError, match="not supported"):
            small_gemma_parts(cfg | change, [0, 1, 0, 1, 0])


def test_gemma3_config():
    """All that the config of a Gemma 3 12B checkpoint says about attention."""
    cfg = gemma3_config(
        {
            "hidden_size": 3840,
            "num_attention_heads": 16,
            "num_hidden_layers": 12,
            "num_key_value_heads": 8,
            "rope_scaling": {"factor": 8.0, "rope_type": "linear"},
            "sliding_window": 1024,
        }
    )
    names, kinds, layers = attention_kinds(cfg)
    assert names == ["sliding_attention", "full_attention"]
    assert sizes(kinds) == [(8, 256, 1024, 0), (8, 256, 0, 0)]
    assert layers == [0, 0, 0, 0, 0, 1] * 2
    powers = -np.arange(128) / 128
    sliding, full = (inverse_frequencies(cfg, 256, name) for name in names)
    np.testing.assert_allclose(sliding, 10000.0**powers, rtol=1e-6)
    np.testing.assert_allclose(full, 1000000.0**powers / 8, rtol=1e-6)
    assert cfg["vocab_size"] == 262208 and cfg["query_pre_attn_scalar"] == 256
    # Without scaling, as in the 1B model, and with everything written out, as newer files do.
    assert inverse_frequencies(gemma3_config({"num_hidden_layers": 1}), 256, names[1])[0] == 1
    assert gemma3_config(cfg)["rope_parameters"] == cfg["rope_parameters"]


def test_state_bytes():
    """128 x 128 numbers per head, the inputs of the last 11 tokens, and for up to 23 tokens
    a key, corrections and a number per head, for every layer."""
    c = Config(delta_keys=16, delta_values=32)
    notes = 23 * (16 * 128 + 32 * 128 + 32)
    assert state_bytes(c, 30) == 30 * (2 * 11 * 64 * 128 + 4 * (32 * 128 * 128 + notes))


def test_router_bits():
    model = {"bits": 4, "group_size": 64}
    router = {"bits": 8, "group_size": 64}
    names = [f"model.layers.{i}.mlp.gate" for i in range(3)]
    assert router_bits(model) == 4
    assert router_bits(model | dict.fromkeys(names, router)) == 8
    shared = [name.replace("gate", "shared_expert_gate") for name in names]
    assert router_bits(model | dict.fromkeys(names + shared, router)) == 8
    for others in (
        {names[0]: router, "lm_head": router},
        {names[0]: router | {"bits": 6}},
        {names[0]: router | {"group_size": 32}},
        {names[0]: router, names[1]: router | {"bits": 4}},
    ):
        with pytest.raises(EngineError):
            router_bits(model | others)


GPT_OSS = {
    "num_local_experts": 32,
    "intermediate_size": 2880,
    "quantization": {
        "group_size": 32,
        "bits": 4,
        "mode": "mxfp4",
        "lm_head": {"group_size": 64, "bits": 8, "mode": "affine"},
        "model.layers.0.mlp.router": {"group_size": 64, "bits": 8},  # which means affine
    },
}


def test_gpt_oss():
    cfg, quant = gpt_oss_config(GPT_OSS)
    assert cfg["num_experts"] == 32 and cfg["moe_intermediate_size"] == 2880
    assert quant == {"group_size": 64, "bits": 8, "mode": "affine"}


@pytest.mark.parametrize(
    "change",
    [
        {"swiglu_limit": 5.0},
        {"attention_bias": False},
        {"hidden_act": "gelu"},
        {"quantization": {"group_size": 64, "bits": 4}},
        {"quantization": GPT_OSS["quantization"] | {"lm_head": {"group_size": 64, "bits": 4}}},
    ],
)
def test_other_gpt_oss_is_refused(change):
    with pytest.raises(EngineError):
        gpt_oss_config(GPT_OSS | change)


def test_yarn():
    """Compares with the formula of the paper, as the tests of the engine use its frequencies."""
    rope = {
        "rope_type": "yarn",
        "factor": 32.0,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "original_max_position_embeddings": 4096,
        "truncate": False,
    }
    cfg = {"rope_theta": 150000, "rope_scaling": rope}
    plain = 150000.0 ** (-np.arange(0, 64, 2) / 64)
    low, high = (64 * np.log(4096 / (2 * np.pi * t)) / (2 * np.log(150000)) for t in (32, 1))
    slow = np.clip((np.arange(32) - low) / (high - low), 0, 1)
    np.testing.assert_allclose(
        inverse_frequencies(cfg, 64), plain * (1 - slow) + plain / 32 * slow, rtol=1e-6
    )
    assert yarn_scale(cfg) == pytest.approx(1.3465736)
    with pytest.raises(EngineError):
        yarn_scale({"rope_theta": 150000, "rope_scaling": rope | {"mscale": 1.0}})
