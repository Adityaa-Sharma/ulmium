"""Writes the small random towers of test_vision.py as mmproj files, as the converter of llama.cpp
does it, and checks that they do the same as in MLX format."""

import json
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import test_gguf
import test_vision as towers
from test_gguf import F32, TYPES, write
from ulmium import mmproj, vision
from ulmium.diffusion import Checkpoint
from ulmium.engine import EngineError
from ulmium.llm import LLM
from ulmium.mmproj import Projector
from ulmium.vision import Ears, Grid, Patches, Picture, Pixtral, Siglip, Sound, Speech, Tower

mac = pytest.mark.skipif(sys.platform != "darwin", reason="needs Metal")

TOKENS = ["<pad>", "<start_of_image>", "<image_soft_token>", "<end_of_image>", "[IMG]"]
TOKENS += [
    "<|image_pad|>",
    "<|image>",
    "<|image|>",
    "<image|>",
    "<|audio>",
    "<|audio|>",
    "<audio|>",
]


class SmallEars(towers.SmallEars):
    WINDOW, TAPS = 12, 5  # the files do not have the first, so it must be that of the real models


def swap_columns(a, patch):
    """From the colors of each pixel to all pixels of each color."""
    return np.moveaxis(a.reshape(-1, patch, patch, 3), -1, 1).reshape(a.shape)


def permuted(a, heads):
    """What LlamaModel.permute does."""
    return a.reshape(heads, 2, -1, a.shape[1]).swapaxes(1, 2).reshape(a.shape)


def converted(name, a, config):
    """The names and tensors in GGUF of one in MLX."""
    v = config.get("vision_config", {})
    layer = re.search(r"\.(?:layers|blocks)\.(\d+)\.(.*)$", name)
    if a.ndim == 4 and "vision" in name:  # patches
        a = np.moveaxis(a, -1, 1)
    if not layer:
        if name.endswith("patch_embed.proj.weight"):
            a = np.moveaxis(a, -1, 1)
            return {"v.patch_embd.weight": a[:, :, 0], "v.patch_embd.weight.1": a[:, :, 1]}
        if name.endswith("input_proj.weight"):
            return {"v.patch_embd.weight": np.moveaxis(a.reshape(len(a), 16, 16, 3), -1, 1)}
        if name.endswith("mm_soft_emb_norm.weight"):
            return {"mm.soft_emb_norm.weight": a + 1}
        if re.search(r"patch_dense.weight|patch_ln1", name):
            a = swap_columns(a, v["model_patch_size"])
        if name.endswith("pos_embedding"):
            a = a.swapaxes(0, 1)
        if a.ndim == 4 and "subsample" in name:
            a = np.moveaxis(a, -1, 1)
        for old, new in [
            (r".*patch_embedding\.", "v.patch_embd."),
            (r".*patch_embed\.proj\.", "v.patch_embd."),
            (r".*patch_conv\.", "v.patch_embd."),
            (r".*patch_dense\.", "v.patch_embd."),
            (r".*(position_embedding|pos_embed)\.weight", "v.position_embd.weight"),
            (r".*(position_embedding_table|pos_embedding)", "v.position_embd.weight"),
            (r".*post_layernorm\.", "v.post_ln."),
            (r".*merger\.norm\.", "v.post_ln."),
            (r".*merger\.linear_fc1\.", "mm.0."),
            (r".*merger\.linear_fc2\.", "mm.2."),
            (r".*ln_pre\.", "v.pre_ln."),
            (r".*projector\.norm\.", "mm.input_norm."),
            (r".*merging_layer\.", "mm.patch_merger."),
            (r".*projector\.linear_(\d)\.", r"mm.\1."),
            (r".*mm_input_projection_weight", "mm.input_projection.weight"),
            (r"embed_vision\.embedding_projection\.", "mm.input_projection."),
            (r"embed_audio\.embedding_projection\.", "mm.a.input_projection."),
            (r"vision_tower\.std_", "v.std_"),
            (r".*patch_ln([12])\.", r"v.patch_norm.\1."),
            (r".*pos_norm\.", "v.patch_norm.3."),
            (r".*layer(\d)\.conv\.", r"a.conv1d.\1."),
            (r".*layer(\d)\.norm\.", r"a.conv1d.\1.norm."),
            (r".*input_proj_linear\.", "a.input_projection."),
            (r".*output_proj\.", "a.pre_encode.out."),
        ]:
            theirs, count = re.subn("^" + old, new, name)
            if count:
                return {theirs: a}
        raise AssertionError(name)
    i, rest = layer.groups()
    rest = rest.replace(".linear.", ".")
    part, _, end = rest.rpartition(".")
    if rest.endswith("per_dim_scale"):
        return {f"a.blk.{i}.per_dim_scale.weight": np.logaddexp(0, a)}
    if name.startswith("audio"):
        names = {
            "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
            "self_attn.post": "attn_out", "self_attn.relative_k_proj": "attn_k_rel",
            "lconv1d.linear_start": "conv_pw1", "lconv1d.linear_end": "conv_pw2",
            "lconv1d.depthwise_conv1d": "conv_dw", "lconv1d.pre_layer_norm": "conv_norm",
            "lconv1d.conv_norm": "norm_conv", "norm_pre_attn": "attn_pre_norm",
            "norm_post_attn": "attn_post_norm", "norm_out": "ln2",
        }  # fmt: skip
        for x, after in (("1", ""), ("2", "_1")):
            names |= {
                f"feed_forward{x}.ffw_layer_1": "ffn_up" + after,
                f"feed_forward{x}.ffw_layer_2": "ffn_down" + after,
                f"feed_forward{x}.pre_layer_norm": "ffn_norm" + after,
                f"feed_forward{x}.post_layer_norm": "ffn_post_norm" + after,
            }
        if "depthwise" in part:
            a = a.reshape(len(a), -1)
        return {f"a.blk.{i}.{names[part]}.{end}": a.reshape(a.shape or 1)}
    names = {
        "attn.qkv": "attn_qkv", "attn.proj": "attn_out", "mlp.linear_fc1": "ffn_up",
        "mlp.linear_fc2": "ffn_down", "norm1": "ln1", "norm2": "ln2", "mlp.fc1": "ffn_up",
        "mlp.fc2": "ffn_down", "layer_norm1": "ln1", "layer_norm2": "ln2",
        "self_attn.out_proj": "attn_out", "self_attn.o_proj": "attn_out",
        "attention.o_proj": "attn_out", "self_attn.q_norm": "attn_q_norm",
        "self_attn.k_norm": "attn_k_norm", "input_layernorm": "ln1",
        "post_attention_layernorm": "attn_post_norm", "pre_feedforward_layernorm": "ln2",
        "post_feedforward_layernorm": "ffn_post_norm", "attention_norm": "ln1", "ffn_norm": "ln2",
    }  # fmt: skip
    for x in "qkv":
        names |= {f"self_attn.{x}_proj": f"attn_{x}", f"attention.{x}_proj": f"attn_{x}"}
    for x in ("gate", "up", "down"):
        names |= {f"mlp.{x}_proj": f"ffn_{x}", f"feed_forward.{x}_proj": f"ffn_{x}"}
    if part in ("attention.q_proj", "attention.k_proj"):
        a = permuted(a, v["num_attention_heads"])
    return {f"v.blk.{i}.{names[part]}.{end}": a.reshape(a.shape or 1)}


KINDS = {"gemma3": "gemma3", "mistral3": "pixtral", "qwen3_5": "qwen3vl_merger"}
ARCHITECTURES = {"gemma3": "gemma3", "mistral3": "llama", "qwen3_5": "qwen35"}


def settings_of(config, text):
    v, a = config.get("vision_config"), config.get("audio_config")
    kind, found = config["model_type"], {"general.architecture": "clip"}
    if v:
        patch = v.get("patch_size", 16)
        side = v.get("image_size") or int(v.get("num_position_embeddings", 196) ** 0.5) * patch
        found |= {
            "clip.has_vision_encoder": True,
            "clip.vision.projection_dim": text,
            "clip.vision.embedding_length": v.get("hidden_size") or v["mm_embed_dim"],
            "clip.vision.attention.head_count": v.get("num_heads")
            or v.get("num_attention_heads", 1),
            "clip.vision.feed_forward_length": v.get("intermediate_size", 0),
            "clip.vision.block_count": v.get("depth") or v.get("num_hidden_layers", 0),
            "clip.vision.patch_size": patch,
            "clip.vision.image_size": side,
        }
        if kind in ("mistral3", "qwen3_5"):
            found["clip.vision.spatial_merge_size"] = 2
        if kind == "gemma3":
            pool = side // patch // int(config["mm_tokens_per_image"] ** 0.5)
            found["clip.vision.projector.scale_factor"] = pool
        if kind in KINDS:
            found["clip.projector_type"] = KINDS[kind]
        else:
            found["clip.vision.projector_type"] = "gemma4uv" if "unified" in kind else "gemma4v"
    if a:
        found |= {
            "clip.has_audio_encoder": True,
            "clip.audio.projection_dim": text,
            "clip.audio.projector_type": "gemma4ua" if "unified" in kind else "gemma4a",
            "clip.audio.embedding_length": a.get("hidden_size", 640),
            "clip.audio.attention.head_count": a.get("num_attention_heads", 1),
            "clip.audio.feed_forward_length": 4 * a.get("hidden_size", 0),
            "clip.audio.block_count": a.get("num_hidden_layers", 0),
        }
    return found


def convert(folder, text, kind="BF16", change=None):
    """Turns the MLX files in a folder into an mmproj file next to them. What the MLX files have in
    4 bits is stored as 32-bit floats, like everything that has fewer than two dimensions."""
    config = json.loads((folder / "config.json").read_text())
    c, tensors = Checkpoint(folder), {}
    for name in c.tensors:
        plain = name.removesuffix(".weight")
        if name.endswith((".scales", ".biases")):
            continue
        if c.quantized(plain):
            inputs = c.shape(plain + ".scales")[1] * 64
            a, stored = vision.matrix(c, plain, inputs), "F32"
        else:
            a = c.read(name).astype(np.float32)
            stored = kind if a.ndim > 1 else "F32"
        for theirs, b in converted(name, a, config).items():
            own = "F16" if stored == "Q8_0" and b.shape[-1] % 32 else stored
            if own == "F32":
                raw = np.ascontiguousarray(b, np.float32).tobytes()
            elif own == "BF16":
                raw = towers.to_bfloat(b).tobytes()
            elif own == "F16":
                raw = b.astype(np.float16).tobytes()
            else:
                raw = eight_bits(b)
            assert theirs not in tensors
            tensors[theirs] = TYPES[own], b.shape[::-1], raw
    settings = settings_of(config, text)
    if change:
        change(settings, tensors)
    return write(folder / "mmproj-test.gguf", settings, tensors)


def eight_bits(a):
    blocks = a.reshape(-1, 32)
    scales = (np.abs(blocks).max(1) / 127).astype(np.float16)
    out = np.empty(len(blocks), [("scale", "<f2"), ("weights", "i1", 32)])
    out["scale"], out["weights"] = scales, np.round(blocks / scales.astype(np.float32)[:, None])
    return out.tobytes()


def model_of(kind, text, tokens=TOKENS):
    """What a Projector needs to know of the language model."""
    kind = ARCHITECTURES.get(kind, "gemma4")
    config = {"hidden_size": text, "rope_parameters": {}, "rms_norm_eps": 1e-5}
    return SimpleNamespace(
        kind=kind,
        path="model.gguf",
        settings={"tokenizer.ggml.tokens": tokens},
        get=lambda name, default=None: default,
        config=lambda: json.loads(json.dumps(config)),
    )


# For each family: the class, how to make the small one, the size of the vectors, and pictures.
VISION = {
    "gemma4": (Tower, lambda f, kind: towers.Small(f, 8, 72, 1100, kind), 96, (16, 3, 40)),
    "gemma4-small": (
        Tower,
        lambda f, kind: towers.Small(f, 3, 64, 300, kind, clips=True),
        96,
        (16, 3, 40),
    ),
    "gemma3": (
        Siglip,
        lambda f, kind: towers.SmallSiglip(f, 4, 64, 1100, kind),
        96,
        (14, 2, 64, 224),
    ),
    "qwen": (Grid, lambda f, kind: towers.SmallGrid(f, 4, 64, 300, kind), 96, (16, 2, 80, None, 4)),
    "mistral": (
        Pixtral,
        lambda f, kind: towers.SmallPixtral(f, 4, 64, 320, kind),
        128,
        (14, 2, 80, None, 0, 1540),
    ),
}


def tower_pair(folder, family, tensor, kind="BF16"):
    make, small, text, sizes = VISION[family]
    small(folder, "BF16")
    projector = Projector(convert(folder, text, kind), model_of(json.loads(
        (folder / "config.json").read_text())["model_type"], text))  # fmt: skip
    options = {"most": 80} if make in (Grid, Pixtral) else {}
    pair = [make(path, tensor, **options) for path in (folder, projector)]
    if tensor and not pair[0].tensor:
        pytest.skip("needs a GPU with neural accelerators")
    return pair, sizes


@mac
@pytest.mark.parametrize("tensor", [True, False])
@pytest.mark.parametrize("family", VISION)
def test_images(tmp_path, family, tensor):
    try:
        towers.Gpu()
    except towers.GpuError as e:
        pytest.skip(str(e))
    (mlx, gguf), sizes = tower_pair(tmp_path, family, tensor)
    for width, height in [(280, 224), (100, 300)]:
        picture = Picture(towers.picture_of(width, height), *sizes)
        want, got = mlx.encode(picture), gguf.encode(picture)
        assert np.isfinite(want).all() and np.abs(want).max() > 0
        assert np.array_equal(got, want)


@mac
@pytest.mark.parametrize("kind, most", [("F16", 0.01), ("F32", 0.01), ("Q8_0", 0.05)])
@pytest.mark.parametrize("family", VISION)
def test_other_types(tmp_path, family, kind, most):
    try:
        towers.Gpu()
    except towers.GpuError as e:
        pytest.skip(str(e))
    (mlx, gguf), sizes = tower_pair(tmp_path, family, False, kind)
    picture = Picture(towers.picture_of(280, 224), *sizes)
    assert towers.difference(gguf.encode(picture), mlx.encode(picture)) < most


@mac
@pytest.mark.parametrize("tensor", [True, False])
@pytest.mark.parametrize("clips", [True, False])
def test_sound(tmp_path, clips, tensor):
    try:
        towers.Gpu()
    except towers.GpuError as e:
        pytest.skip(str(e))
    SmallEars(tmp_path, 2, 64, clips=clips)
    projector = Projector(convert(tmp_path, 96), model_of("gemma4", 96))
    mlx, gguf = (Ears(path, tensor=tensor) for path in (tmp_path, projector))
    if tensor and not mlx.tensor:
        pytest.skip("needs a GPU with neural accelerators")
    sound = Speech(np.random.default_rng(5).normal(0, 0.1, 30001))
    want, got = mlx.hear(sound), gguf.hear(sound)
    # The file has softplus() of one vector, so that is not the same to the last bit.
    assert np.abs(want).max() > 0 and towers.difference(got, want) < 0.002


def test_without_a_tower(tmp_path):
    """Gemma 4 12B, which needs no GPU for this."""
    towers.SmallPatches(tmp_path, 4)
    projector = Projector(convert(tmp_path, 192), model_of("gemma4_unified", 192))
    mlx, gguf = Patches(tmp_path), Patches(projector)
    picture = Picture(towers.picture_of(48 * 8, 48 * 5), 48, 1, 40)
    assert np.array_equal(gguf.encode(picture), mlx.encode(picture))
    sound = Sound(np.random.default_rng(0).uniform(-0.1, 0.1, 1500).astype(np.float32), 640)
    assert np.array_equal(gguf.hear(sound), mlx.hear(sound))
    c = projector.config
    assert vision.unsupported(c) is None and vision.deaf(c) is None
    assert [c[x + "_token_id"] for x in ("boi", "image", "eoi")] == [6, 7, 8]
    assert [c[x + "_token_id"] for x in ("boa", "audio", "eoa")] == [9, 10, 11]


def test_images_and_sound_in_one_file(tmp_path):
    (tmp_path / "see").mkdir()
    (tmp_path / "hear").mkdir()
    towers.Small(tmp_path / "see", 3, 64, 300, clips=True)
    SmallEars(tmp_path / "hear", 2, 64)
    found = {}, {}

    def keep(settings, tensors):
        found[0].update(settings)
        found[1].update(tensors)

    convert(tmp_path / "see", 96, change=keep)
    convert(tmp_path / "hear", 96, change=keep)
    both = Projector(write(tmp_path / "mmproj.gguf", *found), model_of("gemma4", 96))
    assert vision.unsupported(both.config) is None and vision.deaf(both.config) is None
    apart = sum(vision.tower_bytes(tmp_path / x) for x in ("see", "hear"))
    assert vision.tower_bytes(both) >= apart  # an image can have more tokens here


@pytest.mark.parametrize("text, whole", [(1536, None), (2560, None), (2816, "vision")])
def test_which_tokens_see_those_after_them(tmp_path, text, whole):
    towers.Small(tmp_path, 1, 64, 256, layers=1, text=text)
    config = Projector(convert(tmp_path, text), model_of("gemma4", text)).config
    assert config["text_config"].get("use_bidirectional_attention") == whole


def test_swapped_matrices(tmp_path):
    """Older files of Gemma 3 have two matrices of each layer the other way around."""
    towers.SmallSiglip(tmp_path, 2, 64, 256)
    want = Checkpoint(tmp_path)

    def swap(settings, tensors):
        for name in [n for n in tensors if "ffn_up" in n]:
            other = name.replace("up", "down")
            tensors[name], tensors[other] = tensors[other], tensors[name]

    got = Projector(convert(tmp_path, 96, change=swap), model_of("gemma3", 96))
    name = "vision_tower.vision_model.encoder.layers.3.mlp.fc1."
    for x in ("weight", "bias"):
        assert np.array_equal(got.read(name + x), want.read(name + x))
    # Some files of the language model do not have this token.
    assert got.config["image_token_id"] == 2
    tokens = [t for t in TOKENS if t != "<image_soft_token>"]
    got = Projector(tmp_path / "mmproj-test.gguf", model_of("gemma3", 96, tokens))
    assert got.config["image_token_id"] == 0


# Files that do not fit


def broken(tmp_path, change, family="qwen"):
    _, small, text, _ = VISION[family]
    small(tmp_path, "BF16")
    kind = json.loads((tmp_path / "config.json").read_text())["model_type"]
    return Projector(convert(tmp_path, text, change=change), model_of(kind, text))


def set_to(**values):
    def change(settings, tensors):
        settings.update({"clip." + k.replace("__", "."): v for k, v in values.items()})

    return change


def shaped(name, shape, kind=F32):
    def change(settings, tensors):
        tensors[name] = kind, shape, bytes(int(np.prod(shape)) * 4)

    return change


@pytest.mark.parametrize(
    "change, reason",
    [
        (set_to(projector_type="ultravox"), "projector of type 'ultravox'"),
        (set_to(projector_type="gemma3"), "belongs to another model: it is for gemma3"),
        (set_to(vision__projection_dim=128), "vectors with 128 numbers.* has 96"),
        (set_to(vision__attention__head_count=7), "7 heads for 256"),
        (set_to(vision__attention__head_count=0), "has 0 for clip.vision.attention.head_count"),
        (set_to(vision__patch_size="x"), "has x for clip.vision.patch_size"),
        (set_to(vision__block_count=6), "has no v.blk.5.attn_qkv.weight"),
        (set_to(vision__block_count=1 << 30), "clip.vision.block_count"),
        (set_to(vision__spatial_merge_size=4), "merges 4 patches"),
        (set_to(vision__is_deepstack_layers=[False, True]), "Qwen3-VL"),
        (set_to(has_vision_encoder=False), "no part for images or sound"),
        (shaped("v.post_ln.bias", (128,)), "v.post_ln.bias .* has the shape"),
        (shaped("v.blk.0.attn_out.weight", (256 * 256,)), "has the shape"),
        (shaped("mm.0.bias", (1024,), test_gguf.TYPES["Q4_0"]), "Files with BF16, F16"),
        (lambda settings, tensors: tensors.pop("v.patch_embd.weight.1"), "no v.patch_embd.weight.1"),
        (lambda settings, tensors: settings.pop("clip.vision.block_count"), "no clip.vision.block"),
    ],
)  # fmt: skip
def test_files_that_do_not_fit(tmp_path, change, reason):
    with pytest.raises(EngineError, match=reason):
        broken(tmp_path, change)


def test_damaged_files(tmp_path):
    towers.SmallGrid(tmp_path, 2, 64, 256)
    path, model = convert(tmp_path, 96), model_of("qwen3_5", 96)
    whole = path.read_bytes()
    for size in (0, 3, 10, 200, 3000, len(whole) // 2, len(whole) - 40):
        path.write_bytes(whole[:size])
        with pytest.raises(EngineError, match="damaged|not a GGUF file"):
            Projector(path, model)
    # Whatever is wrong with the first part, it is an error of ours.
    rng = np.random.default_rng(0)
    for _ in range(300):
        bad = bytearray(whole)
        for at in rng.integers(0, 6000, 3):
            bad[at] = rng.integers(0, 256)
        path.write_bytes(bad)
        try:
            Projector(path, model)
        except EngineError:
            pass
    with pytest.raises(EngineError, match="cannot read"):
        Projector(tmp_path / "none.gguf", model)
    with pytest.raises(EngineError, match="but a model of its own"):
        Projector(test_gguf.tiny(tmp_path / "a.gguf"), model)
    path.write_bytes(whole)
    with pytest.raises(EngineError, match="has no tokens for images"):
        Projector(path, model_of("qwen3_5", 96, ["a"]))
    with pytest.raises(EngineError, match="has no tokens for images"):
        Projector(path, model_of("qwen3_5", 96, []))


# Which file


def test_choose():
    names = ["m-Q4_0.gguf", "mmproj-F32.gguf", "mmproj-F16.gguf", "mmproj-BF16.gguf"]
    assert mmproj.choose(names) == "mmproj-BF16.gguf"
    assert mmproj.choose(names[:3]) == "mmproj-F16.gguf"
    assert mmproj.choose(names, "F16") == "mmproj-F16.gguf"
    assert mmproj.choose(names, "mmproj-F32.gguf") == "mmproj-F32.gguf"
    assert mmproj.choose(["a/mmproj-model-f16.gguf"], "F16") == "a/mmproj-model-f16.gguf"
    assert mmproj.choose(["x-mmproj.gguf"]) == "x-mmproj.gguf"
    assert mmproj.choose(names, "Q8_0") is None and mmproj.choose(names[:1]) is None


def test_find(tmp_path, monkeypatch):
    model = tmp_path / "snapshots" / "1a" / "BF16" / "m-00001-of-00002.gguf"
    model.parent.mkdir(parents=True)
    assert mmproj.find(None, model) is None
    above = model.parent.parent / "mmproj-F16.gguf"  # large models are in a folder of their own
    above.touch()
    assert mmproj.find(None, model) == above
    beside = model.parent / "mmproj-F16.gguf"
    beside.touch()
    assert mmproj.find(None, model) == beside
    assert mmproj.find(str(above), model) == mmproj.find(str(above.parent), model) == above
    with pytest.raises(EngineError, match="no file"):
        mmproj.find(str(tmp_path / "none.gguf"), model)
    with pytest.raises(EngineError, match="has no mmproj file"):
        mmproj.find(str(tmp_path), model)

    import huggingface_hub

    asked = []

    class Api:
        def list_repo_files(self, name):
            return ["m-Q4_0.gguf", "mmproj-BF16.gguf", "mmproj-F16.gguf"]

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a: asked.append(a) or "x")
    mmproj.find("a/b", model)
    mmproj.find("a/b:F16", model)
    assert asked == [("a/b", "mmproj-BF16.gguf"), ("a/b", "mmproj-F16.gguf")]
    with pytest.raises(EngineError, match="like 'F64'"):
        mmproj.find("a/b:F64", model)

    def offline(self, name):
        raise ConnectionError("offline")

    monkeypatch.setattr(Api, "list_repo_files", offline)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path))
    with pytest.raises(ConnectionError):
        mmproj.find("a/b", model)
    here = tmp_path / "models--a--b" / "snapshots" / "2b" / "mmproj-F16.gguf"
    here.parent.mkdir(parents=True)
    here.touch()
    assert mmproj.find("a/b", model) == here


@mac
def test_chat(tmp_path, monkeypatch):
    """From two files to an answer about an image."""
    _, writer = test_gguf.make(tmp_path, "hybrid", monkeypatch)
    template = (
        "{% for m in messages %}{% if m.content is string %}{{ m.content }}{% else %}"
        "{% for p in m.content %}{% if p.type == 'image' %}<|image_pad|>{% else %}{{ p.text }}"
        "{% endif %}{% endfor %}{% endif %}{% endfor %}"
    )
    tokens = test_gguf.BYTES["tokenizer.ggml.tokens"].copy()
    kinds = test_gguf.BYTES["tokenizer.ggml.token_type"].copy()
    tokens[254], kinds[254] = "<|image_pad|>", 3
    own = {"tokenizer.ggml.tokens": tokens, "tokenizer.ggml.token_type": kinds}
    own["tokenizer.chat_template"] = template
    file = write(tmp_path / "model.gguf", writer.settings | test_gguf.BYTES | own, writer.tensors)
    options = {"max_context": 256, "max_seqs": 8, "max_tokens": 128, "kv_gb": 0.05}

    def ask(llm, image=None):
        parts = [{"type": "text", "text": "What is this?"}]
        if image is not None:
            parts.insert(0, {"type": "image", "image": image})
        return llm.chat([{"role": "user", "content": parts}], max_tokens=12)

    images = [towers.picture_of(256, 256, seed) for seed in range(3)]
    try:
        alone = LLM(str(file), **options)
    except towers.GpuError as e:
        pytest.skip(str(e))
    plain = ask(alone)
    with pytest.raises(ValueError, match="needs another file.*--mmproj"):
        ask(alone, images[0])
    alone.model.close()

    other = tmp_path / "other"
    other.mkdir()
    towers.SmallGrid(other, 2, 64, 256, text=256)
    beside = tmp_path / "mmproj-BF16.gguf"
    named = convert(other, 256)
    first = LLM(str(file), mmproj=str(named), **options)
    answers = [ask(first, image) for image in images]
    assert first.model.can_see and first.model.tower_bytes and ask(first) == plain
    asked, media = vision.take_media(
        [{"role": "user", "content": [{"type": "image", "image": images[0]}]}], local=True
    )
    _, (insert,) = first.senses.read(first.text, asked, media)
    want = Grid(other, first.model.config.tensor, 1024).encode(
        Picture(images[0], 16, 2, 1024, None, vision.LEAST_TOKENS)
    )
    assert np.array_equal(insert.vectors, first.model.stored(want))
    first.model.close()

    beside.write_bytes(named.read_bytes())
    second = LLM(str(file), **options)
    assert [ask(second, image) for image in images] == answers
    second.model.close()

    # Text works without a good file, unless someone asked for that one.
    beside.write_bytes(b"GGUF")
    third = LLM(str(file), **options)
    assert ask(third) == plain
    with pytest.raises(ValueError, match="damaged"):
        ask(third, images[0])
    third.model.close()
    with pytest.raises(EngineError, match="damaged"):
        LLM(str(file), mmproj=str(beside), **options)
    off = LLM(str(file), mmproj=str(named), image_tokens=0, **options)
    with pytest.raises(ValueError, match="turned off"):
        ask(off, images[0])
    off.model.close()
