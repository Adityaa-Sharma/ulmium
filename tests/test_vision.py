"""Checks the image tower against a plain NumPy version of it."""

import base64
import io
import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from starlette.testclient import TestClient
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from test_scheduler import DIM, FakeModel, expected
from ulmium import vision
from ulmium.gpu import Gpu, GpuError
from ulmium.scheduler import Scheduler
from ulmium.server import create_app
from ulmium.text import Text
from ulmium.vision import (
    Eyes,
    ImageError,
    Picture,
    Tower,
    fit,
    open_image,
    take_images,
    unsupported,
)

mac = pytest.mark.skipif(sys.platform != "darwin", reason="needs Metal")
EPS = 1e-6


def picture_of(width, height, seed=0):
    pixels = np.random.default_rng(seed).integers(0, 256, (height, width, 3), np.uint8)
    return Image.fromarray(pixels)


def png(image, kind="PNG", **options):
    f = io.BytesIO()
    image.save(f, kind, **options)
    return f.getvalue()


# ---------------------------------------------------------------- reading images


def test_fit_keeps_the_shape():
    assert fit(1000, 1000, 48, 280) == (768, 768)
    assert fit(1920, 1080, 48, 280) == (1056, 576)
    assert fit(10, 10, 48, 280) == (768, 768)  # small images grow
    assert fit(10000, 10, 48, 280) == (280 * 48, 48)
    assert fit(10, 10000, 48, 280) == (48, 280 * 48)


def test_patches_hold_rows_then_columns_then_colors():
    image = picture_of(96, 48)
    picture = Picture(image, 16, 3, 2)
    assert (picture.columns, picture.rows, picture.tokens) == (6, 3, 2)
    pixels = np.asarray(image) / 255
    patches = picture.patches()
    assert patches.shape == (18, 768)
    np.testing.assert_allclose(patches[7].reshape(16, 16, 3), pixels[16:32, 16:32], atol=1e-6)


def test_images_are_told_apart_by_their_pixels():
    a, b = picture_of(96, 48), picture_of(96, 48, seed=1)
    digest = Picture(a, 16, 3, 2).digest
    assert Picture(open_image(png(a)), 16, 3, 2).digest == digest
    assert Picture(b, 16, 3, 2).digest != digest
    # The same bytes in another shape
    flat = Image.fromarray(np.asarray(a).reshape(96, 48, 3))
    assert Picture(flat, 16, 3, 2).digest != digest


def test_photos_are_turned_as_the_camera_was_held():
    image = picture_of(64, 32)
    exif = Image.Exif()
    exif[0x0112] = 6
    turned = open_image(png(image, exif=exif))
    assert turned.size == (32, 64)
    assert np.array_equal(turned, np.rot90(np.asarray(image), -1))


@pytest.mark.parametrize("kind", ["JPEG", "PNG", "WEBP", "GIF"])
def test_formats(kind, tmp_path):
    raw = png(picture_of(40, 30), kind)
    assert open_image(raw).size == (40, 30)
    (tmp_path / "image").write_bytes(raw)
    assert open_image(tmp_path / "image").size == (40, 30)


@pytest.mark.parametrize(
    "raw, reason",
    [
        (b"", "not an image"),
        (b"hello", "not an image"),
        (png(picture_of(40, 30), "BMP"), "not an image"),
        (png(picture_of(400, 300))[:5000], "cannot read"),
        (png(Image.new("1", (9000, 9000))), "megapixels"),
    ],
)
def test_bad_images(raw, reason):
    with pytest.raises(ImageError, match=reason):
        open_image(raw)


# ---------------------------------------------------------------- the tower


def to_bfloat(a):
    """Rounds to the nearest bfloat."""
    bits = np.asarray(a, np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


class Small:
    """The files of a small random tower, and what it should make of an image."""

    def __init__(self, folder, heads, head, mlp, kind="BF16", layers=5, text=96, most=40):
        rng = np.random.default_rng(heads)
        dim = heads * head
        self.heads, self.head, self.layers, self.dim = heads, head, layers, dim
        self.config = {
            "model_type": "gemma4",
            "vision_config": {
                "model_type": "gemma4_vision", "hidden_size": dim, "head_dim": head,
                "num_attention_heads": heads, "num_key_value_heads": heads,
                "intermediate_size": mlp, "num_hidden_layers": layers, "patch_size": 16,
                "pooling_kernel_size": 3, "default_output_length": most, "rms_norm_eps": EPS,
                "rope_parameters": {"rope_theta": 100.0}, "standardize": True,
                "hidden_activation": "gelu_pytorch_tanh", "use_clipped_linears": False,
            },
        }  # fmt: skip
        shapes = {
            "vision_tower.patch_embedder.input_proj.weight": (dim, 768),
            "vision_tower.patch_embedder.position_embedding_table": (2, 200, dim),
            "vision_tower.std_bias": (dim,),
            "vision_tower.std_scale": (dim,),
        }
        for i in range(layers):
            p = f"vision_tower.encoder.layers.{i}."
            for x in "qkvo":
                shapes[f"{p}self_attn.{x}_proj.linear.weight"] = dim, dim
            for x in "qk":
                shapes[f"{p}self_attn.{x}_norm.weight"] = (head,)
            for x in ("gate", "up"):
                shapes[f"{p}mlp.{x}_proj.linear.weight"] = mlp, dim
            shapes[f"{p}mlp.down_proj.linear.weight"] = dim, mlp
            for x in ("input", "post_attention", "pre_feedforward", "post_feedforward"):
                shapes[f"{p}{x}_layernorm.weight"] = (dim,)
        self.w, tensors = {}, {}
        for name, shape in shapes.items():
            a = rng.standard_normal(shape) * (0.5 if len(shape) == 1 else shape[-1] ** -0.5)
            if len(shape) == 1:
                a = 1 + a
            if "norm" in name and len(shape) == 1 and shape[0] == head:
                a *= 0.4
            if kind == "BF16":
                stored = to_bfloat(a)
                self.w[name] = (stored.astype(np.uint32) << 16).view(np.float32)
            else:
                stored = a.astype(np.float16)
                self.w[name] = stored.astype(np.float32)
            tensors[name] = kind, stored
        name = "embed_vision.embedding_projection"
        codes = rng.integers(0, 16, (text, dim // 64, 64))
        scales = np.full((text, dim // 64), 1 / 64)
        words = codes.reshape(text, -1, 8) << (np.arange(8) * 4)
        tensors[name + ".weight"] = "U32", words.sum(-1).astype(np.uint32)
        tensors[name + ".scales"] = "BF16", to_bfloat(scales)
        tensors[name + ".biases"] = "BF16", to_bfloat(scales * -7.5)
        self.w[name] = ((codes - 7.5) / 64).reshape(text, dim)
        self.write(folder, tensors)

    def write(self, folder, tensors):
        header, raw = {}, b""
        for name, (kind, a) in tensors.items():
            span = [len(raw), len(raw) + a.nbytes]
            header[name] = {"dtype": kind, "shape": a.shape, "data_offsets": span}
            raw += a.tobytes()
        text = json.dumps(header).encode()
        (folder / "model.safetensors").write_bytes(len(text).to_bytes(8, "little") + text + raw)
        (folder / "config.json").write_text(json.dumps(self.config))

    def encode(self, picture):
        w = {name: a.astype(np.float64) for name, a in self.w.items()}

        def norm(x, scale=1):
            return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * scale

        def rotate(x):
            half, quarter = self.head // 2, self.head // 4
            out = np.empty_like(x)
            for axis, place in enumerate((columns, rows)):
                angle = place[:, None, None] * 100.0 ** (-np.arange(quarter) / quarter)
                part = x[..., axis * half : (axis + 1) * half]
                a, b = part[..., :quarter], part[..., quarter:]
                turned = (
                    a * np.cos(angle) - b * np.sin(angle),
                    a * np.sin(angle) + b * np.cos(angle),
                )
                out[..., axis * half : (axis + 1) * half] = np.concatenate(turned, -1)
            return out

        n = picture.rows * picture.columns
        rows, columns = np.divmod(np.arange(n), picture.columns)
        p = "vision_tower.patch_embedder."
        table = w[p + "position_embedding_table"]
        h = (picture.patches() * 2.0 - 1) @ w[p + "input_proj.weight"].T
        h = h + table[0][columns] + table[1][rows]
        for i in range(self.layers):
            p = f"vision_tower.encoder.layers.{i}."

            def product(x, name, p=p):
                return x @ w[f"{p}{name}_proj.linear.weight"].T

            x = norm(h, w[p + "input_layernorm.weight"])
            q, k, v = (
                product(x, "self_attn." + a).reshape(n, self.heads, self.head) for a in "qkv"
            )
            q = rotate(norm(q, w[p + "self_attn.q_norm.weight"]))
            k = rotate(norm(k, w[p + "self_attn.k_norm.weight"]))
            scores = np.einsum("ihd,jhd->hij", q, k)
            scores = np.exp(scores - scores.max(-1, keepdims=True))
            scores /= scores.sum(-1, keepdims=True)
            made = np.einsum("hij,jhd->ihd", scores, norm(v)).reshape(n, -1)
            h = h + norm(product(made, "self_attn.o"), w[p + "post_attention_layernorm.weight"])
            x = norm(h, w[p + "pre_feedforward_layernorm.weight"])
            g = product(x, "mlp.gate")
            g = 0.5 * g * (1 + np.tanh(math.sqrt(2 / math.pi) * (g + 0.044715 * g**3)))
            made = product(g * product(x, "mlp.up"), "mlp.down")
            h = h + norm(made, w[p + "post_feedforward_layernorm.weight"])
        out = []
        for y in range(0, picture.rows, 3):
            for x in range(0, picture.columns, 3):
                out.append(h[(rows // 3 == y // 3) & (columns // 3 == x // 3)].mean(0))
        h = np.array(out) * math.sqrt(self.dim)
        h = (h - w["vision_tower.std_bias"]) * w["vision_tower.std_scale"]
        return norm(h) @ w["embed_vision.embedding_projection"].T


def difference(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


@mac
@pytest.mark.parametrize("tensor", [True, False])
@pytest.mark.parametrize(
    "heads, head, mlp, kind", [(8, 72, 1100, "BF16"), (2, 64, 256, "BF16"), (4, 32, 200, "F16")]
)
def test_tower(tmp_path, heads, head, mlp, kind, tensor):
    try:
        Gpu()
    except GpuError as e:
        pytest.skip(str(e))
    small = Small(tmp_path, heads, head, mlp, kind)
    tower = Tower(tmp_path, tensor=tensor)
    if tensor and not tower.tensor:
        pytest.skip("needs a GPU with neural accelerators")
    # A small image after a large one must not see what that has left.
    for width, height in [(300, 300), (2000, 100), (100, 700), (300, 300)]:
        picture = Picture(picture_of(width, height), tower.patch, tower.pool, tower.most)
        want, got = small.encode(picture), tower.encode(picture)
        assert got.shape == want.shape == (picture.tokens, 96)
        assert difference(got, want) < 0.02
    few = Picture(picture_of(96, 48), 16, 3, 2)
    assert difference(tower.encode(few), small.encode(few)) < 0.02


def test_models_without_a_tower():
    assert "cannot see" in unsupported({"model_type": "llama"})
    assert "yet" in unsupported({"model_type": "gemma3", "vision_config": {"model_type": "siglip"}})


# ---------------------------------------------------------------- chats

TEMPLATE = """{% for m in messages %}{% if m.content is string %}{{ m.content }}{% else %}
{% for part in m.content %}{% if part.type == 'image' %}<|image|>{% else %}{{ part.text }}{% endif %}
{% endfor %}{% endif %} . {% endfor %}"""
BEGIN, ONE, END = 901, 902, 903
CONFIG = {
    "model_type": "gemma4", "boi_token_id": BEGIN, "image_token_id": ONE, "eoi_token_id": END,
    "vision_config": {
        "model_type": "gemma4_vision", "hidden_size": 64, "num_attention_heads": 1,
        "patch_size": 16, "pooling_kernel_size": 3, "default_output_length": 6,
    },
}  # fmt: skip


def url_of(image, kind="PNG"):
    return f"data:image/{kind.lower()};base64," + base64.b64encode(png(image, kind)).decode()


def image_part(url):
    return {"type": "image_url", "image_url": {"url": url}}


@pytest.fixture
def eyes(tmp_path, monkeypatch):
    """With a tower whose vectors have the mean color of a patch, and that counts its work."""
    vocab = {f"w{i}": i for i in range(900)} | {".": 900}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="."))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.decoder = decoders.Fuse()
    tokenizer.add_special_tokens(["<|image>", "<|image|>", "<image|>"])
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "chat_template.jinja").write_text(TEMPLATE.replace("\n", ""))
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    worked = []

    class FakeTower:
        def __init__(self, path, tensor):
            pass

        def encode(self, picture):
            worked.append(picture.tokens)
            color = int(picture.pixels.mean())
            return np.arange(picture.tokens)[:, None].repeat(DIM, 1) + color

    monkeypatch.setattr(vision, "Tower", FakeTower)
    model = SimpleNamespace(
        max_context=64, can_see=True, stored=lambda v: v, config=SimpleNamespace(tensor=True)
    )
    result = Eyes(tmp_path, model)
    result.worked, result.text = worked, Text(tmp_path)
    return result


def gray(level, width=300, height=200):
    return Image.new("RGB", (width, height), (level,) * 3)


def test_chats_with_images(eyes):
    a, b = gray(10, 300, 200), gray(20, 480, 48)
    messages = [
        {"role": "system", "content": "w1"},
        {"role": "user", "content": [{"type": "text", "text": "w2"}, image_part(url_of(a))]},
        {"role": "user", "content": [image_part(url_of(b)), {"type": "text", "text": "w3"}]},
    ]
    asked, sources = take_images(messages)
    assert messages[1]["content"][1]["type"] == "image_url"  # not changed
    tokens, images = eyes.read(eyes.text, asked, sources)
    first, second = [BEGIN, *[ONE] * 6, END], [BEGIN, *[ONE] * 6, END]
    assert tokens == [1, 900, 2, *first, 900, *second, 3, 900]
    assert [i.start for i in images] == [4, 13]
    assert [i.vectors[0, 0] for i in images] == [10, 20]
    # Images that it has seen need no work.
    eyes.read(eyes.text, asked, [*sources[1:], png(a, "PNG")])
    assert len(eyes.worked) == 2


def test_typed_marks_are_no_images(eyes):
    parts = [{"type": "text", "text": "w5 <|image|> w6"}, {"type": "image", "image": gray(9)}]
    asked, sources = take_images([{"role": "user", "content": parts}], local=True)
    tokens, images = eyes.read(eyes.text, asked, sources)
    assert len(images) == 1 and tokens[images[0].start - 1] == BEGIN
    assert tokens[:4] == [5, ONE, 6, BEGIN]


def test_images_that_a_template_leaves_out(eyes):
    eyes.text.template = eyes.text.template.environment.from_string("{{ messages[0].content }}")
    asked, sources = take_images([{"role": "user", "content": [image_part(url_of(gray(1)))]}])
    with pytest.raises(ValueError, match="shows 0 of the 1 images"):
        eyes.read(eyes.text, asked, sources)


def test_many_images(eyes):
    with pytest.raises(ValueError, match="limit"):
        eyes.read(eyes.text, [], [png(gray(i)) for i in range(20)])
    assert not eyes.worked


def test_little_memory_for_images(eyes, tmp_path):
    eyes.model.can_see = False
    with pytest.raises(ValueError, match="--max-context"):
        Eyes(tmp_path, eyes.model).read(eyes.text, [], [png(gray(1))])


def test_sources(tmp_path):
    def take(part, local=False):
        return take_images([{"role": "user", "content": [part]}], local)[1][0]

    raw, path = png(gray(3)), tmp_path / "a.png"
    path.write_bytes(raw)
    assert take(image_part(url_of(gray(3)))) == raw
    assert take({"type": "image_url", "image_url": url_of(gray(3))}) == raw
    for source in (path, str(path), raw, gray(3)):
        assert take({"type": "image", "image": source}, True) is source
        with pytest.raises(ImageError):
            take({"type": "image", "image": source})
    # Neither the server nor Python fetches anything.
    for url in (
        "http://a/b.png",
        "https://a/b.png",
        "file:///etc/hosts",
        "data:text/plain,hi",
        None,
    ):
        for local in (True, False):
            with pytest.raises(ImageError):
                take(image_part(url), local)
    with pytest.raises(ImageError, match="broken"):
        take(image_part("data:image/png;base64,!!!!"))
    for kind, reason in [("input_audio", "sound"), ("video_url", "videos")]:
        with pytest.raises(ValueError, match=reason):
            take({"type": kind})


def test_server(eyes):
    scheduler = Scheduler(FakeModel())
    app = create_app(scheduler, eyes.text, "fake", eyes)
    client = TestClient(app)

    def ask(*parts, question="w7"):
        content = [*parts, {"type": "text", "text": question}]
        body = {"messages": [{"role": "user", "content": content}], "max_tokens": 3}
        return client.post("/v1/chat/completions", json=body)

    r = ask(image_part(url_of(gray(50)))).json()
    real = [BEGIN, *range(50, 56), END, 7, 900]
    assert r["choices"][0]["message"]["content"] == eyes.text.decode(expected(real, 3))
    assert r["usage"]["prompt_tokens"] == len(real)
    again = ask(image_part(url_of(gray(50))), question="w8").json()
    assert again["usage"]["prompt_tokens_details"]["cached_tokens"] == 8
    for url in ("https://example.com/a.png", "/etc/hosts", url_of(gray(1), "BMP"), None, 5):
        r = ask(image_part(url))
        assert r.status_code == 400 and r.json()["error"]["message"]
    app.state.worker.stop()

    blind = create_app(Scheduler(FakeModel()), eyes.text, "fake")
    body = {"messages": [{"role": "user", "content": [image_part(url_of(gray(1)))]}]}
    r = TestClient(blind).post("/v1/chat/completions", json=body)
    assert r.status_code == 400 and "cannot see" in r.json()["error"]["message"]
    blind.state.worker.stop()
