"""Reading images, and what happens to them before a model sees them. No GPU is needed."""

import io

import numpy as np
import pytest
from PIL import Image

from ulmium import images
from ulmium.images import (
    Flux2,
    ImageModel,
    ZImage,
    cover,
    cut,
    read_image,
    scaled,
    seen_size,
    write_png,
)

rng = np.random.default_rng(0)


def picture(height, width):
    return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)


def test_reads_what_it_writes(tmp_path):
    pixels = picture(20, 33)
    write_png(tmp_path / "a.png", pixels)
    assert (read_image(tmp_path / "a.png") == pixels).all()
    assert (read_image(str(tmp_path / "a.png")) == pixels).all()
    assert (read_image((tmp_path / "a.png").read_bytes()) == pixels).all()


def test_turns_and_transparency():
    pixels = picture(16, 32)
    file, exif = io.BytesIO(), Image.Exif()
    exif[0x0112] = 6  # the camera was turned, so the first row belongs on the right
    Image.fromarray(pixels).save(file, "PNG", exif=exif)
    assert (read_image(file.getvalue()) == np.rot90(pixels, -1)).all()

    clear = np.dstack([pixels, np.zeros((16, 32), np.uint8)])
    file = io.BytesIO()
    Image.fromarray(clear).save(file, "PNG")
    assert (read_image(file.getvalue()) == 255).all()


def test_files_that_are_no_images(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="there is no image"):
        read_image(tmp_path / "missing.png")
    for bad in (b"", b"hello"):
        with pytest.raises(ValueError, match="not an image"):
            read_image(bad)
    file = io.BytesIO()
    Image.fromarray(picture(64, 64)).save(file, "PNG")
    with pytest.raises(ValueError, match="cannot read"):
        read_image(file.getvalue()[:2000])
    monkeypatch.setattr(images, "MOST_PIXELS", 64 * 63)
    with pytest.raises(ValueError, match="megapixels"):
        read_image(file.getvalue())
    file = io.BytesIO()
    Image.fromarray(picture(64, 64)).save(file, "TIFF")
    with pytest.raises(ValueError, match="not one of PNG, JPEG, WEBP"):
        read_image(file.getvalue())


def test_sizes():
    assert seen_size(500, 700) == (500, 700)
    assert seen_size(3000, 4000) == (887, 1182)
    with pytest.raises(ValueError, match="16 pixels"):
        seen_size(15, 700)
    pixels = picture(40, 60)
    assert (cut(pixels, 32, 48) == pixels[4:36, 6:54]).all()
    assert scaled(pixels, 40, 60) is pixels
    assert scaled(pixels, 20, 30).shape == (20, 30, 3)


def test_packing():
    """What the encoder makes, in the order that the transformers want."""
    model = ZImage.__new__(ZImage)
    latents = rng.normal(size=(6, 10, 32))
    tokens = model.pack(latents)
    assert tokens.shape == (3, 5, 64)
    assert np.allclose(model.unpack(tokens, 3, 5), latents[:, :, :16])

    model = Flux2.__new__(Flux2)
    model.mean, model.deviation = rng.normal(size=128), rng.uniform(1, 2, 128)
    model.mix = np.eye(32), np.zeros(32)
    model.unmix = np.eye(64), np.zeros(64)
    latents = rng.normal(size=(6, 10, 64))
    tokens = model.pack(latents)
    assert tokens.shape == (3, 5, 128)
    assert np.allclose(model.unpack(tokens, 3, 5), latents[:, :, :32])


class Transformer:
    """Moves everything straight to 0."""

    def start(self, text, height, width, times, references=()):
        self.size, self.times, self.references = (height, width), times, references

    def step(self, i, x):
        self.first = x.copy() if i == 0 else self.first
        return x / np.float32(self.level(self.times[i]))


def fake(kind):
    model = ImageModel.__new__(ImageModel)
    model.model = kind.__new__(kind)
    model.model.encode = lambda prompt: np.zeros((16, 8), np.float32)
    model.model.transformer = t = Transformer()
    t.level = (lambda t: t / 1000) if kind is Flux2 else (lambda t: 1 - t / 1000)
    model.encode = lambda pixels: np.full(
        (pixels.shape[0] // 16, pixels.shape[1] // 16, kind.CHANNELS), 0.5, np.float32
    )
    model.decode = lambda x, h, w: x
    return model


def test_references_of_flux():
    model = fake(Flux2)
    end = model.generate("blue", images=[picture(100, 230), picture(2000, 1000)])
    t = model.model.transformer
    assert t.size == (6, 14)  # like the first image
    assert [x.shape[:2] for x in t.references] == [(6, 14), (90, 45)]
    assert len(t.times) == 4 and np.allclose(end, 0, atol=1e-5)
    model.generate("blue", 64, 128, images=[picture(100, 230)])
    assert t.size == (4, 8) and t.references[0].shape[:2] == (6, 14)
    model.generate("blue")
    assert t.size == (64, 64) and not t.references


def test_strength():
    model, noise = fake(ZImage), np.ones((24, 64))
    t = model.model.transformer
    for strength, steps in ((1, 9), (0.6, 5), (None, 5), (0.01, 1)):
        model.generate("x", 64, 96, noise=noise, images=[picture(300, 200)], strength=strength)
        left = 1 - t.times[0] / 1000
        assert len(t.times) == steps
        assert np.allclose(t.first, left + (1 - left) * 0.5)
    assert left < 0.5


@pytest.mark.parametrize(
    "kind, message, options",
    [
        (ZImage, "one image only", {"images": [picture(64, 64)] * 2}),
        (ZImage, "at most 1", {"images": [picture(64, 64)], "strength": 1.5}),
        (ZImage, "at most 1", {"images": [picture(64, 64)], "strength": 0}),
        (ZImage, "at most 1", {"images": [picture(64, 64)], "strength": float("nan")}),
        (ZImage, "image to start from", {"strength": 0.5}),
        (Flux2, "needs Z-Image-Turbo", {"images": [picture(64, 64)], "strength": 0.5}),
        (Flux2, "8 bits", {"images": [np.zeros((64, 64, 3))]}),
        (Flux2, "none of them", {"height": 64}),
        (Flux2, "multiples of 16", {"height": 64, "width": 72}),
        (Flux2, "64 or more", {"images": [picture(32, 200)]}),
    ],
)
def test_wrong_options(kind, message, options):
    with pytest.raises(ValueError, match=message):
        fake(kind).generate("x", **options)


def test_first_frame_of_a_video():
    from ulmium.videos import like_a_frame

    y, x = np.mgrid[0:90, 0:160]
    pixels = np.stack([x, y, x + y], -1).astype(np.uint8)
    made = like_a_frame(pixels)
    assert made.shape == pixels.shape and 0 < np.abs(made.astype(int) - pixels).mean() < 5
    assert like_a_frame(np.zeros((10, 5000, 3), np.uint8)).shape == (8, 4096, 3)
    middle = cover(pixels, 64, 64)
    assert middle.shape == (64, 64, 3) and abs(middle[32, 32, 0] - 80.0) < 3


class Still:
    """Moves everything by 1 per unit of time."""

    def step(self, i, x):
        return [np.ones_like(a) for a in x]


def test_first_frame_stays():
    from ulmium.videos import VideoModel

    first = np.full((4, 128), 7, np.float32)
    x = [np.zeros((12, 128), np.float32), np.zeros((5, 128), np.float32)]
    model = VideoModel.__new__(VideoModel)
    model.progress = 0.0
    video, audio = model._steps(Still(), x, (1.0, 0.5, 0.0), first)
    assert (video[:4] == 7).all() and (video[4:] == -1).all() and (audio == -1).all()
