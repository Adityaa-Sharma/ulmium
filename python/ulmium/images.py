"""Makes images from text and other images."""

import io
import struct
import time
import zlib
from pathlib import Path

import numpy as np

from . import flux2, lora, zimage
from .diffusion import Checkpoint, Kernels
from .engine import EngineError
from .llm import resolve
from .qwen3 import TextEncoder
from .text import Text
from .vae import Decoder, Encoder


def write_png(path, pixels: np.ndarray):
    """Writes [height][width][3] of 8 bits."""
    height, width, _ = pixels.shape
    lines = np.empty((height, 1 + width * 3), np.uint8)
    lines[:, 0] = 1  # every byte is the difference to the pixel on its left
    lines[:, 1:] = pixels.reshape(height, -1)
    lines[:, 4:] -= pixels[:, :-1].reshape(height, -1)

    def chunk(name, data):
        return (
            struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
        )

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    body = zlib.compress(lines.tobytes(), 1)
    Path(path).write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", body) + chunk(b"IEND", b"")
    )


MOST_PIXELS = 64 << 20  # of an image that is still to be decoded
FORMATS = "PNG", "JPEG", "WEBP"
SEEN = 1024 * 1024  # larger images are made smaller before a model sees them


def read_image(source) -> np.ndarray:
    """Reads [height][width][3] of 8 bits from a file or bytes. What is transparent gets white."""
    from PIL import Image, ImageOps

    try:
        file = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
        with Image.open(file, formats=FORMATS) as image:
            if image.width * image.height > MOST_PIXELS:
                raise ValueError(f"images can have at most {MOST_PIXELS >> 20} megapixels")
            image = ImageOps.exif_transpose(image)
            if image.has_transparency_data:
                image = image.convert("RGBA")
                image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
            return np.array(image.convert("RGB"))
    except FileNotFoundError:
        raise ValueError(f"there is no image {source}") from None
    except Image.UnidentifiedImageError:
        raise ValueError(f"not an image, or not one of {', '.join(FORMATS)}") from None
    except (Image.DecompressionBombError, OSError, SyntaxError) as e:
        raise ValueError(f"cannot read the image: {e}") from None


def seen_size(height: int, width: int) -> tuple[int, int]:
    """The size at which a model sees an image, before its sides are cut to multiples of 16."""
    if height * width > SEEN:
        factor = (SEEN / (height * width)) ** 0.5
        height, width = round(height * factor), round(width * factor)
    if min(height, width) < 16:
        raise ValueError("an image to start from needs sides of 16 pixels or more")
    return height, width


def cut(pixels: np.ndarray, height: int, width: int) -> np.ndarray:
    """The middle of an image."""
    y, x = (pixels.shape[0] - height) // 2, (pixels.shape[1] - width) // 2
    return pixels[y : y + height, x : x + width]


def scaled(pixels: np.ndarray, height: int, width: int) -> np.ndarray:
    from PIL import Image

    if pixels.shape[:2] == (height, width):
        return pixels
    return np.array(Image.fromarray(pixels).resize((width, height), Image.Resampling.LANCZOS))


def cover(pixels: np.ndarray, height: int, width: int) -> np.ndarray:
    """The middle of an image, as large as it fits a size."""
    factor = max(height / pixels.shape[0], width / pixels.shape[1])
    size = [max(round(n * factor), m) for n, m in zip(pixels.shape, (height, width), strict=False)]
    return cut(scaled(pixels, *size), height, width)


def as_image(source) -> np.ndarray:
    """Reads an image if it is a file or bytes, and checks it if it is an array."""
    if not isinstance(source, np.ndarray):
        return read_image(source)
    if source.dtype != np.uint8 or source.ndim != 3 or source.shape[2] != 3 or not source.size:
        raise ValueError("an image must be [height][width][3] of 8 bits")
    return source


def shifted(steps: int, mu: float) -> np.ndarray:
    """How much noise is left before every step and at the end, from 1 down to 0."""
    levels = np.linspace(1, 1 / steps, steps)
    return np.append(np.exp(mu) / (np.exp(mu) + 1 / levels - 1), 0)


class Flux2:
    """FLUX.2 klein 4B with 8-bit weights, as mflux saves it."""

    STEPS = 4
    CHANNELS = 128
    TEXT_ROOM = 512  # tokens of the prompt, with padding
    TEXT_LAYERS = (9, 18, 27)

    def __init__(self, path: Path, k: Kernels, loras=()):
        weights = Checkpoint(path / "transformer")
        lora.add(loras, [weights], lora.FLUX2)
        self.text = Text(path / "tokenizer")
        self.encoder = TextEncoder(k, Checkpoint(path / "text_encoder"), max(self.TEXT_LAYERS))
        self.transformer = flux2.Transformer(k, weights)
        vae = Checkpoint(path / "vae")
        self.decoder = Decoder(k, vae)
        self.encoder_of_images = lambda: Encoder(k, vae)
        self.mean = vae.read("bn.running_mean")
        self.deviation = np.sqrt(vae.read("bn.running_var") + 1e-4)
        weight = vae.read("post_quant_conv.weight")
        self.mix = weight.reshape(len(weight), -1), vae.read("post_quant_conv.bias")
        weight = vae.read("quant_conv.weight")
        self.unmix = weight.reshape(len(weight), -1), vae.read("quant_conv.bias")

    @staticmethod
    def levels(steps: int, tokens: int) -> np.ndarray:
        many = 0.00016927 * tokens + 0.45666666
        if tokens > 4300:
            return shifted(steps, many)
        few = 8.73809524e-05 * tokens + 1.89833333
        return shifted(steps, many + (many - few) / 190 * (steps - 200))

    @staticmethod
    def times(levels):
        return levels * 1000

    def encode(self, prompt: str) -> np.ndarray:
        """What the transformer reads: a row per token, with padding."""
        ids = self.text.encode_chat([{"role": "user", "content": prompt}], enable_thinking=False)
        ids = ids[: self.TEXT_ROOM]
        room = np.full(self.TEXT_ROOM, self.text.tokenizer.token_to_id("<|endoftext|>"))
        room[: len(ids)] = ids
        layers = self.encoder(room, len(ids), self.TEXT_LAYERS)
        return layers.transpose(1, 0, 2).reshape(self.TEXT_ROOM, -1)

    def unpack(self, tokens: np.ndarray, height: int, width: int) -> np.ndarray:
        """What the decoder reads: [2 * height][2 * width][channels]."""
        x = (tokens * self.deviation + self.mean).reshape(height, width, -1, 2, 2)
        x = x.transpose(0, 3, 1, 4, 2).reshape(height * 2, width * 2, -1)
        return x @ self.mix[0].T + self.mix[1]

    def pack(self, x: np.ndarray) -> np.ndarray:
        """The reverse: [height][width][channels] of what the encoder makes."""
        x = (x @ self.unmix[0].T + self.unmix[1])[:, :, : self.CHANNELS // 4]
        height, width, _ = x.shape
        x = x.reshape(height // 2, 2, width // 2, 2, -1).transpose(0, 2, 4, 1, 3)
        return (x.reshape(height // 2, width // 2, -1) - self.mean) / self.deviation


class ZImage:
    """Z-Image-Turbo. Its weights become 8-bit while they load."""

    STEPS = 9
    CHANNELS = 64

    def __init__(self, path: Path, k: Kernels, loras=()):
        weights = Checkpoint(path / "transformer")
        lora.add(loras, [weights], lora.ZIMAGE)
        self.text = Text(path / "tokenizer")
        self.encoder = TextEncoder(k, Checkpoint(path / "text_encoder"), 35, "model.")
        self.transformer = zimage.Transformer(k, weights)
        vae = Checkpoint(path / "vae")
        self.decoder = Decoder(k, vae)
        self.encoder_of_images = lambda: Encoder(k, vae)

    @staticmethod
    def levels(steps: int, tokens: int) -> np.ndarray:
        return shifted(steps, 0.5 + (tokens - 256) * (1.15 - 0.5) / (4096 - 256))

    @staticmethod
    def times(levels):
        return (1 - levels) * 1000

    def encode(self, prompt: str) -> np.ndarray:
        ids = self.text.encode_chat([{"role": "user", "content": prompt}], enable_thinking=True)
        ids = np.array(ids[:512])
        return self.encoder(ids, len(ids), [35])[0]

    @staticmethod
    def unpack(tokens: np.ndarray, height: int, width: int) -> np.ndarray:
        x = tokens.reshape(height, width, 2, 2, -1).transpose(0, 2, 1, 3, 4)
        return x.reshape(height * 2, width * 2, -1) / 0.3611 + 0.1159

    @staticmethod
    def pack(x: np.ndarray) -> np.ndarray:
        x = (x[:, :, :16] - 0.1159) * 0.3611
        height, width, _ = x.shape
        x = x.reshape(height // 2, 2, width // 2, 2, -1).transpose(0, 2, 1, 3, 4)
        return x.reshape(height // 2, width // 2, -1)


class ImageModel:
    """
    >>> model = ImageModel("mflux-community/flux2-klein-4b-mflux-q8")
    >>> write_png("fox.png", model.generate("a fox in the snow"))
    """

    def __init__(self, model: str, int8: bool = True, loras=()):
        """model is a folder or a Hugging Face id. See Kernels for int8.

        loras are safetensors files, or pairs of a file and its strength.
        """
        path = resolve(model)
        for part in ("transformer", "text_encoder", "vae", "tokenizer"):
            if not (path / part).is_dir():
                raise EngineError(f"{model} is not an image model we know: it has no {part}")
        names = Checkpoint(path / "transformer")
        if "single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight" in names:
            kind = Flux2
        elif "all_x_embedder.2-1.weight" in names:
            kind = ZImage
        else:
            raise EngineError(f"{model} is not an image model we know")
        self.kernels = Kernels(int8)
        self.model = kind(path, self.kernels, loras)
        self.encoder = None  # loaded with the first image

    def decode(self, tokens: np.ndarray, height: int, width: int) -> np.ndarray:
        """Pixels of the latents of height x width tokens."""
        latents = self.model.unpack(tokens, height, width).astype(np.float32)
        pixels = self.model.decoder(latents)
        return np.rint(np.clip(pixels * 127.5 + 127.5, 0, 255)).astype(np.uint8)

    def encode(self, pixels: np.ndarray) -> np.ndarray:
        """Latents of an image, as [height / 16][width / 16][channels]."""
        if self.encoder is None:
            self.encoder = self.model.encoder_of_images()
        return self.model.pack(self.encoder(pixels / np.float32(127.5) - 1)).astype(np.float32)

    def generate(self, prompt: str, height=None, width=None, steps=None, seed=0, noise=None,
                 images=(), strength=None):  # fmt: skip
        """Returns [height][width][3] of 8 bits. noise replaces the random start.

        images are files, bytes, or arrays like the result. FLUX.2 klein looks at them and follows
        the prompt, as in "make the fox of image 1 blue". Z-Image-Turbo starts from one image
        instead, with noise on it. strength says how much of it may change, up to 1 for all.
        Without a height and width, the result has the shape of the first image.
        """
        model = self.model
        steps = model.STEPS if steps is None else steps
        if steps < 1:
            raise ValueError("an image needs at least one step")
        if (height is None) != (width is None):
            raise ValueError("give both the height and the width, or none of them")
        starts = isinstance(model, ZImage)
        if starts and len(images) > 1:
            raise ValueError("Z-Image-Turbo can start from one image only")
        if strength is None:
            strength = 0.6
        elif not (starts and images):
            raise ValueError("a strength needs Z-Image-Turbo and an image to start from")
        if not 0 < strength <= 1:
            raise ValueError("the strength must be more than 0, and at most 1")
        images = [as_image(x) for x in images]
        sizes = [seen_size(*x.shape[:2]) for x in images]
        if height is None:
            height, width = [n // 16 * 16 for n in sizes[0]] if images else (1024, 1024)
        if height % 16 or width % 16 or min(height, width) < 64:
            raise ValueError("the sides of an image must be multiples of 16, and 64 or more")

        start = time.perf_counter()
        text = model.encode(prompt)
        encoded = time.perf_counter()
        h, w = height // 16, width // 16
        levels = model.levels(steps, h * w)
        if noise is None:
            noise = np.random.default_rng(seed).standard_normal((h * w, model.CHANNELS))
        x = np.array(noise, np.float32)
        more = {}
        if images and starts:
            clean = self.encode(cover(images[0], height, width)).reshape(x.shape)
            levels = levels[steps - max(1, round(steps * strength)) :]
            x = np.float32(levels[0]) * x + np.float32(1 - levels[0]) * clean
        elif images:
            more["references"] = [
                self.encode(cut(scaled(pixels, *size), *(n // 16 * 16 for n in size)))
                for pixels, size in zip(images, sizes, strict=True)
            ]
        seen = time.perf_counter()
        model.transformer.start(text, h, w, model.times(levels[:-1]), **more)
        for i in range(len(levels) - 1):
            x += np.float32(levels[i + 1] - levels[i]) * model.transformer.step(i, x)
        denoised = time.perf_counter()
        pixels = self.decode(x, h, w)
        end = time.perf_counter()
        self.seconds = {
            "text": encoded - start,
            "images": seen - encoded,
            "steps": denoised - seen,
            "decode": end - denoised,
            "total": end - start,
        }
        return pixels
