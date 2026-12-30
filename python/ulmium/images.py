"""Makes images from text."""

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
from .vae import Decoder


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
        self.mean = vae.read("bn.running_mean")
        self.deviation = np.sqrt(vae.read("bn.running_var") + 1e-4)
        weight = vae.read("post_quant_conv.weight")
        self.mix = weight.reshape(len(weight), -1), vae.read("post_quant_conv.bias")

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
        self.decoder = Decoder(k, Checkpoint(path / "vae"))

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

    def decode(self, tokens: np.ndarray, height: int, width: int) -> np.ndarray:
        """Pixels of the latents of height x width tokens."""
        latents = self.model.unpack(tokens, height, width).astype(np.float32)
        pixels = self.model.decoder(latents)
        return np.rint(np.clip(pixels * 127.5 + 127.5, 0, 255)).astype(np.uint8)

    def generate(self, prompt: str, height=1024, width=1024, steps=None, seed=0, noise=None):
        """Returns [height][width][3] of 8 bits. noise replaces the random start."""
        model = self.model
        steps = model.STEPS if steps is None else steps
        if height % 16 or width % 16 or min(height, width) < 64:
            raise ValueError("the sides of an image must be multiples of 16, and 64 or more")
        if steps < 1:
            raise ValueError("an image needs at least one step")
        start = time.perf_counter()
        text = model.encode(prompt)
        encoded = time.perf_counter()
        h, w = height // 16, width // 16
        levels = model.levels(steps, h * w)
        if noise is None:
            noise = np.random.default_rng(seed).standard_normal((h * w, model.CHANNELS))
        x = np.array(noise, np.float32)
        model.transformer.start(text, h, w, model.times(levels[:-1]))
        for i in range(steps):
            x += np.float32(levels[i + 1] - levels[i]) * model.transformer.step(i, x)
        denoised = time.perf_counter()
        pixels = self.decode(x, h, w)
        end = time.perf_counter()
        self.seconds = {
            "text": encoded - start,
            "steps": denoised - encoded,
            "decode": end - denoised,
            "total": end - start,
        }
        return pixels
