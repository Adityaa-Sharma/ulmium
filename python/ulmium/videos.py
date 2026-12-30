"""Makes videos with sound from text, with LTX-2.3."""

import ctypes as C
import time
from itertools import pairwise
from pathlib import Path

import numpy as np

from . import lora
from .diffusion import Checkpoint, Kernels
from .engine import EngineError
from .gpu import _library
from .llm import LLM
from .ltx import Connector, Transformer
from .sound import Vocoder
from .video import AudioDecoder, Upscaler, VideoDecoder

GEMMA = "mlx-community/gemma-3-12b-it-4bit"
FILES = {
    "connector": "connector.safetensors",
    "transformer": "transformer-distilled-1.1.safetensors",
    "upscaler": "spatial_upscaler_x2_v1_1.safetensors",
    "video": "vae_decoder.safetensors",
    "audio": "audio_vae.safetensors",
    "vocoder": "vocoder.safetensors",
}
# How much noise is left, for the steps at half the size and for those at the full size.
LEVELS = 1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0
LAST_LEVELS = 0.909375, 0.725, 0.421875, 0.0
TOKENS = 1024  # of the prompt
SAMPLE_RATE = 48000


def write_mp4(path, frames: np.ndarray, rate: float, samples: np.ndarray | None = None):
    """Writes [frame][height][width][3] of 8 bits, and [sample][2] at 48,000 per second."""
    lib = _library()
    write = lib.ulm_movie_write
    write.argtypes = [C.c_char_p, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_double, C.c_void_p,
                      C.c_int64, C.c_int]  # fmt: skip
    lib.ulm_movie_error.restype = C.c_char_p
    frames = np.ascontiguousarray(frames, np.uint8)
    sound = np.ascontiguousarray(samples, np.float32) if samples is not None else None
    count = 0 if sound is None else len(sound)
    data = None if sound is None else sound.ctypes.data
    if write(str(path).encode(), frames.ctypes.data, *frames.shape[:3], rate, data, count,
             SAMPLE_RATE):  # fmt: skip
        raise EngineError(lib.ulm_movie_error().decode())


def video_positions(frames, height, width, rate) -> np.ndarray:
    """The middle of each token: seconds and pixels. A token has 8 frames, but the first has 1."""
    ends = np.maximum(np.arange(frames + 1) * 8 - 7, 0)
    seconds = (ends[:-1] + ends[1:]) / 2 / rate
    y, x = (np.arange(n) * 32 + 16 for n in (height, width))
    return np.stack(np.meshgrid(seconds, y, x, indexing="ij"), -1).reshape(-1, 3)


def audio_positions(tokens) -> np.ndarray:
    ends = np.maximum(np.arange(tokens + 1) * 4 - 3, 0) * 0.01
    return ((ends[:-1] + ends[1:]) / 2)[:, None]


class VideoModel:
    """
    >>> model = VideoModel("dgrauet/ltx-2.3-mlx-q8")
    >>> frames, samples = model.generate("waves break on a beach at sunset")
    >>> write_mp4("beach.mp4", frames, 24, samples)

    Its parts are too large to stay in memory together, so each is loaded when it is needed.
    """

    def __init__(self, model: str, text_encoder: str = GEMMA, int8: bool = True, loras=()):
        """model is a folder or a Hugging Face id. See Kernels for int8.

        loras are safetensors files, or pairs of a file and its strength.
        """
        path = Path(model).expanduser()
        if not path.is_dir():
            from huggingface_hub import snapshot_download

            path = Path(snapshot_download(model, allow_patterns=[*FILES.values(), "LICENSE"]))
        for file in FILES.values():
            if not (path / file).exists():
                raise EngineError(f"{model} is not a video model we know: it has no {file}")
        self.text_encoder, self.int8 = text_encoder, int8
        self.checkpoints = {name: Checkpoint(path / file) for name, file in FILES.items()}
        lora.add(loras, [self.checkpoints[x] for x in ("transformer", "connector")], lora.LTX)
        self.seconds = {}

    def _part(self, name, kind):
        # Every part has its own Kernels, so its memory goes when it does.
        return kind(Kernels(self.int8), self.checkpoints[name])

    def encode(self, prompt: str):
        """What the transformer reads for the video and for the sound: a row per token."""
        llm = LLM(self.text_encoder, max_context=TOKENS, max_seqs=1, int8=False)
        try:
            # Rounding would show here, as these states come from every layer.
            states = llm.hidden_states(llm.text.encode(prompt)[-TOKENS:])
        finally:
            llm.close()
        del llm
        return self._part("connector", Connector)(states, TOKENS)

    @staticmethod
    def _steps(transformer, x, levels):
        for i, (level, following) in enumerate(pairwise(levels)):
            moves = transformer.step(i, x)
            x = [a + np.float32(following - level) * b for a, b in zip(x, moves, strict=True)]
        return x

    def generate(self, prompt: str, height=512, width=768, frames=97, rate=24.0, seed=0,
                 noise=None):  # fmt: skip
        """Returns [frame][height][width][3] of 8 bits and [sample][2] from -1 to 1.

        noise replaces the random numbers: those of video and sound, for both sizes.
        """
        if height % 64 or width % 64 or min(height, width) < 128:
            raise ValueError("the sides of a video must be multiples of 64, and 128 or more")
        if frames % 8 != 1 or frames < 9:
            raise ValueError("a video must have 9, 17, 25 or 8 more frames and so on")
        if not 1 <= rate <= 120:
            raise ValueError("a video must have 1 to 120 frames per second")
        clock = [time.perf_counter()]

        def lap(name):
            clock.append(time.perf_counter())
            self.seconds[name] = clock[-1] - clock[-2]

        texts = self.encode(prompt)
        lap("text")
        f, h, w = (frames + 7) // 8, height // 32, width // 32
        sounds = round(frames / rate * 25)
        if noise is None:
            random = np.random.default_rng(seed)
            shapes = f * h * w // 4, sounds, f * h * w, sounds
            noise = [random.standard_normal((n, 128), np.float32) for n in shapes]
        where = audio_positions(sounds)

        transformer = self._part("transformer", Transformer)
        lap("load")
        transformer.start(texts, [video_positions(f, h // 2, w // 2, rate), where], LEVELS[:-1])
        video, audio = self._steps(transformer, [x.astype(np.float32) for x in noise[:2]], LEVELS)
        lap("first steps")
        statistics = self.checkpoints["video"]
        mean, deviation = (
            next(statistics.read(n) for n in statistics.tensors if n.endswith(f"statistics.{x}"))
            for x in ("mean", "std")
        )
        video = video.reshape(f, h // 2, w // 2, -1) * deviation + mean
        video = (self._part("upscaler", Upscaler)(video) - mean) / deviation
        lap("upscale")
        level = np.float32(LAST_LEVELS[0])
        x = [
            level * n.astype(np.float32) + (1 - level) * x.reshape(n.shape)
            for n, x in zip(noise[2:], (video, audio), strict=True)
        ]
        transformer.start(texts, [video_positions(f, h, w, rate), where], LAST_LEVELS[:-1])
        video, audio = self._steps(transformer, x, LAST_LEVELS)
        transformer.free()
        del transformer
        lap("last steps")
        pixels = self._part("video", VideoDecoder)(video.reshape(f, h, w, -1))
        lap("video")
        samples = self._part("vocoder", Vocoder)(self._part("audio", AudioDecoder)(audio))
        lap("sound")
        self.seconds["total"] = clock[-1] - clock[0]
        return pixels, samples
