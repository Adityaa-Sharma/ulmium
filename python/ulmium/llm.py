"""Offline generation and embeddings."""

from pathlib import Path

import numpy as np

from .engine import Model
from .scheduler import Request, Scheduler
from .text import Text


def resolve(model: str) -> Path:
    """Returns a local checkpoint folder, downloading it from Hugging Face if needed."""
    path = Path(model).expanduser()
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, allow_patterns=["*.json", "*.safetensors", "*.jinja"]))


class LLM:
    """Runs many prompts together.

    >>> llm = LLM("mlx-community/Qwen3-0.6B-4bit")
    >>> llm.generate(["The capital of France is"], max_tokens=16)
    """

    def __init__(self, model: str, **options):
        path = resolve(model)
        self.text = Text(path)
        self.model = Model(path, **options)
        self.scheduler = Scheduler(self.model)

    def run(self, requests: list[Request]) -> list[Request]:
        for request in requests:
            self.scheduler.add(request)
        while self.scheduler.busy:
            self.scheduler.step()
        return requests

    def generate(self, prompts: list[str], **sampling) -> list[str]:
        requests = [
            Request(self.text.encode(p), stop_ids=self.text.stop_ids, **sampling) for p in prompts
        ]
        return [self.text.tokenizer.decode(r.output) for r in self.run(requests)]

    def embed(self, texts: list[str | list[int]], dimensions: int | None = None) -> np.ndarray:
        """Returns one unit-length vector per text, as rows of a float32 array."""
        size = self.model.config.dim if dimensions is None else dimensions
        if size < 1:
            raise ValueError("dimensions must be at least 1")
        prompts = [self.text.encode(t) if isinstance(t, str) else t for t in texts]
        requests = self.run([Request(p, embed=size) for p in prompts])
        return np.array([r.vector for r in requests], np.float32).reshape(-1, size)

    def close(self):
        self.model.close()
