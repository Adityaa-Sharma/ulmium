"""Offline generation."""

from pathlib import Path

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

    def close(self):
        self.model.close()
