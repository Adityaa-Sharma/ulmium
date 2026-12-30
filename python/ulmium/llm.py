"""Offline generation, embeddings and reranking."""

import json
from pathlib import Path

import numpy as np

from . import gguf
from .encoder import Batches, Encoder, is_encoder
from .engine import BLOCK_TOKENS, EngineError, Model, is_trained_guesser
from .guess import ALWAYS, GUESSES, MOST_GUESSES, Draft, Guesser, Trained
from .guide import Guides
from .mmproj import is_projector, open_projector
from .rerank import answers_yes_or_no, prepare
from .scheduler import Request, Scheduler
from .text import Text
from .vision import Senses, take_media


def resolve(model: str) -> Path:
    """Returns a local checkpoint, downloading it from Hugging Face if needed.

    That is a folder, or for models in GGUF format their file. A part of its name can stand after
    a colon, as in "unsloth/Qwen3-14B-GGUF:Q4_0".
    """
    path = Path(model).expanduser()
    if path.is_file() and path.suffix == ".gguf":
        return path
    if path.is_dir():
        return _find_gguf(path) or path
    from huggingface_hub import snapshot_download

    name, _, wanted = model.partition(":")
    if not wanted and not name.lower().endswith("-gguf"):
        kinds = ["*.json", "*.safetensors", "*.jinja"]
        return Path(snapshot_download(name, allow_patterns=kinds))
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError

    try:
        chosen = gguf.choose(HfApi().list_repo_files(name), wanted)
    except (EngineError, HfHubHTTPError, ValueError):
        raise
    except Exception:  # there are many ways to be offline. It may be here already
        for path in _snapshots(name):
            found = [str(f.relative_to(path)) for f in path.rglob("*.gguf")]
            found = [name for name in found if not is_projector(name)]
            if found:
                return path / gguf.choose(found, wanted)[0]
        raise
    return Path(snapshot_download(name, allow_patterns=chosen)) / chosen[0]


def _snapshots(name: str) -> list[Path]:
    """What was downloaded of a model, the newest first."""
    from huggingface_hub.constants import HF_HUB_CACHE

    folder = Path(HF_HUB_CACHE) / f"models--{name.replace('/', '--')}" / "snapshots"
    return sorted(folder.glob("*"), key=lambda path: path.stat().st_mtime, reverse=True)


def _find_gguf(folder: Path) -> Path | None:
    """The model of a folder with nothing but GGUF files."""
    files = [f.name for f in folder.glob("*.gguf")]
    if not files or (folder / "config.json").exists():
        return None
    return folder / gguf.choose(files)[0]


def _open(path: Path) -> Path | gguf.File:
    """Reads a GGUF file only once for both the tokenizer and the model."""
    return gguf.File(path) if path.suffix == ".gguf" else path


class LLM:
    """Runs many prompts together.

    >>> llm = LLM("mlx-community/Qwen3-0.6B-4bit")
    >>> llm.generate(["The capital of France is"], max_tokens=16)
    """

    def __init__(
        self,
        model: str,
        draft: str | None = None,
        guesses: int | None = None,
        rerank: bool | None = None,
        mmproj: str | None = None,
        **options,
    ):
        """draft is a small model with the same tokens, or a guesser trained for this model. While
        there is only one request, it guesses what the large one will say, which can then check
        several tokens at a time.
        guesses is how many, from 1 to 7. The default is 7 with a trained guesser, and otherwise
        4. With a small model, 6 or 7 are faster for texts that are easy to guess, but the large
        one rounds differently then, which can change an answer.
        rerank says whether the model is one that ranks documents. By default, its files and its
        name decide.
        mmproj is for models in GGUF format, which have what they need for images and sound in
        another file. It is that file, or a Hugging Face id whose file is downloaded. A part of the
        name can stand after a colon, as in "unsloth/Qwen3.8-27B-GGUF:BF16". Without it, a file
        that is next to the model is used if its name has mmproj in it.
        """
        if guesses is not None and not 1 <= guesses <= MOST_GUESSES:
            raise EngineError(f"guesses must be from 1 to {MOST_GUESSES}")
        path = _open(resolve(model))
        projector = missing = None
        if isinstance(path, gguf.File):
            projector, missing = open_projector(path, mmproj)
        elif mmproj:
            raise EngineError("mmproj files are only for models in GGUF format")
        self.text = Text(path)
        self.draft = self.senses = None
        if isinstance(path, Path) and is_encoder(json.loads((path / "config.json").read_text())):
            if draft:
                raise EngineError("this model makes no text that a draft model could guess")
            # The other options are for the KV cache and for generating.
            options = {k: v for k, v in options.items() if k in ("max_context", "tensor")}
            self.model = Encoder(path, **options)
            if rerank is not None and rerank != self.model.can_rank:
                raise EngineError(
                    f"this model {'cannot rank' if rerank else 'only ranks'} documents"
                )
            self.scheduler = Batches(self.model)
            self.guides = Guides(self.text, self.model.config.vocab)
            return
        if rerank or (rerank is None and answers_yes_or_no(model, path, self.text)):
            options["answers"] = prepare(path, self.text)
            if draft:
                raise EngineError("a model that ranks documents has no use for a draft model")
        guesser = None
        if draft:
            guesser = resolve(draft)
            config = guesser / "config.json"
            if not config.exists() or not is_trained_guesser(json.loads(config.read_text())):
                guesser = None
        self.draft = self._load_draft(draft, options) if draft and not guesser else None
        try:
            reserved = self.draft.bytes if self.draft else 0
            self.model = Model(
                path, reserved=reserved, guesser=guesser, projector=projector, **options
            )
            if self.draft and self.model.config.vocab != self.draft.config.vocab:
                raise EngineError("the draft model has other tokens than the model")
        except BaseException:
            if self.draft:
                self.draft.close()
            raise
        helper = Trained(self.model) if guesser else Draft(self.draft) if self.draft else None
        if guesses is None:
            guesses = MOST_GUESSES if guesser and self.model.config.exact else GUESSES
        self.scheduler = Scheduler(self.model, guesser=Guesser(helper, guesses) if helper else None)
        self.guides = Guides(self.text, self.model.config.vocab)
        self.senses = Senses(projector or path, self.model, missing)

    def _load_draft(self, draft: str, options: dict) -> Model:
        if options.get("max_seqs", ALWAYS + 1) <= ALWAYS:
            raise EngineError(f"a draft model needs max_seqs of {ALWAYS + 1} or more")
        path = _open(resolve(draft))
        if Text(path).tokenizer.get_vocab() != self.text.tokenizer.get_vocab():
            raise EngineError("the draft model has other tokens than the model")
        model = Model(path, **{**options, "max_seqs": 1, "kv_gb": None})
        if model.config.states or not model.can_generate:
            model.close()
            raise EngineError("this model cannot be a draft model")
        return model

    def run(self, requests: list[Request]) -> list[Request]:
        for request in requests:
            self.scheduler.add(request)
        while self.scheduler.busy:
            self.scheduler.step()
        for request in requests:
            if request.finish_reason == "error":
                raise EngineError(request.error)
        return requests

    def generate(self, prompts: list[str], schema: dict | None = None, **sampling) -> list[str]:
        """With a JSON schema, every answer follows it, unless max_tokens cuts the answer off."""
        requests = [
            Request(self.text.encode(p), stop_ids=self.text.stop_ids, **sampling) for p in prompts
        ]
        if schema is not None:
            for request in requests:
                request.guide = self.guides.make(schema, request.prompt)
        return [self.text.decode(r.output) for r in self.run(requests)]

    def chat(self, messages: list[dict], schema: dict | None = None, **sampling) -> str:
        """Answers a chat, whose messages look like those of the OpenAI API.

        Some models also take images and sounds, as parts of a message's content like
        {"type": "image", "image": "photo.jpg"} and {"type": "audio", "audio": "voice.wav"}.
        Both can be a path or the bytes of a file. An image can also be a PIL image, and a sound
        a float array with 16,000 samples per second.
        """
        messages, media = take_media(messages, local=True)
        if media:
            if self.senses is None:
                raise ValueError("this model cannot answer")
            prompt, inserts = self.senses.read(self.text, messages, media)
        else:
            prompt, inserts = self.text.encode_chat(messages), []
        request = Request(prompt, stop_ids=self.text.stop_ids, inserts=inserts, **sampling)
        if schema is not None:
            request.guide = self.guides.make(schema, prompt)
        return self.text.decode(self.run([request])[0].output)

    def embed(self, texts: list[str | list[int]], dimensions: int | None = None) -> np.ndarray:
        """Returns one vector per text, as rows of a float32 array.

        They have unit length, unless the files of the model say that it does without.
        """
        size = self.model.config.dim if dimensions is None else dimensions
        if size < 1:
            raise ValueError("dimensions must be at least 1")
        prompts = [self.text.encode(t) if isinstance(t, str) else t for t in texts]
        requests = self.run([Request(p, embed=size) for p in prompts])
        return np.array([r.vector for r in requests], np.float32).reshape(-1, size)

    def rerank(
        self, query: str, documents: list[str], instruction: str | None = None
    ) -> np.ndarray:
        """Returns how well each document fits the query, as float32. Higher is better.

        Some models take an instruction, which says in English what to look for.
        """
        if not self.model.can_rank:
            raise ValueError("this model cannot rank documents")
        pairs = [self.text.encode_pair(query, d, instruction) for d in documents]
        requests = self.run([Request(ids, rank=True, types=types) for ids, types in pairs])
        return np.array([r.score for r in requests], np.float32)

    def hidden_states(self, text: str | list[int]) -> np.ndarray:
        """Returns the hidden states of a text between all layers, as float32.

        The shape is [layers + 1][tokens][dim]. The first are the embeddings that go into the
        first layer, and the last are what the last layer made, before the final norm.
        Nothing else can run at the same time.
        """
        if isinstance(self.model, Encoder):
            raise ValueError("this only works with language models")
        tokens = self.text.encode(text) if isinstance(text, str) else text
        model, pool, c = self.model, self.scheduler.pool, self.model.config
        if self.scheduler.busy:
            raise ValueError("other requests are running")
        if not 1 <= len(tokens) <= model.max_context:
            raise ValueError(f"the text must have 1 to {model.max_context} tokens")
        if c.states:
            raise ValueError("models with linear attention are not supported here yet")
        self.scheduler.make_room(-(-len(tokens) // BLOCK_TOKENS))
        blocks = [pool.allocate() for _ in range(0, len(tokens), BLOCK_TOKENS)]
        table = blocks + [0] * (c.max_blocks - len(blocks))
        parts = []
        try:
            model.set_trace(True)
            for start in range(0, len(tokens), c.max_tokens):
                part = tokens[start : start + c.max_tokens]
                n = len(part)
                slot = model.submit(part, range(start, start + n), [0] * n, [table], [], [], [])
                model.wait(slot, 0)
                parts.append(model.trace(n))
        finally:
            model.set_trace(False)
            pool.release(blocks)
        return np.concatenate(parts, axis=1)

    def close(self):
        self.model.close()
        if self.draft:
            self.draft.close()
