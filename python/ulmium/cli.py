"""Command line: ulmium serve | generate | bench | image | video."""

import argparse
import json
import sys
import time
from pathlib import Path

from .engine import EngineError
from .llm import LLM
from .lora import parse
from .scheduler import Request
from .text import Detokenizer


def run_server(args, app, where=""):
    import uvicorn

    print(f"serving {args.model}{where}: http://{args.host}:{args.port}/v1")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    app.state.worker.stop()


def serve(args, llm):
    from .server import create_app

    app = create_app(llm.scheduler, llm.text, args.name or args.model, llm.senses)
    run_server(args, app, f" on {llm.model.device}")


def kind_of(model: str) -> str:
    """Whether a folder or Hugging Face id has a model for images, for videos or for text."""
    from huggingface_hub import constants, list_repo_files

    from .videos import FILES

    path = Path(model).expanduser()
    if path.suffix == ".gguf" or ":" in str(model):  # a GGUF file, or one in a repository
        return "text"
    if not path.is_dir():
        # What was downloaded before answers this without a network.
        cached = Path(constants.HF_HUB_CACHE, "models--" + model.replace("/", "--"))
        main = cached / "refs" / "main"
        path = cached / "snapshots" / (main.read_text().strip() if main.exists() else "main")
    names = [x.name for x in path.iterdir()] if path.is_dir() else list_repo_files(model)
    names = {name.partition("/")[0] for name in names}
    if {"transformer", "vae"} <= names:
        return "image"
    return "video" if set(FILES.values()) <= names else "text"


def serve_media(args, kind):
    from . import media
    from .images import ImageModel
    from .videos import VideoModel

    name = args.name or args.model
    if kind == "image":
        model = ImageModel(args.model, args.int8, args.lora)
        app = media.create_image_app(model, name)
    else:
        model = VideoModel(args.model, args.text_encoder, args.int8, args.lora)
        app = media.create_video_app(model, name)
    run_server(args, app)


def generate(args, llm):
    messages = [{"role": "user", "content": args.prompt}]
    prompt = llm.text.encode(args.prompt) if args.raw else llm.text.encode_chat(messages)
    request = Request(
        prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        stop_ids=llm.text.stop_ids,
    )
    llm.scheduler.add(request)
    detokenizer = Detokenizer(llm.text)
    while llm.scheduler.busy:
        for r, tokens in llm.scheduler.step():
            print(detokenizer.add(tokens, bool(r.finish_reason)), end="", flush=True)
    print()


def measure(llm, prompt_tokens: int, output_tokens: int, concurrency: int, salt: int) -> dict:
    """Times a batch of equal requests with distinct random prompts."""
    import numpy as np

    rng = np.random.default_rng([salt, prompt_tokens, concurrency])
    high = min(llm.model.config.vocab, 50000)
    prompts = rng.integers(0, high, (concurrency, prompt_tokens)).tolist()
    requests = [Request(p, max_tokens=output_tokens) for p in prompts]
    scheduler = llm.scheduler
    gpu = scheduler.gpu_seconds
    start = time.perf_counter()
    for r in requests:
        scheduler.add(r)
    first = {}
    ready = None  # when every request has its first token
    late = 0  # tokens made after that
    while scheduler.busy:
        changed = scheduler.step()
        now = time.perf_counter()
        for r, tokens in changed:
            first.setdefault(id(r), now - start)
            if ready is not None:
                late += len(tokens)
        if ready is None and len(first) == concurrency:
            ready = now
    end = time.perf_counter()
    return {
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "concurrency": concurrency,
        "prefill_tok_s": concurrency * prompt_tokens / (ready - start),
        "decode_tok_s": late / (end - ready) if late else 0.0,
        "ttft_ms": 1000 * sum(first.values()) / concurrency,
        "total_s": end - start,
        "gpu_busy": (scheduler.gpu_seconds - gpu) / (end - start),
    }


def bench(args, llm):
    measure(llm, 64, 8, 1, 0)  # warm up
    rows = []
    for concurrency in args.concurrency:
        for prompt in args.prompt_tokens:
            runs = [
                measure(llm, prompt, args.output_tokens, concurrency, 1 + i)
                for i in range(args.repeat)
            ]
            runs.sort(key=lambda r: r["total_s"])
            rows.append(runs[len(runs) // 2])
    if args.json:
        print(json.dumps({"device": llm.model.device, "model": args.model, "rows": rows}, indent=2))
        return
    print(f"{args.model} on {llm.model.device}, median of {args.repeat}")
    print(
        f"{'batch':>5} {'prompt':>7} {'prefill tok/s':>14} {'decode tok/s':>13} {'TTFT ms':>8} {'GPU busy':>9}"
    )
    for r in rows:
        print(
            f"{r['concurrency']:>5} {r['prompt_tokens']:>7} {r['prefill_tok_s']:>14.0f} "
            f"{r['decode_tok_s']:>13.1f} {r['ttft_ms']:>8.1f} {r['gpu_busy']:>9.0%}"
        )


def size(args):
    try:
        width, height = (int(n) for n in args.size.lower().split("x"))
    except ValueError:
        raise ValueError("--size must look like 1024x768") from None
    return width, height


def image(args):
    from .images import ImageModel, write_png

    width, height = size(args) if args.size else (None, None)
    model = ImageModel(args.model, args.int8, args.lora)
    pixels = model.generate(args.prompt, height, width, args.steps, args.seed,
                            images=args.image, strength=args.strength)  # fmt: skip
    write_png(args.output, pixels)
    print(f"{args.output}: {model.seconds['total']:.1f} s")


def video(args):
    from .videos import VideoModel, write_mp4

    model = VideoModel(args.model, args.text_encoder, args.int8, args.lora)
    width, height = size(args)
    frames, samples = model.generate(
        args.prompt, height, width, args.frames, args.frame_rate, args.seed, image=args.image
    )
    write_mp4(args.output, frames, args.frame_rate, samples)
    print(f"{args.output}: {model.seconds['total']:.1f} s")


def main():
    parser = argparse.ArgumentParser(prog="ulmium")
    commands = parser.add_subparsers(required=True)

    def command(name, run, help):
        p = commands.add_parser(name, help=help)
        p.set_defaults(run=run)
        p.add_argument(
            "model",
            help="checkpoint folder, GGUF file or Hugging Face id. With GGUF, a file can be picked "
            "after a colon, as in unsloth/Qwen3-14B-GGUF:Q4_0",
        )
        p.add_argument("--max-context", type=int, default=8192, help="tokens per request")
        p.add_argument("--max-seqs", type=int, default=32, help="requests generating at once")
        p.add_argument(
            "--max-tokens-per-step",
            type=int,
            default=1024,
            help="prompts get half of this while other requests generate",
        )
        p.add_argument("--kv-gb", type=float, help="KV cache size (default: grows as needed)")
        p.add_argument(
            "--image-tokens",
            type=int,
            default=1024,
            help="most tokens of an image with Qwen3.5 and later and Mistral Small, from 64 to 16384. Each "
            "stands for 32 by 32 pixels, or 28 by 28 with Mistral, and larger images are scaled down. More show finer details, but "
            "twice as many take four times as long to look at. 0 turns images and sound off for all "
            "models, which leaves more memory for text (default: 1024)",
        )
        p.add_argument(
            "--mmproj",
            metavar="FILE",
            help="for images and sound with a GGUF model: its mmproj file, or a Hugging Face id to "
            "download it from, as in unsloth/Qwen3.8-27B-GGUF:BF16. One that is next to the model "
            "is found without this",
        )
        p.add_argument(
            "--no-int8",
            dest="int8",
            action="store_false",
            help="read prompts with 16-bit instead of 8-bit activations: slower, a little more exact",
        )
        p.add_argument(
            "--draft",
            metavar="MODEL",
            help="a small model with the same tokens, or a DFlash 2 guesser trained for this model, "
            "which makes a single request faster",
        )
        p.add_argument(
            "--guesses",
            type=int,
            help="with --draft: tokens to guess at a time, up to 7. With a small model, 6 and 7 "
            "can change answers slightly (default: 7 with a trained guesser, otherwise 4)",
        )
        return p

    def add_loras(p):
        p.add_argument(
            "--lora",
            type=parse,
            action="append",
            default=[],
            metavar="FILE[:STRENGTH]",
            help="a LoRA for an image or video model, as in style.safetensors:0.8. "
            "Can be given several times",
        )

    def add_text_encoder(p):
        p.add_argument(
            "--text-encoder",
            default="mlx-community/gemma-3-12b-it-4bit",
            help="for LTX-2.3: a folder or Hugging Face id of Gemma 3 12B",
        )

    p = command("serve", serve, "start an OpenAI-compatible server for text, images or videos")
    add_loras(p)
    add_text_encoder(p)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--name", help="model name to report")
    p.add_argument(
        "--rerank",
        action="store_true",
        default=None,
        help="the model is a Qwen3-Reranker, if its files and name do not say so",
    )

    p = command("generate", generate, "answer one prompt")
    p.add_argument("prompt")
    p.add_argument("--raw", action="store_true", help="skip the chat template")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0)

    p = command("bench", bench, "measure speed")
    p.add_argument("--prompt-tokens", type=int, nargs="+", default=[128, 1024])
    p.add_argument("--output-tokens", type=int, default=128)
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 16])
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--json", action="store_true")

    def maker(name, run, help, model, output, size, multiple):
        p = commands.add_parser(name, help=help)
        p.set_defaults(make=run)
        p.add_argument("model", help=f"{model}: a folder or Hugging Face id")
        p.add_argument("prompt")
        p.add_argument("-o", "--output", default=output, help="the file to write")
        p.add_argument("--size", default=size, help=f"width x height, in multiples of {multiple}")
        p.add_argument("--seed", type=int, default=0)
        add_loras(p)
        p.add_argument(
            "--no-int8",
            dest="int8",
            action="store_false",
            help="use 16-bit instead of 8-bit activations: slower, a little more exact",
        )
        return p

    p = maker("image", image, "make an image from text, or change one",
              "FLUX.2 klein 4B or Z-Image-Turbo", "image.png", None,
              "16 (default: 1024x1024, or the shape of the first --image)")  # fmt: skip
    p.add_argument(
        "--image",
        action="append",
        default=[],
        metavar="FILE",
        help="an image to change. FLUX.2 klein can take several",
    )
    p.add_argument(
        "--strength",
        type=float,
        help="with Z-Image-Turbo and --image: how much may change, up to 1 (default: 0.6)",
    )
    p.add_argument("--steps", type=int, help="default: what the model was made for")

    p = maker("video", video, "make a video with sound from text, or from an image too", "LTX-2.3", "video.mp4",
              "768x512", 64)  # fmt: skip
    p.add_argument("--frames", type=int, default=97, help="8 times any number, plus 1")
    p.add_argument("--image", metavar="FILE", help="an image to start the video from")
    p.add_argument("--frame-rate", type=float, default=24.0)
    add_text_encoder(p)

    args = parser.parse_args()
    if hasattr(args, "make"):
        try:
            return args.make(args)
        except (EngineError, ValueError) as error:
            sys.exit(f"error: {error}")
    if args.run is serve:
        try:
            kind = kind_of(args.model)
            if kind != "text":
                return serve_media(args, kind)
        except (EngineError, ValueError, OSError) as error:
            sys.exit(f"error: {error}")
        if args.lora:
            sys.exit("error: --lora is for image and video models")
    try:
        llm = LLM(
            args.model,
            max_context=args.max_context,
            max_seqs=args.max_seqs,
            max_tokens=args.max_tokens_per_step,
            kv_gb=args.kv_gb,
            int8=args.int8,
            image_tokens=args.image_tokens,
            draft=args.draft,
            guesses=args.guesses,
            rerank=getattr(args, "rerank", None),
            mmproj=args.mmproj,
        )
    except EngineError as error:
        sys.exit(f"error: {error}")
    try:
        args.run(args, llm)
    except ValueError as error:
        sys.exit(f"error: {error}")
    finally:
        llm.close()


if __name__ == "__main__":
    main()
