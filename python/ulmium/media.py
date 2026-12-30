"""HTTP servers for images and videos, in the shape of OpenAI's API."""

import asyncio
import base64
import binascii
import io
import queue
import secrets
import tempfile
import threading
import time
import uuid
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from starlette.applications import Starlette
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect, Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from .engine import EngineError
from .images import read_image
from .server import _error, _number
from .videos import write_mp4

MOST_BYTES = 64 << 20  # of a request, with its images
MOST_IMAGES = 4  # to change in one request
MOST_PIXELS = 4 << 20  # of an image that is made
MOST_VIDEO = 1920 * 1088 * 121  # pixels of all frames of a video together
MOST_SECONDS = 20
MOST_WAITING = 32  # images and videos, before requests are refused
MOST_KEPT = 20  # videos that are done, before the oldest is deleted
LONGEST_PROMPT = 32000
FORMATS = {"png": "PNG", "jpeg": "JPEG", "webp": "WEBP"}


class Busy(Exception):
    """Too much is waiting already."""


class Line:
    """Runs one thing after the other on a thread of its own, as they share the GPU."""

    def __init__(self):
        self.waiting: queue.Queue = queue.Queue()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while (item := self.waiting.get()) is not None:
            future, call = item
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(call())
            except BaseException as error:  # noqa: BLE001 - goes to whoever waits for it
                future.set_exception(error)

    def check(self, count=1):
        if self.waiting.qsize() + count > MOST_WAITING:
            raise Busy("too many requests are waiting, try again later")

    def add(self, call) -> Future:
        future = Future()
        self.waiting.put((future, call))
        return future

    def stop(self):
        """Ends after what runs now."""
        while True:
            try:
                item = self.waiting.get_nowait()
            except queue.Empty:
                break
            if item:
                item[0].cancel()
        self.waiting.put(None)
        self.thread.join()


async def read_body(http: Request) -> dict:
    """The fields of a JSON object or a form. Files of a form become bytes."""
    left = MOST_BYTES

    async def receive():
        nonlocal left
        message = await http.receive()
        left -= len(message.get("body", b""))
        if left < 0:
            raise HTTPException(413, f"a request can have at most {MOST_BYTES >> 20} MB")
        return message

    limited = Request(http.scope, receive)
    kind = http.headers.get("content-type", "").partition(";")[0].strip().lower()
    if kind != "multipart/form-data":
        body = await limited.json()
        if not isinstance(body, dict):
            raise ValueError("the body must be a JSON object")
        return body
    body: dict = {}
    async with limited.form(max_files=MOST_IMAGES, max_fields=100) as form:
        for name, value in form.multi_items():
            if isinstance(value, UploadFile):
                body.setdefault(name, []).append(await value.read())
            elif name in body:
                raise ValueError(f"{name} is there more than once")
            else:
                body[name] = value
    return body


def number(body, name, default, low, high, kind=float):
    """Like _number, but forms only have text."""
    value = body.get(name)
    if isinstance(value, str):
        try:
            value = float(value) if kind is float else int(value)
        except ValueError:
            raise ValueError(f"{name} must be a number from {low} to {high}") from None
    return _number({name: value}, name, default, low, high, kind)


def parse_prompt(body) -> str:
    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a string that is not empty")
    if len(prompt) > LONGEST_PROMPT:
        raise ValueError(f"prompt can have at most {LONGEST_PROMPT} characters")
    return prompt


def parse_size(body, multiple: int, least: int):
    """Returns (width, height), or None if the model should choose."""
    size = body.get("size")
    if size in (None, "", "auto"):
        return None
    try:
        width, height = (int(n) for n in size.lower().split("x"))
    except (ValueError, AttributeError):
        raise ValueError("size must be auto or look like 1024x768") from None
    if width % multiple or height % multiple or min(width, height) < least:
        raise ValueError(f"both sides of size must be multiples of {multiple}, from {least}")
    return width, height


def parse_seed(body) -> int:
    seed = number(body, "seed", None, 0, 2**63 - 1, int)
    return secrets.randbelow(2**31) if seed is None else seed


def data_url(value) -> bytes:
    """What a data URL holds. This server never fetches anything."""
    if not isinstance(value, str) or not value.startswith("data:"):
        raise ValueError("an image must be uploaded, or given as a base64 data URL")
    head, comma, data = value.partition(",")
    if not comma or not head.endswith(";base64"):
        raise ValueError("a data URL must have base64 data")
    try:
        return base64.b64decode(data, validate=True)
    except binascii.Error:
        raise ValueError("the base64 data of an image is damaged") from None


def referenced(value) -> bytes:
    if not isinstance(value, dict) or value.get("file_id") is not None:
        raise ValueError("an image must be an object with an image_url, and file ids are unknown")
    return data_url(value.get("image_url"))


def uploaded(body, names) -> list[bytes]:
    found = []
    for name in names:
        value = body.get(name)
        if value is None:
            continue
        if not isinstance(value, list) or not all(isinstance(x, bytes) for x in value):
            raise ValueError(f"{name} must be a file")
        found += value
    return found


def refuse(body, **allowed):
    """Raises an error for what would silently do something else than asked."""
    for name, values in allowed.items():
        if body.get(name) not in (None, "", *values):
            known = " or ".join(str(v).lower() for v in values)
            raise ValueError(f"{name} must be {known}" if known else f"{name} is not supported")


def encoded(pixels: np.ndarray, form: str, quality: int) -> str:
    from PIL import Image

    file = io.BytesIO()
    more = {} if form == "png" else {"quality": quality}
    Image.fromarray(pixels).save(file, FORMATS[form], **more)
    return base64.b64encode(file.getvalue()).decode()


def answered(route):
    """Turns the errors of a route into answers."""

    async def run(http):
        try:
            return await route(http)
        except (ValueError, TypeError) as error:
            return _error(str(error), 400)
        except HTTPException as error:
            return _error(error.detail, error.status_code)
        except Busy as error:
            return _error(str(error), 429)
        except ClientDisconnect:
            return Response(status_code=499)
        except (EngineError, RuntimeError, OSError, MemoryError) as error:
            return _error(str(error) or type(error).__name__, 500)

    return run


async def gone(http):
    """Returns when the client has closed its connection."""
    while (await http.receive())["type"] != "http.disconnect":
        pass


def about(name: str) -> list[Route]:
    started = int(time.time())

    async def models(http):
        entry = {"id": name, "object": "model", "created": started, "owned_by": "ulmium"}
        return JSONResponse({"object": "list", "data": [entry]})

    async def health(http):
        return JSONResponse({"status": "ok"})

    return [Route("/v1/models", models), Route("/health", health)]


def create_image_app(model, name: str) -> Starlette:
    """model is an ImageModel."""
    line = Line()

    async def make(http, body, images):
        refuse(body, stream=(False, "false"), response_format=("b64_json",),
               background=("auto", "opaque"), mask=(), partial_images=(0, "0"))  # fmt: skip
        prompt, seed = parse_prompt(body), parse_seed(body)
        count = number(body, "n", 1, 1, 10, int)
        steps = number(body, "steps", None, 1, 100, int)
        strength = number(body, "strength", None, 0, 1)
        form = body.get("output_format") or "png"
        if form not in FORMATS:
            raise ValueError(f"output_format must be one of {', '.join(FORMATS)}")
        quality = number(body, "output_compression", 100, 0, 100, int)
        size = parse_size(body, 16, 64)
        if size and size[0] * size[1] > MOST_PIXELS:
            raise ValueError(f"an image can have at most {MOST_PIXELS >> 20} megapixels")
        width, height = size or (None, None)
        images = [await asyncio.to_thread(read_image, x) for x in images]
        line.check(count)

        def one(seed):
            pixels = model.generate(prompt, height, width, steps, seed,
                                    images=images, strength=strength)  # fmt: skip
            return pixels.shape, encoded(pixels, form, quality)

        # Each image waits by itself, so those of others can go between.
        futures = [line.add(lambda s=seed + i: one(s)) for i in range(count)]
        made = asyncio.gather(*(asyncio.wrap_future(f) for f in futures))
        left = asyncio.ensure_future(gone(http))
        try:
            await asyncio.wait([made, left], return_when=asyncio.FIRST_COMPLETED)
            if not made.done():
                raise ClientDisconnect
            results = made.result()
        finally:
            for future in (left, made, *futures):
                future.cancel()
            await asyncio.gather(left, made, return_exceptions=True)
        height, width, _ = results[0][0]
        return JSONResponse(
            {
                "created": int(time.time()),
                "model": name,
                "background": "opaque",
                "output_format": form,
                "size": f"{width}x{height}",
                "data": [{"b64_json": data, "seed": seed + i}
                         for i, (_, data) in enumerate(results)],
            }
        )  # fmt: skip

    @answered
    async def generations(http):
        return await make(http, await read_body(http), [])

    @answered
    async def edits(http):
        body = await read_body(http)
        images = uploaded(body, ("image", "image[]"))
        given = body.get("images") or []
        if not isinstance(given, list):
            raise ValueError("images must be a list")
        if not images:
            images = [referenced(x) for x in given]
        if not 1 <= len(images) <= MOST_IMAGES:
            raise ValueError(f"give 1 to {MOST_IMAGES} images to change")
        return await make(http, body, images)

    app = Starlette(
        routes=[
            Route("/v1/images/generations", generations, methods=["POST"]),
            Route("/v1/images/edits", edits, methods=["POST"]),
            *about(name),
        ]
    )
    app.state.worker = line
    return app


@dataclass
class Video:
    """A video that was asked for."""

    prompt: str
    size: tuple[int, int]
    frames: int
    rate: float
    seed: int
    id: str = field(default_factory=lambda: "video_" + uuid.uuid4().hex)
    created: int = field(default_factory=lambda: int(time.time()))
    completed: int | None = None
    status: str = "queued"
    error: str | None = None
    future: Future | None = None

    def shown(self, name, progress) -> dict:
        error = {"code": "generation_failed", "message": self.error} if self.error else None
        return {
            "id": self.id,
            "object": "video",
            "model": name,
            "status": self.status,
            "progress": {"completed": 100, "in_progress": progress}.get(self.status, 0),
            "created_at": self.created,
            "completed_at": self.completed,
            "expires_at": None,
            "prompt": self.prompt,
            "size": f"{self.size[0]}x{self.size[1]}",
            "seconds": f"{self.frames / self.rate:.3g}",
            "seed": self.seed,
            "remixed_from_video_id": None,
            "error": error,
        }


class Videos(Line):
    """Makes videos and keeps the newest of them in a folder that goes with the server."""

    def __init__(self, model):
        self.model = model
        self.folder = tempfile.TemporaryDirectory(prefix="ulmium-")
        self.all: dict[str, Video] = {}  # the oldest first
        super().__init__()

    def file(self, video: Video) -> Path:
        return Path(self.folder.name, video.id + ".mp4")

    def start(self, video: Video, image):
        self.check()
        self.all[video.id] = video
        video.future = self.add(lambda: self._make(video, image))

    def _make(self, video, image):
        self.model.progress = 0.0
        video.status = "in_progress"
        try:
            width, height = video.size
            frames, samples = self.model.generate(
                video.prompt, height, width, video.frames, video.rate, video.seed, image=image
            )
            write_mp4(self.file(video), frames, video.rate, samples)
            status = "completed"
        except Exception as error:  # noqa: BLE001 - whoever asks for the video sees it
            video.error = str(error) or type(error).__name__
            status = "failed"
        video.completed = int(time.time())
        video.status = status
        ended = [v for v in list(self.all.values()) if v.completed]
        for old in ended[: max(0, len(ended) - MOST_KEPT)]:
            self.remove(old)

    def remove(self, video):
        self.all.pop(video.id, None)
        self.file(video).unlink(missing_ok=True)

    def stop(self):
        super().stop()
        self.folder.cleanup()


def create_video_app(model, name: str) -> Starlette:
    """model is a VideoModel."""
    videos = Videos(model)

    def shown(video):
        return JSONResponse(video.shown(name, round(99 * model.progress)))

    def find(http) -> Video:
        video = videos.all.get(http.path_params["id"])
        if video is None:
            raise HTTPException(404, "there is no such video")
        return video

    @answered
    async def create(http):
        body = await read_body(http)
        prompt = parse_prompt(body)
        rate = number(body, "frame_rate", 24.0, 1, 120)
        seconds = number(body, "seconds", 4.0, 0.1, MOST_SECONDS)
        width, height = parse_size(body, 64, 128) or (768, 512)
        frames = max(1, round(seconds * rate / 8)) * 8 + 1
        if width * height * frames > MOST_VIDEO:
            raise ValueError(
                "a video can have at most as many pixels as 121 frames of 1920x1088: "
                "ask for a smaller size or fewer seconds"
            )
        reference = body.get("input_reference")
        image = None
        if isinstance(reference, dict):
            image = referenced(reference)
        elif reference not in (None, ""):
            files = uploaded(body, ["input_reference"])
            if len(files) != 1:
                raise ValueError("a video can start from one image only")
            image = files[0]
        if image is not None:
            image = await asyncio.to_thread(read_image, image)
        video = Video(prompt, (width, height), frames, rate, parse_seed(body))
        videos.start(video, image)
        return shown(video)

    @answered
    async def every(http):
        limit = number(http.query_params, "limit", 20, 0, 100, int)
        order = http.query_params.get("order", "desc")
        if order not in ("asc", "desc"):
            raise ValueError("order must be asc or desc")
        found = list(videos.all.values())[:: 1 if order == "asc" else -1]
        after = http.query_params.get("after")
        if after:
            at = [v.id for v in found].index(after) if after in videos.all else len(found)
            found = found[at + 1 :]
        page = found[:limit]
        progress = round(99 * model.progress)
        return JSONResponse(
            {
                "object": "list",
                "data": [v.shown(name, progress) for v in page],
                "first_id": page[0].id if page else None,
                "last_id": page[-1].id if page else None,
                "has_more": len(found) > len(page),
            }
        )

    @answered
    async def one(http):
        return shown(find(http))

    @answered
    async def delete(http):
        video = find(http)
        if not video.completed and not video.future.cancel():
            raise HTTPException(409, "the video is being made, wait until it is done")
        videos.remove(video)
        return JSONResponse({"id": video.id, "object": "video.deleted", "deleted": True})

    @answered
    async def content(http):
        video = find(http)
        if http.query_params.get("variant", "video") != "video":
            raise ValueError("variant must be video")
        if video.status != "completed":
            raise HTTPException(409, f"the video is not there yet: it is {video.status}")
        return FileResponse(videos.file(video), media_type="video/mp4", filename=f"{video.id}.mp4")

    app = Starlette(
        routes=[
            Route("/v1/videos", create, methods=["POST"]),
            Route("/v1/videos", every),
            Route("/v1/videos/{id}", one),
            Route("/v1/videos/{id}", delete, methods=["DELETE"]),
            Route("/v1/videos/{id}/content", content),
            *about(name),
        ]
    )
    app.state.worker = videos
    return app
