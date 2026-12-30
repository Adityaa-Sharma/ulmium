"""The servers for images and videos, with models that only draw their seed."""

import base64
import io
import threading
import time

import numpy as np
import pytest
from PIL import Image
from starlette.testclient import TestClient

from ulmium import media


class FakeImages:
    def __init__(self):
        self.calls, self.gate, self.began = [], threading.Event(), threading.Event()
        self.gate.set()

    def generate(self, prompt, height, width, steps, seed, images=(), strength=None):
        self.began.set()
        self.gate.wait(10)
        if prompt == "break":
            raise RuntimeError("the GPU is gone")
        if strength is not None and not images:
            raise ValueError("a strength needs an image")
        self.calls.append((prompt, height, width, steps, seed, images, strength))
        if height is None:
            height, width = images[0].shape[:2] if images else (64, 96)
        return np.full((height, width, 3), seed % 256, np.uint8)


class FakeVideos:
    def __init__(self):
        self.calls, self.gate, self.began = [], threading.Event(), threading.Event()
        self.gate.set()
        self.progress = 0.0

    def generate(self, prompt, height, width, frames, rate, seed, image=None):
        self.progress = 0.5
        self.began.set()
        self.gate.wait(10)
        if prompt == "break":
            raise RuntimeError("the GPU is gone")
        self.calls.append((prompt, height, width, frames, rate, seed, image))
        return np.zeros((frames, 2, 2, 3), np.uint8), np.zeros((10, 2), np.float32)


@pytest.fixture
def images():
    model = FakeImages()
    app = media.create_image_app(model, "fake")
    with TestClient(app) as client:
        yield client, model
    model.gate.set()
    app.state.worker.stop()


@pytest.fixture
def videos(monkeypatch):
    def write(path, frames, rate, samples):
        path.write_bytes(b"movie of %d frames" % len(frames))

    monkeypatch.setattr(media, "write_mp4", write)
    model = FakeVideos()
    app = media.create_video_app(model, "fake")
    with TestClient(app) as client:
        yield client, model
    model.gate.set()
    app.state.worker.stop()


def picture(height=48, width=80, value=9, form="PNG") -> bytes:
    file = io.BytesIO()
    Image.fromarray(np.full((height, width, 3), value, np.uint8)).save(file, form)
    return file.getvalue()


def as_url(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode()


def opened(item):
    return Image.open(io.BytesIO(base64.b64decode(item["b64_json"])))


def ended(client, video):
    for _ in range(500):
        got = client.get(f"/v1/videos/{video}").json()
        if got["status"] in ("completed", "failed"):
            return got
        time.sleep(0.01)
    raise TimeoutError


def test_generations(images):
    client, model = images
    body = {"prompt": "a fox", "size": "128x64", "n": 2, "seed": 7, "steps": 3}
    got = client.post("/v1/images/generations", json=body).json()
    assert got["size"] == "128x64" and got["output_format"] == "png"
    assert [x["seed"] for x in got["data"]] == [7, 8]
    for item, seed in zip(got["data"], (7, 8), strict=True):
        image = opened(item)
        assert image.size == (128, 64) and image.getpixel((0, 0)) == (seed,) * 3
    assert model.calls[0][:5] == ("a fox", 64, 128, 3, 7)


def test_formats(images):
    client, _ = images
    for form in ("png", "jpeg", "webp"):
        body = {"prompt": "a fox", "output_format": form, "output_compression": 50}
        got = client.post("/v1/images/generations", json=body).json()
        assert opened(got["data"][0]).format == form.upper()


def test_edits_from_a_form(images):
    client, model = images
    files = [("image[]", ("a.png", picture(value=1))), ("image[]", ("b.jpg", picture(form="JPEG")))]
    data = {"prompt": "swap them", "seed": "5", "n": "1", "size": "auto"}
    got = client.post("/v1/images/edits", data=data, files=files).json()
    assert got["size"] == "80x48"
    prompt, *_, seed, seen, strength = model.calls[0]
    assert (prompt, seed, strength) == ("swap them", 5, None)
    assert [x.shape for x in seen] == [(48, 80, 3)] * 2 and seen[0][0, 0, 0] == 1
    files = {"image": ("a.png", picture())}
    data["strength"] = "0.4"
    assert client.post("/v1/images/edits", data=data, files=files).status_code == 200
    assert model.calls[1][-1] == 0.4


def test_edits_from_json(images):
    client, model = images
    body = {"prompt": "make it blue", "images": [{"image_url": as_url(picture())}]}
    assert client.post("/v1/images/edits", json=body).status_code == 200
    assert model.calls[0][5][0].shape == (48, 80, 3)


@pytest.mark.parametrize(
    "url",
    ["https://example.com/a.png", "file:///etc/passwd", "/etc/passwd", "data:image/png,abc",
     "data:image/png;base64,!!", as_url(b"not an image"), None, 5],
)  # fmt: skip
def test_nothing_is_fetched(images, url):
    client, model = images
    body = {"prompt": "x", "images": [{"image_url": url}]}
    got = client.post("/v1/images/edits", json=body)
    assert got.status_code == 400 and got.json()["error"]["type"] == "invalid_request_error"
    # A path in a form is text and not a file.
    got = client.post("/v1/images/edits", data={"prompt": "x", "image": "/etc/passwd"})
    assert got.status_code == 400 and not model.calls


@pytest.mark.parametrize(
    "body",
    [{}, {"prompt": ""}, {"prompt": 5}, {"prompt": "x" * 32001}, {"prompt": "x", "size": "big"},
     {"prompt": "x", "size": "100x100"}, {"prompt": "x", "size": "0x0"},
     {"prompt": "x", "size": "8192x8192"}, {"prompt": "x", "size": 512}, {"prompt": "x", "n": 11},
     {"prompt": "x", "n": 1.5}, {"prompt": "x", "steps": 0}, {"prompt": "x", "seed": -1},
     {"prompt": "x", "stream": True}, {"prompt": "x", "response_format": "url"},
     {"prompt": "x", "background": "transparent"}, {"prompt": "x", "output_format": "gif"},
     {"prompt": "x", "strength": 0.5}, {"prompt": "x", "mask": {"file_id": "a"}}, [1]],
)  # fmt: skip
def test_bad_image_requests(images, body):
    client, model = images
    assert client.post("/v1/images/generations", json=body).status_code == 400
    assert not model.calls


def test_limits(images, monkeypatch):
    client, model = images
    many = [{"image_url": as_url(picture())}] * (media.MOST_IMAGES + 1)
    assert client.post("/v1/images/edits", json={"prompt": "x", "images": many}).status_code == 400
    many = [("image[]", ("a.png", picture()))] * (media.MOST_IMAGES + 1)
    assert client.post("/v1/images/edits", data={"prompt": "x"}, files=many).status_code == 400
    assert client.post("/v1/images/edits", json={"prompt": "x"}).status_code == 400
    monkeypatch.setattr(media, "MOST_BYTES", 1000)
    body = {"prompt": "x" * 2000}
    assert client.post("/v1/images/generations", json=body).status_code == 413
    files = {"image": ("a.png", bytes(2000))}
    got = client.post("/v1/images/edits", data={"prompt": "x"}, files=files)
    assert got.status_code == 413 and not model.calls


def test_others_do_not_wait(images, monkeypatch):
    client, model = images
    model.gate.clear()
    results = []

    def ask():
        results.append(client.post("/v1/images/generations", json={"prompt": "slow"}))

    thread = threading.Thread(target=ask)
    thread.start()
    assert model.began.wait(5)
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/v1/models").json()["data"][0]["id"] == "fake"
    monkeypatch.setattr(media, "MOST_WAITING", 1)
    got = client.post("/v1/images/generations", json={"prompt": "x", "n": 2})
    assert got.status_code == 429
    model.gate.set()
    thread.join(5)
    assert results[0].status_code == 200


def test_failed_image(images):
    client, _ = images
    got = client.post("/v1/images/generations", json={"prompt": "break"})
    assert got.status_code == 500 and "GPU" in got.json()["error"]["message"]
    assert client.post("/v1/images/generations", json={"prompt": "x"}).status_code == 200


def test_line():
    """What is cancelled before its turn never runs."""
    line, gate, ran = media.Line(), threading.Event(), []
    first = line.add(lambda: gate.wait(5))
    second, third = line.add(lambda: ran.append(2)), line.add(lambda: ran.append(3))
    assert second.cancel()
    gate.set()
    third.result(5)
    assert first.result(5) and ran == [3]
    line.stop()


def test_video(videos):
    client, model = videos
    body = {"prompt": "waves", "seconds": "2", "size": "640x384", "seed": 3}
    made = client.post("/v1/videos", json=body).json()
    assert made["object"] == "video" and made["status"] in ("queued", "in_progress", "completed")
    got = ended(client, made["id"])
    assert got["status"] == "completed" and got["progress"] == 100 and got["error"] is None
    assert got["size"] == "640x384" and got["seconds"] == "2.04" and got["seed"] == 3
    assert model.calls == [("waves", 384, 640, 49, 24.0, 3, None)]
    content = client.get(f"/v1/videos/{made['id']}/content")
    assert content.content == b"movie of 49 frames"
    assert content.headers["content-type"] == "video/mp4"
    path = f"/v1/videos/{made['id']}"
    assert client.get(path + "/content?variant=thumbnail").status_code == 400
    assert client.delete(path).json() == {
        "id": made["id"], "object": "video.deleted", "deleted": True}  # fmt: skip
    assert client.get(path).status_code == client.get(path + "/content").status_code == 404
    assert client.delete(path).status_code == 404


def test_video_from_an_image(videos):
    client, model = videos
    files = {"input_reference": ("a.png", picture())}
    made = client.post("/v1/videos", data={"prompt": "it moves"}, files=files).json()
    assert ended(client, made["id"])["status"] == "completed"
    body = {"prompt": "it moves", "input_reference": {"image_url": as_url(picture())}}
    made = client.post("/v1/videos", json=body).json()
    assert ended(client, made["id"])["status"] == "completed"
    assert [x[-1].shape for x in model.calls] == [(48, 80, 3)] * 2
    assert model.calls[0][1:5] == (512, 768, 97, 24.0)


@pytest.mark.parametrize(
    "body",
    [{}, {"prompt": "x", "size": "1280x720"}, {"prompt": "x", "size": "64x64"},
     {"prompt": "x", "seconds": 60}, {"prompt": "x", "seconds": "long"},
     {"prompt": "x", "seconds": "nan"}, {"prompt": "x", "size": "3840x2176"},
     {"prompt": "x", "frame_rate": 0}, {"prompt": "x", "input_reference": "/etc/passwd"},
     {"prompt": "x", "input_reference": {"image_url": "https://example.com/a.png"}},
     {"prompt": "x", "input_reference": {"file_id": "a"}}],
)  # fmt: skip
def test_bad_video_requests(videos, body):
    client, model = videos
    assert client.post("/v1/videos", json=body).status_code == 400
    assert not model.calls and not client.get("/v1/videos").json()["data"]


def test_videos_wait_for_each_other(videos):
    client, model = videos
    model.gate.clear()
    first, second, third = (
        client.post("/v1/videos", json={"prompt": x}).json()["id"] for x in ("a", "b", "c")
    )
    assert model.began.wait(5)
    got = client.get(f"/v1/videos/{first}").json()
    assert got["status"] == "in_progress" and got["progress"] == 50
    assert client.get(f"/v1/videos/{second}").json()["status"] == "queued"
    assert client.get(f"/v1/videos/{first}/content").status_code == 409
    assert client.delete(f"/v1/videos/{first}").status_code == 409
    assert client.delete(f"/v1/videos/{second}").status_code == 200
    page = client.get("/v1/videos?limit=1").json()
    assert page["data"][0]["id"] == third and page["has_more"]
    page = client.get(f"/v1/videos?after={third}").json()
    assert [x["id"] for x in page["data"]] == [first] and not page["has_more"]
    assert client.get("/health").status_code == 200
    model.gate.set()
    assert ended(client, third)["status"] == "completed"
    assert [x[0] for x in model.calls] == ["a", "c"]


def test_old_videos_go(videos, monkeypatch):
    client, _ = videos
    monkeypatch.setattr(media, "MOST_KEPT", 2)
    ids = []
    for i in range(4):
        ids.append(client.post("/v1/videos", json={"prompt": str(i)}).json()["id"])
        ended(client, ids[-1])
    client.app.state.worker.add(lambda: None).result(5)
    assert [x["id"] for x in client.get("/v1/videos?order=asc").json()["data"]] == ids[2:]
    folder = client.app.state.worker.folder.name
    assert len(list(media.Path(folder).iterdir())) == 2


def test_failed_video(videos):
    client, _ = videos
    made = client.post("/v1/videos", json={"prompt": "break"}).json()
    got = ended(client, made["id"])
    assert got["status"] == "failed" and got["error"]["message"] == "the GPU is gone"
    assert client.get(f"/v1/videos/{made['id']}/content").status_code == 409


def test_kind_of(tmp_path):
    from ulmium.cli import kind_of
    from ulmium.videos import FILES

    (tmp_path / "config.json").touch()
    assert kind_of(tmp_path) == "text"
    for name in ("transformer", "vae"):
        (tmp_path / name).mkdir()
    assert kind_of(tmp_path) == "image"
    folder = tmp_path / "video"
    folder.mkdir()
    for name in FILES.values():
        (folder / name).touch()
    assert kind_of(folder) == "video"


def test_kind_of_gguf():
    from ulmium.cli import kind_of

    assert kind_of("some/repository-GGUF:Q4_0") == kind_of("models/some.gguf") == "text"


def test_kind_of_downloaded(tmp_path, monkeypatch):
    """Only some files of a repository are there, and there is no network."""
    import huggingface_hub
    from huggingface_hub import constants

    from ulmium.cli import kind_of
    from ulmium.videos import FILES

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(huggingface_hub, "list_repo_files", lambda model: ["config.json"])
    folder = tmp_path / "models--some--video"
    (folder / "snapshots" / "abc").mkdir(parents=True)
    (folder / "refs").mkdir()
    (folder / "refs" / "main").write_text("abc")
    for name in FILES.values():
        (folder / "snapshots" / "abc" / name).touch()
    assert kind_of("some/video") == "video"
    assert kind_of("some/other") == "text"


@pytest.mark.parametrize("kind", ["image", "video"])
def test_serve_command(monkeypatch, capsys, kind):
    """The whole command, up to where it would wait for requests."""
    import uvicorn

    from ulmium import cli, images, videos

    made, seen = [], []

    def make(*args):
        made.append(args)
        return FakeImages() if kind == "image" else FakeVideos()

    def run(app, host, port, log_level):
        with TestClient(app) as client:
            seen.append((client.get("/v1/models").json()["data"][0]["id"], port))

    monkeypatch.setattr(cli, "kind_of", lambda model: kind)
    monkeypatch.setattr(images, "ImageModel", make)
    monkeypatch.setattr(videos, "VideoModel", make)
    monkeypatch.setattr(uvicorn, "run", run)
    line = ["ulmium", "serve", "some/model", "--port", "8123", "--lora", "a.safetensors:0.5"]
    monkeypatch.setattr("sys.argv", line)
    cli.main()
    assert seen == [("some/model", 8123)] and made[0][0] == "some/model"
    assert (
        made[0][-1] == [("a.safetensors", 0.5)] and "serving some/model" in capsys.readouterr().out
    )
