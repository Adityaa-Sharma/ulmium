"""Reads WAV files."""

import math

import numpy as np

RATE = 16000  # samples per second that models hear
MOST_SECONDS = 30
RATES = 1000, 384000
PCM, FLOAT, EXTENSIBLE = 1, 3, 0xFFFE
TAPS, BETA = 32, 9.0  # of the filter for other rates: zero crossings on each side, and its window


class SoundError(ValueError):
    """A sound that cannot be read."""


def read_wav(raw: bytes) -> np.ndarray:
    """The samples of a WAV file from -1 to 1, with its channels mixed and at RATE."""
    raw = memoryview(raw)
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise SoundError("not a WAV file")
    at, form = 12, None
    while at + 8 <= len(raw):
        name, size = bytes(raw[at : at + 4]), int.from_bytes(raw[at + 4 : at + 8], "little")
        body = raw[at + 8 : at + 8 + size]  # programs that stream leave the size too large
        if name == b"fmt ":
            form = _format(body)
        elif name == b"data":
            if not form:
                break
            return _samples(body, *form)
        at += 8 + size + size % 2
    raise SoundError("the WAV file has no sound")


def _format(body):
    if len(body) < 16:
        raise SoundError("the header of the WAV file is broken")
    kind, channels = np.frombuffer(body[:4], "<u2").tolist()
    rate, _ = np.frombuffer(body[4:12], "<u4").tolist()
    frame, bits = np.frombuffer(body[12:16], "<u2").tolist()
    if kind == EXTENSIBLE and len(body) >= 26:
        kind = int.from_bytes(body[24:26], "little")
    if (kind, bits) not in {(PCM, 8), (PCM, 16), (PCM, 24), (PCM, 32), (FLOAT, 32), (FLOAT, 64)}:
        raise SoundError("only WAV files with PCM or float samples are supported")
    if not channels or frame != channels * bits // 8:
        raise SoundError("the header of the WAV file is broken")
    if not RATES[0] <= rate <= RATES[1]:
        raise SoundError(f"the WAV file has {rate} samples per second, which is not supported")
    return kind, channels, rate, bits


def _samples(body, kind, channels, rate, bits):
    count = len(body) // (channels * bits // 8)
    if not count:
        raise SoundError("the WAV file has no sound")
    if count > MOST_SECONDS * rate:
        raise SoundError(f"a sound can have at most {MOST_SECONDS} seconds")
    body = body[: count * channels * bits // 8]
    if kind == FLOAT:
        x = np.frombuffer(body, f"<f{bits // 8}").astype(np.float64)
        if not np.isfinite(x).all():
            raise SoundError("the WAV file has samples that are no numbers")
    elif bits == 8:
        x = np.frombuffer(body, np.uint8) / 128.0 - 1
    elif bits == 24:
        parts = np.frombuffer(body, np.uint8).reshape(-1, 3)
        x = np.zeros((len(parts), 4), np.uint8)
        x[:, 1:] = parts
        x = x.view("<i4")[:, 0] / 2.0**31
    else:
        x = np.frombuffer(body, f"<i{bits // 8}") / 2.0 ** (bits - 1)
    return resample(x.reshape(count, channels).mean(1), rate).astype(np.float32)


def resample(x: np.ndarray, rate: int) -> np.ndarray:
    """Changes the rate to RATE, without what the new one cannot hold."""
    if rate == RATE:
        return x
    shared = math.gcd(rate, RATE)
    up, down = RATE // shared, rate // shared
    count = -(-len(x) * up // down)
    cutoff = min(1.0, RATE / rate)
    side = math.ceil(TAPS / cutoff)
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, (side, side + 1)), 2 * side)
    out = np.empty(count)
    # Every up-th sample falls between the old ones at the same place, and has the same filter.
    for first in range(min(up, count)):
        places = np.arange(first, count, up) * down
        away = np.arange(1 - side, side + 1) - (first * down % up) / up
        window = np.i0(BETA * np.sqrt(np.maximum(0, 1 - (away / side) ** 2))) / np.i0(BETA)
        weights = np.sinc(away * cutoff) * window
        out[first::up] = windows[places // up + 1] @ (weights / weights.sum())
    return out
