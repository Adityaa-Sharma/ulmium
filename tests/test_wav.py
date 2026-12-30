"""Checks what sound files turn into."""

import io
import struct
import wave

import numpy as np
import pytest

from ulmium.wav import MOST_SECONDS, RATE, SoundError, read_wav, resample


def tone(frequency, rate=RATE, seconds=0.5):
    return 0.5 * np.sin(2 * np.pi * frequency * np.arange(int(rate * seconds)) / rate)


def wav(x, rate=RATE, bits=16, kind=1, before=b"", size=None):
    """x has a column per channel, or one dimension."""
    x = np.asarray(x, np.float64)
    x = x[:, None] if x.ndim == 1 else x
    if kind == 3:
        raw = x.astype(f"<f{bits // 8}").tobytes()
    elif bits == 8:
        raw = np.round(x * 127 + 128).astype(np.uint8).tobytes()
    else:
        whole = np.round(x * (2.0 ** (bits - 1) - 1)).astype("<i8")
        raw = whole.view(np.uint8).reshape(-1, 8)[:, : bits // 8].tobytes()
    frame = x.shape[1] * bits // 8
    form = struct.pack("<HHIIHH", kind, x.shape[1], rate, rate * frame, frame, bits)
    chunks = b"fmt " + struct.pack("<I", 16) + form + before
    chunks += b"data" + struct.pack("<I", len(raw) if size is None else size) + raw
    return b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks


@pytest.mark.parametrize(
    "bits, kind, error",
    [(8, 1, 0.02), (16, 1, 1e-4), (24, 1, 1e-6), (32, 1, 1e-6), (32, 3, 1e-6), (64, 3, 1e-6)],
)
def test_samples(bits, kind, error):
    x = np.stack([tone(300), tone(500)], 1)
    got = read_wav(wav(x, bits=bits, kind=kind))
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, x.mean(1), atol=error)


def test_files_of_the_standard_library():
    f = io.BytesIO()
    with wave.open(f, "wb") as out:
        out.setnchannels(1), out.setsampwidth(2), out.setframerate(RATE)
        out.writeframes((tone(440) * 32767).astype("<i2").tobytes())
    np.testing.assert_allclose(read_wav(f.getvalue()), tone(440), atol=1e-4)


def test_other_chunks_and_wrong_sizes():
    x = tone(440)
    # A chunk with an odd size has another byte after it.
    extra = b"LIST" + struct.pack("<I", 5) + b"hello\0"
    np.testing.assert_allclose(read_wav(wav(x, before=extra)), x, atol=1e-4)
    # Programs that write to a pipe do not know the size.
    np.testing.assert_allclose(read_wav(wav(x, size=0xFFFFFFFF)), x, atol=1e-4)


def test_extensible_header():
    raw = wav(tone(440), bits=24)
    form = raw[20:36]
    more = struct.pack("<HHI", 22, 24, 4) + b"\1\0" + b"\0\0\0\0\x10\0\x80\0\0\xaa\0\x38\x9b\x71"
    form = b"\xfe\xff" + form[2:] + more
    raw = raw[:16] + struct.pack("<I", len(form)) + form + raw[36:]
    np.testing.assert_allclose(read_wav(raw), tone(440), atol=1e-6)


@pytest.mark.parametrize("rate", [8000, 11025, 22050, 24000, 44100, 48000, 96000])
def test_other_rates(rate):
    got = resample(tone(1000, rate), rate)
    assert len(got) == RATE // 2
    middle = slice(200, -200)  # the ends have less to go by
    np.testing.assert_allclose(got[middle], tone(1000)[middle], atol=1e-3)


@pytest.mark.parametrize("rate", [24000, 44100, 48000])
def test_what_is_too_high_goes_away(rate):
    # It would come out as a low tone otherwise.
    assert np.abs(resample(tone(10000, rate), rate)[200:-200]).max() < 1e-3


def test_short_sounds():
    for count in (1, 2, 3, 50):
        assert len(resample(np.ones(count), 48000)) == -(-count // 3)
        assert len(resample(np.ones(count), 8000)) == 2 * count


@pytest.mark.parametrize(
    "raw, reason",
    [
        (b"", "not a WAV"),
        (b"ID3 this is an MP3", "not a WAV"),
        (wav(tone(440))[:30], "header"),
        (wav(tone(440))[:36], "no sound"),
        (wav(np.zeros((0, 1))), "no sound"),
        (wav(tone(440), kind=7), "PCM or float"),
        (wav(tone(440), rate=0), "samples per second"),
        (wav(np.zeros(RATE * MOST_SECONDS + 1)), "at most 30 seconds"),
        (wav([np.nan, 0.0], bits=32, kind=3), "no numbers"),
    ],
)
def test_bad_files(raw, reason):
    with pytest.raises(SoundError, match=reason):
        read_wav(raw)


def test_broken_files_never_crash():
    rng = np.random.default_rng(0)
    good = np.frombuffer(wav(tone(440, seconds=0.01)), np.uint8)
    for _ in range(3000):
        bad = good.copy()
        bad[rng.integers(0, 44, 3)] = rng.integers(0, 256, 3)
        try:
            read_wav(bad[: rng.integers(1, len(bad))].tobytes())
        except SoundError:
            pass


def test_the_longest_sound():
    assert len(read_wav(wav(np.zeros(RATE * MOST_SECONDS)))) == RATE * MOST_SECONDS
