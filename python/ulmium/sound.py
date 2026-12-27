"""The last part of LTX-2.3's sound: from a spectrogram to samples, in two rounds.

The first makes 16,000 samples per second, and the second adds the high frequencies of 48,000.
"""

import numpy as np

from .diffusion import GROUP, ROWS, SGS, Checkpoint, Kernels
from .gpu import Program

EDGE = 32
DILATIONS = 1, 3, 5


def _wide(channels):
    return -(-channels // GROUP) * GROUP


class _Convolution:
    def __init__(self, k: Kernels, c: Checkpoint, name):
        weight = name + ".weight"
        self.real_outputs, self.taps, inputs = c.shape(weight)
        self.inputs, self.outputs = _wide(inputs), _wide(self.real_outputs)
        source = k.gpu.memory(c.size(weight))
        c.read_into(weight, source)
        self.weights = k.gpu.memory(self.outputs * self.taps * self.inputs * 2)
        p = Program()
        pipeline = k._pipeline(k.exact, "arrange_taps_" + c.kind(weight), IN=self.inputs,
                               OUT=self.outputs, TAPS=self.taps)  # fmt: skip
        p.add(pipeline, [source, self.weights], [self.real_outputs, inputs], (1, self.outputs),
              self.inputs // GROUP * self.taps)  # fmt: skip
        k.gpu.run(p)
        source.free()
        bias = np.zeros(self.outputs)
        if name + ".bias" in c:
            bias[: self.real_outputs] = c.read(name + ".bias")
        self.bias = k.floats(bias)


class Generator:
    """Convolutions that make more and more samples of fewer and fewer channels."""

    def __init__(self, k: Kernels, c: Checkpoint, root, rates):
        self.k, self.rates = k, rates

        def activation(at, channels):
            a, b = np.zeros(_wide(channels)), np.zeros(_wide(channels))
            a[:channels] = np.exp(c.read(at + ".act.alpha"))
            b[:channels] = 1 / (np.exp(c.read(at + ".act.beta")) + 1e-9)
            filters = "upsample.filter", "downsample.lowpass.filter"
            up, down = (k.floats(c.read(f"{at}.{x}").reshape(-1)) for x in filters)
            return k.floats(a), k.floats(b), up, down

        self.first = _Convolution(k, c, root + "conv_pre")
        self.stages = []
        for i in range(len(rates)):
            up, blocks = _Convolution(k, c, f"{root}ups.{i}"), []
            for j in range(3):
                at = f"{root}resblocks.{i * 3 + j}."
                blocks.append([
                    [
                        (activation(f"{at}acts{n}.{d}", up.real_outputs),
                         _Convolution(k, c, f"{at}convs{n}.{d}"))
                        for n in (1, 2)
                    ]
                    for d in range(len(DILATIONS))
                ])  # fmt: skip
            self.stages.append((up, blocks))
        self.last_activation = activation(root + "act_post", up.real_outputs)
        self.last = _Convolution(k, c, root + "conv_post")

    def _convolve(self, c, source, to, samples, dilation=1, rate=1, adds=False):
        k, p, lib = self.k, self.p, self.k.exact
        line = samples + 2 * EDGE
        p.add(k._pipeline(lib, "round_sound", IN=c.inputs), [source, self.codes, self.steps],
              [samples], (-(-line // 2), c.inputs // GROUP), 32)  # fmt: skip
        pipeline = k._pipeline(lib, "convolve_sound", IN=c.inputs, OUT=c.outputs, TAPS=c.taps,
                               DILATION=dilation, STRIDE=rate, ADDS=int(adds))  # fmt: skip
        memory = [self.codes, self.steps, c.weights, c.bias, to]
        groups = -(-samples // (ROWS * SGS)), rate, c.outputs // GROUP
        p.add(pipeline, memory, [samples, (c.taps - rate) // 2], groups, 32 * SGS)

    def _activate(self, activation, source, to, samples, channels):
        k, p, lib = self.k, self.p, self.k.exact
        a, b, up, down = activation
        rows = max(1, 256 // (channels // 4))
        threads = rows * channels // 4
        for name, memory, n in (
            ("snake", [source, a, b, up, self.twice], 2 * samples),
            ("halve", [self.twice, down, to], samples),
        ):
            pipeline = k._pipeline(lib, name, IN=channels)
            p.add(pipeline, memory, [samples], (-(-n // rows),), threads)

    def _add(self, source, to, count, scale, adds):
        pipeline = self.k._pipeline(self.k.exact, "add_sound", ADDS=int(adds))
        self.p.add(pipeline, [source, to], [count // 4, scale], (-(-count // 4096),), 1024)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Makes [sample][2] of [time][channels]."""
        gpu, samples = self.k.gpu, len(x)
        sizes, n = [samples * max(self.first.inputs, self.first.outputs)], samples
        for (up, _), rate in zip(self.stages, self.rates, strict=True):
            n *= rate
            sizes.append(n * up.outputs)
        size = max(sizes)
        # Codes have edges, and the last tile may read beyond them.
        codes = size + 4 * EDGE * self.first.outputs
        maps = [gpu.memory(size * 4) for _ in range(4)]
        self.twice, self.codes = gpu.memory(size * 8), gpu.memory(codes * 2)
        self.steps = gpu.memory(codes // GROUP * 4)
        a, b, c, total = maps
        first = a.array(np.float32, samples, self.first.inputs)
        first[:] = 0
        first[:, : x.shape[1]] = x
        p = self.p = Program()
        self._convolve(self.first, a, total, samples)
        for (up, blocks), rate in zip(self.stages, self.rates, strict=True):
            self._convolve(up, total, a, samples, rate=rate)
            samples *= rate
            count = samples * up.outputs
            for i, block in enumerate(blocks):
                self._add(a, b, count, 1, False)
                for dilation, layers in zip(DILATIONS, block, strict=True):
                    (act1, conv1), (act2, conv2) = layers
                    self._activate(act1, b, c, samples, up.outputs)
                    self._convolve(conv1, c, c, samples, dilation)
                    self._activate(act2, c, c, samples, up.outputs)
                    self._convolve(conv2, c, b, samples, adds=True)
                self._add(b, total, count, len(blocks), i > 0)
            p.split()
        self._activate(self.last_activation, total, c, samples, self.last.inputs)
        self._convolve(self.last, c, a, samples)
        self.seconds = gpu.run(p)
        y = a.array(np.float32, samples, self.last.outputs)[:, : self.last.real_outputs].copy()
        for m in [*maps, self.twice, self.codes, self.steps]:
            m.free()
        return y


def three_times(x: np.ndarray) -> np.ndarray:
    """Three times as many samples of [channel][sample], by a windowed sinc."""
    ratio, width, rolloff = 3, 7, 0.99
    t = (np.arange(2 * width * ratio + 1) / ratio - width) * rolloff
    window = np.cos(np.clip(t, -6, 6) * np.pi / 12) ** 2
    kernel = np.sinc(t) * window * rolloff
    x = np.pad(x, ((0, 0), (width, width)), "edge")
    stuffed = np.zeros((len(x), x.shape[1] * ratio), np.float32)
    stuffed[:, ::ratio] = x
    # Output i is around input i / 3, which is where the window's middle is.
    views = np.lib.stride_tricks.sliding_window_view(stuffed, len(kernel), 1)
    return (views @ kernel[::-1].astype(np.float32))[:, : (x.shape[1] - 2 * width) * ratio]


class Vocoder:
    def __init__(self, kernels: Kernels, checkpoint: Checkpoint):
        c = checkpoint
        name = "bwe_generator.conv_pre.weight"
        root = next(n for n in c.tensors if n.endswith(name))[: -len(name)]
        self.first = Generator(kernels, c, root, (5, 2, 2, 2, 2, 2))
        self.second = Generator(kernels, c, root + "bwe_generator.", (6, 5, 2, 2, 2))
        self.waves = c.read(root + "mel_stft.stft_fn.forward_basis")[..., 0]
        self.mel = c.read(root + "mel_stft.mel_basis")

    def spectrogram(self, x: np.ndarray, hop=80) -> np.ndarray:
        """[channel][time][mel] of [channel][sample]."""
        size = self.waves.shape[1]
        x = np.pad(x, ((0, 0), (size - hop, 0)))
        views = np.lib.stride_tricks.sliding_window_view(x, size, 1)[:, ::hop]
        parts = views @ self.waves.T
        real, imaginary = np.split(parts, 2, -1)
        size = np.sqrt(real**2 + imaginary**2 + 1e-9)
        return np.log(np.maximum(size @ self.mel.T, 1e-5))

    def __call__(self, spectrogram: np.ndarray) -> np.ndarray:
        """Makes [sample][2], from -1 to 1, of [time][mel][2]."""

        def side_by_side(x):
            return x.transpose(1, 0, 2).reshape(x.shape[1], -1)

        low = np.tanh(self.first(side_by_side(spectrogram.transpose(2, 0, 1)))).T
        length = low.shape[1]
        low = np.pad(low, ((0, 0), (0, -length % 80)))
        high = self.second(side_by_side(self.spectrogram(low))).T
        smooth = three_times(low)
        n = min(smooth.shape[1], high.shape[1], 3 * length)
        return np.clip(smooth[:, :n] + high[:, :n], -1, 1).T
