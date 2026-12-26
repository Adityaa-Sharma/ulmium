"""What turns the latents of LTX-2.3 into a larger video, into frames, and into a spectrogram."""

import numpy as np

from .diffusion import Checkpoint, Kernels
from .gpu import Program
from .vae import Convolution, Maps


def _prefix(checkpoint, name):
    """What is before the names of a file's tensors, given one of them."""
    full = next(n for n in checkpoint.tensors if n == name or n.endswith("." + name))
    return full[: len(full) - len(name)]


class Upscaler(Maps):
    """Makes latents of twice the height and width."""

    def __init__(self, kernels: Kernels, checkpoint: Checkpoint):
        super().__init__(kernels, kernels.fast)
        k, c = kernels, checkpoint
        root = _prefix(c, "initial_conv.weight")

        def pair(at, conv, norm):
            scale = [k.floats(c.read(f"{root}{at}{norm}.{x}")) for x in ("weight", "bias")]
            return Convolution(k, c, f"{root}{at}{conv}"), scale

        def blocks(name):
            found = []
            while f"{root}{name}.{len(found)}.conv1.weight" in c:
                at = f"{name}.{len(found)}."
                found.append([pair(at, f"conv{i}", f"norm{i}") for i in (1, 2)])
            return found

        self.first = pair("", "initial_conv", "initial_norm")
        self.before, self.after = blocks("res_blocks"), blocks("post_upsample_res_blocks")
        self.up = Convolution(k, c, root + "upsampler.0")
        self.last = Convolution(k, c, root + "final_conv")

    def _block(self, block):
        (conv1, norm1), (conv2, norm2) = block
        self._activate(conv1.inputs, self.a)
        self._convolve(conv1, self.b)
        self._activate(conv2.inputs, self.b, norm1)
        self._convolve(conv2, self.b)
        self._finish(conv2.outputs, norm2, True)
        self.p.split()

    def _finish(self, channels, norm, adds):
        """a = silu(norm(b)), or with adds, silu(a + norm(b))."""
        self.settle(channels)
        pipeline = self.k._pipeline(self.lib, "add_normed", IN=channels, ADDS=int(adds))
        memory = [self.b, self.norms, *norm, self.a]
        groups = self.width, self.frames * self.height
        self.p.add(pipeline, memory, [self.room], groups, channels // 4)

    def __call__(self, latents: np.ndarray) -> np.ndarray:
        """latents are [frame][y][x][channels]."""
        frames, height, width, channels = latents.shape
        dim = self.first[0].outputs
        self.resize(frames, 2 * height, 2 * width)
        pixels, inner, tiles = self.count()
        self.allocate(pixels * dim, pixels * dim, inner * dim, dim, tiles)
        self.resize(frames, height, width)
        x = self.b.array(np.float16, frames, height, self.room, self.first[0].inputs)
        x[:] = 0
        x[:, :, :width, :channels] = latents
        p = self.p = Program()
        self._activate(self.first[0].inputs, self.b)
        self._convolve(self.first[0], self.b)
        self._finish(dim, self.first[1], False)
        for block in self.before:
            self._block(block)
        self._activate(dim, self.a)
        self._convolve(self.up, self.a, wider=2, SUMMED=0)
        for block in self.after:
            self._block(block)
        self._activate(dim, self.a)
        self._convolve(self.last, self.b, SUMMED=0)
        self.seconds = self.k.gpu.run(p)
        x = self.b.array(np.float16, frames, self.height, self.room, self.last.outputs)
        x = x[:, :, : self.width, : self.last.real_outputs].astype(np.float32)
        self.free()
        return x


class VideoDecoder(Maps):
    """Makes the frames, with 32 times the height and width."""

    # How much each second block multiplies the height and width, and the frames.
    GROWS = (2, 2), (2, 2), (1, 2), (2, 1)

    def __init__(self, kernels: Kernels, checkpoint: Checkpoint):
        super().__init__(kernels, kernels.fast)
        k, c = kernels, checkpoint
        root = _prefix(c, "conv_in.conv.weight")
        self.mean, self.deviation = (
            c.read(f"{root}per_channel_statistics.{x}") for x in ("mean", "std")
        )
        self.first = Convolution(k, c, root + "conv_in.conv")
        self.stages = []
        for i, grows in enumerate((*self.GROWS, None)):
            at, blocks = f"{root}up_blocks.{2 * i}.res_blocks.", []
            while f"{at}{len(blocks)}.conv1.conv.weight" in c:
                blocks.append([
                    Convolution(k, c, f"{at}{len(blocks)}.{x}.conv") for x in ("conv1", "conv2")
                ])  # fmt: skip
            up = Convolution(k, c, f"{root}up_blocks.{2 * i + 1}.conv.conv") if grows else None
            self.stages.append((blocks, up, grows))
        self.last = Convolution(k, c, root + "conv_out.conv")

    def __call__(self, latents: np.ndarray) -> np.ndarray:
        """Makes [frame][y][x][3] of [frame][y][x][channels], in 8 bits."""
        start = latents.shape[:3]
        self.resize(*start)
        a = codes = 0
        b = self.count()[0] * self.first.inputs
        for blocks, up, grows in self.stages:
            channels = blocks[0][0].inputs
            pixels, inner, _ = self.count()
            a, b = max(a, pixels * channels), max(b, pixels * channels)
            codes = max(codes, inner * channels)
            if up:
                wider, longer = grows
                self.resize(self.frames * longer - (longer > 1), self.height * wider,
                            self.width * wider)  # fmt: skip
        self.allocate(a, b, codes, 64, 1)
        shape = self.frames, self.height * 4, self.width * 4, 3
        pixels = self.k.gpu.memory(int(np.prod(shape)))

        self.resize(*start)
        x = self.b.array(np.float16, *start[:2], self.room, self.first.inputs)
        x[:] = 0
        x[:, :, : start[2], : latents.shape[3]] = latents * self.deviation + self.mean
        p = self.p = Program()
        video = {"REPEAT": 1, "SUMMED": 0}
        self._activate(self.first.inputs, self.b)
        self._convolve(self.first, self.a, **video)
        for blocks, up, grows in self.stages:
            for conv1, conv2 in blocks:
                self._activate_pixels(conv1.inputs, self.a)
                self._convolve(conv1, self.b, **video)
                self._activate_pixels(conv2.inputs, self.b)
                self._convolve(conv2, self.a, adds=True, **video)
                p.split()
            if up:
                self._activate(up.inputs, self.a)
                self._convolve(up, self.a, wider=grows[0], longer=grows[1], **video)
                p.split()
        self._activate_pixels(self.last.inputs, self.a)
        self._convolve(self.last, self.b, **video)
        show = self.k._pipeline(self.k.exact, "show", IN=self.last.outputs)
        groups = -(-self.width // 32), self.frames * self.height
        p.add(show, [self.b, pixels], [self.width, self.room], groups, 32)
        self.seconds = self.k.gpu.run(p)
        self.free()
        result = pixels.array(np.uint8, *shape).copy()
        pixels.free()
        return result


class AudioDecoder(Maps):
    """Makes a spectrogram for two channels, as an image whose rows are points in time."""

    def __init__(self, kernels: Kernels, checkpoint: Checkpoint):
        super().__init__(kernels, kernels.exact)
        k, c = kernels, checkpoint
        root = _prefix(c, "decoder.conv_in.conv.weight")
        # Some files have the statistics next to the decoder and some inside.
        at = _prefix(c, "per_channel_statistics.mean_of_means")
        at = at if at + "per_channel_statistics.mean_of_means" in c else root
        self.mean, self.deviation = (
            c.read(f"{at}per_channel_statistics.{x}_of_means") for x in ("mean", "std")
        )
        root += "decoder."

        def block(at):
            short = f"{root}{at}.nin_shortcut.conv"
            return [
                *(Convolution(k, c, f"{root}{at}.{x}.conv") for x in ("conv1", "conv2")),
                Convolution(k, c, short) if short + ".weight" in c else None,
            ]

        self.first = Convolution(k, c, root + "conv_in.conv")
        self.stages = [([block("mid.block_1"), block("mid.block_2")], None)]
        for i in (2, 1, 0):
            blocks = []
            while f"{root}up.{i}.block.{len(blocks)}.conv1.conv.weight" in c:
                blocks.append(block(f"up.{i}.block.{len(blocks)}"))
            up = f"{root}up.{i}.upsample.conv.conv"
            self.stages.append((blocks, Convolution(k, c, up) if up + ".weight" in c else None))
        self.last = Convolution(k, c, root + "conv_out.conv")

    def __call__(self, latents: np.ndarray) -> np.ndarray:
        """Makes [time][64][2] of [token][128]."""
        tokens = len(latents)
        channels = self.first.real_inputs
        x = (latents * self.deviation + self.mean).reshape(tokens, channels, -1)
        x = x.transpose(0, 2, 1)
        width = x.shape[1]
        dim = self.first.outputs
        self.resize(1, tokens * 4, width * 4)
        pixels, inner, _ = self.count()
        self.allocate(pixels * dim, pixels * dim, inner * dim, 64, 1)
        self.resize(1, tokens, width)
        first = self.b.array(np.float16, tokens, self.room, self.first.inputs)
        first[:] = 0
        first[:, :width, :channels] = x
        p = self.p = Program()
        audio = {"CAUSAL": 1, "SUMMED": 0}
        self._activate(self.first.inputs, self.b)
        at = self.a
        self._convolve(self.first, at, **audio)
        for blocks, up in self.stages:
            for conv1, conv2, short in blocks:
                self._activate_pixels(conv1.inputs, at)
                self._convolve(conv1, self.b, **audio)
                if short:
                    self._activate(short.inputs, at)
                    self._convolve(short, at, SUMMED=0)
                self._activate_pixels(conv2.inputs, self.b)
                self._convolve(conv2, at, adds=True, **audio)
            if up:
                self._activate(up.inputs, at, up=2)
                self._convolve(up, self.a, **audio)
                # The first row only repeats what came before the audio.
                self.resize(1, self.height - 1, self.width)
                at = self.a[self.room * up.outputs * 2 :]
        self._activate_pixels(self.last.inputs, at)
        self._convolve(self.last, self.b, **audio)
        self.k.gpu.run(p)
        x = self.b.array(np.float16, self.height, self.room, self.last.outputs)
        x = x[:, : self.width, : self.last.real_outputs].astype(np.float32)
        self.free()
        return x
