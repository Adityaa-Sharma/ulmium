"""Builds the Metal engine with the Command Line Tools compiler."""

import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py

ROOT = Path(__file__).parent
PACKAGE = ROOT / "python" / "ulmium"


class Build(build_py):
    def run(self):
        for name in ("kernels.metal", "diffusion.metal", "vision.metal", "sound.metal", "encoder.metal"):
            shutil.copy(ROOT / "csrc" / name, PACKAGE / name)
        if sys.platform == "darwin":  # elsewhere only the pure Python parts work
            subprocess.check_call(
                ["clang++", "-std=c++20", "-O3", "-fobjc-arc", "-Wall", "-shared", "-fPIC"]
                + ["-arch", "arm64", "-mmacosx-version-min=14.0"]
                + ["-framework", "Metal", "-framework", "Foundation"]
                + ["-framework", "AVFoundation", "-framework", "CoreMedia"]
                + ["-framework", "CoreVideo", "-framework", "AudioToolbox"]
                + [str(ROOT / "csrc" / name) for name in ("engine.mm", "gpu.mm", "movie.mm")]
                + ["-o", str(PACKAGE / "libengine.dylib")]
            )
        super().run()


class Wheel(bdist_wheel):
    def get_tag(self):
        if sys.platform != "darwin":
            return super().get_tag()
        # ctypes loads the engine, so one wheel fits every Python. The rest matches clang's flags.
        return "py3", "none", "macosx_14_0_arm64"


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


setup(cmdclass={"build_py": Build, "bdist_wheel": Wheel}, distclass=BinaryDistribution)
