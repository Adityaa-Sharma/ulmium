"""Builds the Metal engine with the Command Line Tools compiler."""

import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).parent
PACKAGE = ROOT / "python" / "metal_vllm"


class Build(build_py):
    def run(self):
        shutil.copy(ROOT / "csrc" / "kernels.metal", PACKAGE / "kernels.metal")
        if sys.platform == "darwin":  # elsewhere only the pure Python parts work
            subprocess.check_call(
                ["clang++", "-std=c++20", "-O3", "-fobjc-arc", "-Wall", "-shared", "-fPIC"]
                + ["-arch", "arm64", "-mmacosx-version-min=14.0"]
                + ["-framework", "Metal", "-framework", "Foundation"]
                + [str(ROOT / "csrc" / "engine.mm"), "-o", str(PACKAGE / "libengine.dylib")]
            )
        super().run()


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


setup(cmdclass={"build_py": Build}, distclass=BinaryDistribution)
