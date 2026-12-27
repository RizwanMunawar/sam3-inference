"""Public package namespace for SAM3 Inference.

The existing `sam3` imports remain supported. Model dependencies are loaded
only when an inference symbol is accessed, so CLI help and metadata are fast.
"""

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("sam3-inference")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = [
    "SAM3", "Results", "SAM3Video", "VideoResults",
    "build_sam3_image_model", "__version__",
]


def __getattr__(name):
    if name in __all__ and name != "__version__":
        value = getattr(import_module("sam3"), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
