# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""Public SAM3 package. Model dependencies are loaded only on demand."""

from importlib import import_module

__version__ = "0.1.0"

__all__ = [
    "build_sam3_image_model", "SAM3", "Results", "ImageSession",
    "SAM3Video", "VideoResults",
]

_EXPORTS = {
    "build_sam3_image_model": ".model_builder",
    "SAM3": ".api",
    "Results": ".api",
    "ImageSession": ".api",
    "SAM3Video": ".video",
    "VideoResults": ".video",
}


def __getattr__(name):
    if name in _EXPORTS:
        value = getattr(import_module(_EXPORTS[name], __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
