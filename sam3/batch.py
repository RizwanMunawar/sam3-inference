"""Chunked image inference, with batched vision and grounding forwards."""

from itertools import islice
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def _load_rgb(source):
    if isinstance(source, (str, Path)):
        with Image.open(source) as opened:
            return opened.convert("RGB")
    if isinstance(source, Image.Image):
        return source.convert("RGB")
    if isinstance(source, np.ndarray):
        if source.dtype != np.uint8 or source.ndim != 3 or source.shape[2] != 3:
            raise ValueError("NumPy images must be uint8 RGB arrays of shape (H, W, 3)")
        return Image.fromarray(source)
    raise TypeError("source must be an image path, PIL image, or RGB NumPy array")


def predict_batch(model, sources, prompts, conf, *, batch_size, return_masks, stream):
    """Validate immediately, then process bounded chunks in source order."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(return_masks) is not bool or type(stream) is not bool:
        raise TypeError("return_masks and stream must be boolean")
    if not 0 <= conf <= 1:
        raise ValueError("conf must be between 0 and 1")
    names = (prompts,) if isinstance(prompts, str) else tuple(prompts)
    if not names or any(not isinstance(p, str) or not p.strip() for p in names):
        raise ValueError("Provide at least one non-empty text prompt")
    names = tuple(p.strip() for p in names)
    if len(set(names)) != len(names):
        raise ValueError("Prompts must be unique")
    if isinstance(sources, (str, Path, Image.Image, np.ndarray)):
        raise TypeError("sources must be an iterable of images; use predict() for one image")
    source_iterator = iter(sources)
    results = _iterate(model, source_iterator, names, conf, batch_size, return_masks)
    return results if stream else list(results)


def _iterate(model, sources, names, conf, batch_size, return_masks):
    while True:
        chunk = list(islice(sources, batch_size))
        if not chunk:
            return
        if len(chunk) == 1:
            yield model.predict(chunk[0], names, conf=conf, return_masks=return_masks)
        else:
            images = [_load_rgb(source) for source in chunk]
            # Finish a chunk and release its device features before yielding.
            yield from _predict_chunk(model, images, names, conf, return_masks)


def _predict_chunk(model, images, names, conf, return_masks):
    from .api import Results

    processor = model.processor
    processor.set_confidence_threshold(conf)
    state = processor.set_image_batch(images)
    parts = [{"boxes": [], "masks": [], "scores": [], "class_ids": []} for _ in images]
    for class_id, prompt in enumerate(names):
        predictions = processor.set_text_prompt_batch(prompt, state, return_masks=return_masks)
        for image, output, accum in zip(images, predictions, parts, strict=True):
            scores = output["scores"].detach().cpu().reshape(-1)
            accum["scores"].append(scores)
            accum["boxes"].append(output["boxes"].detach().cpu().reshape(-1, 4))
            accum["class_ids"].append(torch.full((len(scores),), class_id, dtype=torch.long))
            if return_masks:
                accum["masks"].append(
                    output["masks"].detach().cpu().reshape(len(scores), image.height, image.width).bool()
                )
        # Release full-resolution GPU prediction tensors before the next prompt.
        del predictions, output

    def merge(tensors):
        return tensors[0] if len(tensors) == 1 else torch.cat(tensors)

    return [
        Results(
            image=image,
            boxes=merge(accum["boxes"]),
            masks=merge(accum["masks"]) if return_masks else None,
            scores=merge(accum["scores"]),
            class_ids=merge(accum["class_ids"]),
            names=names,
        )
        for image, accum in zip(images, parts, strict=True)
    ]
