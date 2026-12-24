"""Shared image-inference selection and memory-bounded mask resizing."""

import torch
import torch.nn.functional as F


def detection_probabilities(outputs):
    """Use the same presence-weighted confidence for boxes and mask selection."""
    return (
        outputs["pred_logits"].sigmoid()
        * outputs["presence_logit_dec"].sigmoid().unsqueeze(1)
    ).squeeze(-1)


def detection_indices(probabilities, threshold):
    # One nonzero, then index_select for each output: separate boolean indexing
    # operations would each perform dynamic-shape synchronization on CUDA.
    return (probabilities.reshape(-1) > threshold).nonzero(as_tuple=True)[0]


def resize_binary_masks(logits, size, max_working_bytes=32 * 1024 * 1024):
    """Resize only accepted masks; bound temporary float storage for dense images.

    Keep the original bilinear + sigmoid > 0.5 decision (including rounding
    near zero). Do not retain full-resolution float probabilities when the
    public API returns only boolean masks.
    """
    height, width = size
    count = logits.shape[0]
    if not count:
        return torch.empty((0, 1, height, width), dtype=torch.bool, device=logits.device)
    chunk = max(1, max_working_bytes // (height * width * logits.element_size()))

    def resize(part):
        return F.interpolate(
            part.unsqueeze(1), size, mode="bilinear", align_corners=False
        ).sigmoid_() > 0.5

    if count <= chunk:
        return resize(logits)

    masks = torch.empty((count, 1, height, width), dtype=torch.bool, device=logits.device)
    for start in range(0, count, chunk):
        masks[start:start + chunk] = resize(logits[start:start + chunk])
    return masks
