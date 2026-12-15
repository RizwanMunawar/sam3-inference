"""Actual SAM3 model regression test; run with SAM3_TEST_CHECKPOINT set."""
import os
from pathlib import Path

import pytest
import torch
from PIL import Image

from sam3 import SAM3


@pytest.fixture(scope="module")
def model():
    checkpoint = os.environ["SAM3_TEST_CHECKPOINT"]
    return SAM3(checkpoint, device="cpu")


def test_checkpoint_detects_dogs(model, tmp_path):
    source = Path(__file__).resolve().parents[1] / "assets/images/dogs.jpg"
    with Image.open(source) as image:
        width, height = image.size
    result = model.predict(source, prompts="dog", conf=0.3)
    count = len(result)
    assert count > 0, "Real SAM3 checkpoint failed to detect dogs in the demo image"
    assert result.boxes.shape == (count, 4)
    assert result.masks.shape == (count, height, width)
    assert result.scores.shape == (count,)
    assert result.masks.dtype == torch.bool
    assert result.masks.flatten(1).any(dim=1).any()
    assert result.labels == ["dog"] * count
    for tensor in (result.boxes, result.masks, result.scores, result.class_ids):
        assert tensor.device.type == "cpu"
    assert torch.isfinite(result.boxes).all()
    assert torch.isfinite(result.scores).all()
    assert ((result.scores > 0.3) & (result.scores <= 1)).all()
    assert (result.boxes[:, 2:] >= result.boxes[:, :2]).all()
    output = result.save(tmp_path / "dogs.png")
    with Image.open(output) as image:
        assert image.size == (width, height)
    # Run the same real network again with the cached text embedding.
    repeated = model.predict(source, prompts="dog", conf=0.3)
    torch.testing.assert_close(repeated.boxes, result.boxes)
    torch.testing.assert_close(repeated.scores, result.scores)
    torch.testing.assert_close(repeated.masks, result.masks, rtol=0, atol=0)
