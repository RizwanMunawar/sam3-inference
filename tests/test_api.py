"""High-level API tests using a fake processor (no model weights required)."""

from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image

from sam3 import SAM3


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr("sam3.api.build_sam3_image_model", Mock())
    processor = Mock()
    processor.set_image.return_value = {}
    processor.set_text_prompt.side_effect = lambda prompt, state: {
        "boxes": torch.tensor([[1., 1., 4., 4.]]),
        "masks": torch.ones((1, 1, 6, 8), dtype=torch.bool),
        "scores": torch.tensor([0.9]),
    }
    monkeypatch.setattr("sam3.api.Sam3Processor", Mock(return_value=processor))
    return SAM3(device="cpu")


def test_multiple_prompts_reuse_embedding(model, tmp_path):
    results = model.predict(Image.new("RGB", (8, 6)), ["dog", "cat"])
    assert len(results) == 2
    assert results.labels == ["dog", "cat"]
    assert results.class_ids.tolist() == [0, 1]
    assert results.boxes.shape == (2, 4)
    assert results.masks.shape == (2, 6, 8)
    model.processor.set_image.assert_called_once()
    assert model.processor.set_text_prompt.call_count == 2
    assert results.plot().size == (8, 6)
    assert results.save(tmp_path / "out.png").is_file()


def test_empty_predictions(model):
    model.processor.set_text_prompt.side_effect = None
    model.processor.set_text_prompt.return_value = {
        "boxes": torch.empty((0, 4)),
        "masks": torch.empty((0, 1, 6, 8), dtype=torch.bool),
        "scores": torch.empty(0),
    }
    results = model(np.zeros((6, 8, 3), dtype=np.uint8), "dog")
    assert len(results) == 0
    assert results.masks.shape == (0, 6, 8)
    assert results.plot().size == (8, 6)


@pytest.mark.parametrize("prompts", [[], "", ["dog", "dog"], [" "]])
def test_invalid_prompts(model, prompts):
    with pytest.raises(ValueError):
        model.predict(Image.new("RGB", (8, 6)), prompts)


def test_invalid_confidence(model):
    with pytest.raises(ValueError):
        model.predict(Image.new("RGB", (8, 6)), "dog", conf=1.1)
