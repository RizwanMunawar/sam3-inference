"""Regression tests for the public batched image inference API."""

from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image

from sam3 import SAM3, Results


def make_prediction(image, prompt, return_masks=True):
    # Red images have one dog and no cats; blue images have the reverse.
    label = "dog" if image.getpixel((0, 0))[0] > 0 else "cat"
    count = int(prompt == label)
    output = {
        "boxes": torch.tensor([[1., 1., 3., 3.]] * count).reshape(-1, 4),
        "scores": torch.full((count,), 0.9),
    }
    if return_masks:
        output["masks"] = torch.ones((count, 1, image.height, image.width), dtype=torch.bool)
    return output


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr("sam3.api.build_sam3_image_model", Mock())
    processor = Mock()
    processor.set_image.side_effect = lambda image: {"image": image}
    processor.set_image_batch.side_effect = lambda images: {"images": images}
    processor.set_text_prompt.side_effect = (
        lambda prompt, state, return_masks=True: make_prediction(state["image"], prompt, return_masks)
    )
    processor.set_text_prompt_batch.side_effect = (
        lambda prompt, state, return_masks=True: [
            make_prediction(image, prompt, return_masks) for image in state["images"]
        ]
    )
    monkeypatch.setattr("sam3.api.Sam3Processor", Mock(return_value=processor))
    return SAM3(device="cpu")


@pytest.mark.parametrize("return_masks", [True, False])
def test_batch_matches_singles_and_keeps_input_order(model, tmp_path, return_masks):
    red = Image.new("RGB", (8, 6), "red")
    blue = Image.new("RGB", (5, 9), "blue")
    path = tmp_path / "red.png"
    red.save(path)
    sources = [path, np.asarray(blue), red]
    prompts = ["dog", "cat"]
    expected = [model.predict(source, prompts, return_masks=return_masks) for source in sources]
    model.processor.reset_mock()

    results = model.predict_batch(sources, prompts, batch_size=2, return_masks=return_masks)
    assert len(results) == 3
    assert model.processor.set_image_batch.call_count == 1
    assert model.processor.set_text_prompt_batch.call_count == len(prompts)
    assert model.processor.set_image.call_count == 1  # singleton tail
    for result, baseline in zip(results, expected, strict=True):
        assert isinstance(result, Results)
        assert result.image.size == baseline.image.size
        assert result.names == tuple(prompts)
        assert result.labels == baseline.labels
        for field in ("boxes", "scores", "class_ids", "masks"):
            actual, reference = getattr(result, field), getattr(baseline, field)
            if reference is None:
                assert actual is None
            else:
                assert actual.device.type == "cpu"
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)


def test_empty_detection_and_empty_sources(model):
    images = [Image.new("RGB", (8, 6)), Image.new("RGB", (5, 9))]
    results = model.predict_batch(images, "dog")
    assert [len(result) for result in results] == [0, 0]
    assert results[0].masks.shape == (0, 6, 8)
    assert results[1].boxes.shape == (0, 4)
    model.processor.reset_mock()
    assert model.predict_batch([], "dog") == []
    model.processor.set_image_batch.assert_not_called()


def test_streaming_only_consumes_one_chunk(model):
    visited = []
    def sources():
        for index in range(5):
            visited.append(index)
            yield Image.new("RGB", (8, 6), "red")
    iterator = model.predict_batch(sources(), "dog", batch_size=2, stream=True)
    assert visited == []
    next(iterator)
    assert visited == [0, 1]
    next(iterator)
    assert visited == [0, 1]
    next(iterator)
    assert visited == [0, 1, 2, 3]
    iterator.close()
    assert visited == [0, 1, 2, 3]
    assert model.processor.set_image_batch.call_count == 2


def test_batch_size_one_does_not_use_batched_forward(model):
    images = [Image.new("RGB", (8, 6)), Image.new("RGB", (8, 6))]
    results = model.predict_batch(images, "cat", batch_size=1)
    assert len(results) == 2
    assert model.processor.set_image.call_count == 2
    model.processor.set_image_batch.assert_not_called()


@pytest.mark.parametrize("kwargs", [
    {"batch_size": 0}, {"batch_size": True}, {"batch_size": 1.5},
    {"conf": float("nan")}, {"conf": -0.1}, {"return_masks": 1}, {"stream": 1},
])
def test_invalid_batch_options_fail_before_processing(model, kwargs):
    with pytest.raises((TypeError, ValueError)):
        model.predict_batch([], "dog", **kwargs)
    model.processor.set_image.assert_not_called()
    model.processor.set_image_batch.assert_not_called()


def test_invalid_sources_and_prompts(model):
    with pytest.raises(TypeError, match="iterable of images"):
        model.predict_batch("image.jpg", "dog")
    with pytest.raises(ValueError, match="unique"):
        model.predict_batch([], ["dog", " dog "])
    with pytest.raises(ValueError, match="uint8 RGB"):
        model.predict_batch([np.zeros((5, 6)), Image.new("RGB", (8, 6))], "dog")
    model.processor.set_image_batch.assert_not_called()
