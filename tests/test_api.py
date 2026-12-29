"""High-level API tests using a fake processor (no model weights required)."""

from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image

from sam3 import SAM3, Results


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr("sam3.api.build_sam3_image_model", Mock())
    processor = Mock()
    processor.set_image.return_value = {"backbone_out": {"vision": object()}}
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


@pytest.mark.parametrize("mode", ["L", "RGBA", "RGB"])
def test_file_and_pil_sources(model, tmp_path, mode):
    image = Image.new(mode, (8, 6))
    path = tmp_path / "source.png"
    image.save(path)
    for source in (image, path, str(path)):
        result = model(source, " dog ", conf=0.0)
        assert result.names == ("dog",)
        assert result.image.mode == "RGB"
        assert all(t.device.type == "cpu" for t in (result.boxes, result.masks, result.scores, result.class_ids))
        model.processor.set_confidence_threshold.assert_called_with(0.0)


@pytest.mark.parametrize("source", [np.zeros((6, 8)), np.zeros((6, 8, 4), dtype=np.uint8), np.zeros((6, 8, 3)), 42])
def test_invalid_source(model, source):
    with pytest.raises((TypeError, ValueError)):
        model(source, "dog")
    model.processor.set_image.assert_not_called()


@pytest.mark.parametrize("confidence", [-0.1, 1.1, float("nan")])
def test_confidence_bounds(model, confidence):
    with pytest.raises(ValueError):
        model(Image.new("RGB", (8, 6)), "dog", conf=confidence)


def test_plot_does_not_mutate_image(model, tmp_path):
    result = model(Image.new("RGB", (8, 6)), "dog")
    original = result.image.tobytes()
    assert result.plot(show_boxes=False, show_masks=False).tobytes() == original
    assert result.plot(show_boxes=False, alpha=1).tobytes() != original
    assert result.image.tobytes() == original
    with pytest.raises(ValueError):
        result.plot(alpha=-1)
    saved = result.save(tmp_path / "nested" / "result.png")
    with Image.open(saved) as output:
        assert output.size == (8, 6)


def test_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        SAM3(tmp_path / "missing.pt", device="cpu")


def test_missing_image(model, tmp_path):
    with pytest.raises(FileNotFoundError):
        model(tmp_path / "missing.png", "dog")


def test_save_yolo_labels(tmp_path):
    results = Results(
        image=Image.new("RGB", (8, 6)),
        boxes=torch.tensor([
            [-2., 1., 6., 8.], [2., 0., 8., 6.],
            [8., 0., 10., 2.], [float("nan"), 0., 2., 2.],
        ]),
        masks=torch.zeros((4, 6, 8), dtype=torch.bool),
        scores=torch.ones(4),
        class_ids=torch.tensor([0, 1, 1, 0]),
        names=("dog", "cat"),
    )
    path = results.save_yolo(tmp_path / "labels" / "image.txt")
    assert path.read_text().splitlines() == [
        "0 0.375000 0.583333 0.750000 0.833333",
        "1 0.625000 0.500000 0.750000 1.000000",
    ]
    results.save_yolo(path)
    assert len(path.read_text().splitlines()) == 2


def test_save_yolo_empty_predictions(model, tmp_path):
    path = tmp_path / "labels.txt"
    path.write_text("stale labels")
    model.processor.set_text_prompt.side_effect = None
    model.processor.set_text_prompt.return_value = {
        "boxes": torch.empty((0, 4)),
        "masks": torch.empty((0, 1, 6, 8), dtype=torch.bool),
        "scores": torch.empty(0),
    }
    results = model(Image.new("RGB", (8, 6)), "dog")
    assert results.save_yolo(path) == path
    assert path.read_text() == ""



def test_speed_options_propagate_to_builder_and_processor(monkeypatch):
    builder = Mock()
    processor = Mock()
    monkeypatch.setattr("sam3.api.build_sam3_image_model", builder)
    monkeypatch.setattr("sam3.api.Sam3Processor", processor)
    SAM3(device="cpu", imgsz=672, backbone_precision="bf16")
    assert builder.call_args.kwargs["resolution"] == 672
    assert processor.call_args.kwargs["resolution"] == 672
    assert processor.call_args.kwargs["backbone_precision"] == "bf16"
    with pytest.raises(ValueError, match="imgsz"):
        SAM3(device="cpu", imgsz=640)


def test_detection_only_skips_masks_and_renders_boxes(model, tmp_path):
    model.processor.set_text_prompt.side_effect = lambda prompt, state, **kwargs: {
        "boxes": torch.tensor([[1., 1., 4., 4.]]),
        "scores": torch.tensor([0.9]),
    }
    result = model.predict(Image.new("RGB", (8, 6)), ["dog", "cat"], return_masks=False)
    assert result.masks is None
    assert result.labels == ["dog", "cat"]
    assert result.boxes.shape == (2, 4)
    for call in model.processor.set_text_prompt.call_args_list:
        assert call.kwargs["return_masks"] is False
    assert result.plot(show_masks=True, show_labels=False).size == (8, 6)
    assert len(result.save_yolo(tmp_path / "boxes.txt").read_text().splitlines()) == 2


def test_pruned_masks_option_is_forwarded(model):
    model.processor.set_text_prompt.side_effect = None
    model.processor.set_text_prompt.return_value = {
        "boxes": torch.tensor([[1., 1., 4., 4.]]),
        "masks": torch.ones((1, 1, 6, 8), dtype=torch.bool),
        "scores": torch.tensor([0.9]),
    }
    result = model.predict(Image.new("RGB", (8, 6)), "dog", prune_masks=True)
    assert result.masks.shape == (1, 6, 8)
    assert model.processor.set_text_prompt.call_args.kwargs["prune_masks"] is True
    with pytest.raises(ValueError, match="prune_masks"):
        model.predict(Image.new("RGB", (8, 6)), "dog", return_masks=False, prune_masks=True)
    with pytest.raises(TypeError, match="boolean"):
        model.predict(Image.new("RGB", (8, 6)), "dog", return_masks=1)


def test_prepared_image_matches_normal_predictions_and_reuses_features(model):
    image = Image.new("RGB", (8, 6))
    baseline = model.predict(image, ["dog", "cat"])
    model.processor.set_image.reset_mock()
    model.processor.set_text_prompt.reset_mock()
    with model.prepare(image) as session:
        result = session.predict(["dog", "cat"])
        again = session.predict("cat", conf=0.2)
        assert result.names == baseline.names
        for field in ("boxes", "scores", "masks", "class_ids"):
            torch.testing.assert_close(getattr(result, field), getattr(baseline, field))
        assert again.labels == ["cat"]
        model.processor.set_image.assert_called_once()
        assert model.processor.set_text_prompt.call_count == 3
        model.processor.set_confidence_threshold.assert_called_with(0.2)
    with pytest.raises(RuntimeError, match="closed"):
        session.predict("dog")
    session.close()


def test_prepared_sessions_isolate_state_and_source(model):
    model.processor.set_image.side_effect = lambda image: {
        "backbone_out": {"vision": object()}, "original_width": image.width,
    }
    def predict(prompt, state, **options):
        assert "language_features" not in state["backbone_out"]
        state["backbone_out"]["language_features"] = prompt
        output = {"boxes": torch.tensor([[1., 1., 4., 4.]]), "scores": torch.tensor([0.9])}
        if options.get("return_masks", True):
            output["masks"] = torch.ones((1, 1, 6, 8), dtype=torch.bool)
        return output
    model.processor.set_text_prompt.side_effect = predict
    image = Image.new("RGB", (8, 6), "red")
    with model.prepare(image) as first, model.prepare(Image.new("RGB", (8, 6), "blue")) as second:
        image.putpixel((0, 0), (0, 0, 0))
        result = first.predict("dog", return_masks=False)
        assert result.masks is None
        assert result.image.getpixel((0, 0)) == (255, 0, 0)
        result.image.putpixel((0, 0), (0, 0, 0))
        assert second.predict("cat").image.getpixel((0, 0)) == (0, 0, 255)
        assert first.predict("bird", prune_masks=True).image.getpixel((0, 0)) == (255, 0, 0)
        assert model.processor.set_image.call_count == 2
        with pytest.raises(ValueError):
            first.predict("")


def test_openvino_rejects_incompatible_device_and_precision():
    with pytest.raises(ValueError, match="OpenVINO requires"):
        SAM3(device="cuda", backbone_backend="openvino")
    with pytest.raises(ValueError, match="OpenVINO requires"):
        SAM3(device="cpu", backbone_backend="openvino", backbone_precision="bf16")
    with pytest.raises(ValueError, match="OpenVINO requires"):
        SAM3(device="cpu", backbone_backend="openvino", compile=True)
    with pytest.raises(ValueError, match="backbone_backend"):
        SAM3(device="cpu", backbone_backend="unknown")
