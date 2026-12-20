"""Regression tests for legacy OpenCV visualization and YOLO export."""
import cv2
import numpy as np
import torch

from sam3.visualize.utils import draw_box_and_masks, save_yolo_annotations


def test_export_without_visualization(tmp_path):
    image = np.zeros((6, 8, 3), dtype=np.uint8)
    path = tmp_path / "labels.txt"
    result = draw_box_and_masks(
        image, {"boxes": torch.tensor([[2., 1., 6., 5.]])},
        show_boxes=False, show_masks=False, save_yolo=True,
        filename=path, class_id=3,
    )
    assert np.array_equal(result, image)
    assert path.read_text().splitlines() == [
        "3 0.500000 0.500000 0.500000 0.666667",
    ]
    save_yolo_annotations([], 8, 6, 3, path)
    assert path.read_text() == ""


def test_each_box_has_its_own_confidence(monkeypatch):
    image = np.zeros((60, 80, 3), dtype=np.uint8)
    predictions = {
        "boxes": torch.tensor([[2., 1., 20., 15.], [30., 20., 50., 40.]]),
        "scores": torch.tensor([0.9, 0.8]),
    }
    labels = []
    original_put_text = cv2.putText

    def capture(img, label, *args, **kwargs):
        labels.append(label)
        return original_put_text(img, label, *args, **kwargs)

    monkeypatch.setattr(cv2, "putText", capture)
    output = draw_box_and_masks(
        image, predictions, show_masks=False, show_conf=True, label="dog",
    )
    assert labels == ["dog:0.90", "dog:0.80"]
    assert np.any(output)
    assert not np.any(image)
