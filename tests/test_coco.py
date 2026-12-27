"""Developer-facing COCO export tests; no SAM3 checkpoint required."""

import json

import numpy as np
import pytest
import torch
from PIL import Image
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO

from sam3 import Results
from sam3.coco import CocoDataset


def predictions(names=("dog", "cat"), class_ids=(0, 1), masks=True):
    # An asymmetric mask with a hole and a disconnected island proves that
    # RLE preserves the exact topology and correct row/column ordering.
    binary = torch.zeros((len(class_ids), 6, 8), dtype=torch.bool)
    for mask in binary:
        mask[1:5, 1:5] = True
        mask[2:4, 2:4] = False
        mask[0, 7] = True
    return Results(
        image=Image.new("RGB", (8, 6)),
        boxes=torch.tensor([[-1., 0., 9., 6.]] * len(class_ids)).reshape(-1, 4),
        masks=binary if masks else None,
        scores=torch.full((len(class_ids),), 0.9),
        class_ids=torch.tensor(class_ids, dtype=torch.long),
        names=names,
    )


def test_segmentation_predictions_round_trip(tmp_path):
    result = predictions()
    path = result.save_coco(tmp_path / "out" / "pred.json", image_id=4,
                            categories={"dog": 10, "cat": 20})
    rows = json.loads(path.read_text())
    assert [row["category_id"] for row in rows] == [10, 20]
    assert all(row["image_id"] == 4 for row in rows)
    assert all(row["score"] == pytest.approx(0.9) for row in rows)
    for row, expected in zip(rows, result.masks):
        assert "bbox" not in row
        assert isinstance(row["segmentation"]["counts"], str)
        np.testing.assert_array_equal(mask_utils.decode(row["segmentation"]), expected.numpy())


def test_detection_only_and_invalid_boxes():
    result = predictions(masks=False)
    rows = result.to_coco(1, task="detect")
    assert [row["category_id"] for row in rows] == [1, 2]
    assert rows[0]["bbox"] == [0, 0, 8, 6]
    assert "segmentation" not in rows[0]
    result.boxes[0, 0] = float("nan")
    result.boxes[1] = torch.tensor([9., 0., 10., 1.])
    assert result.to_coco(1, task="detect") == []
    with pytest.raises(ValueError, match="requires masks"):
        result.to_coco(1)


def test_dataset_supports_negative_images_and_stable_categories(tmp_path):
    dataset = CocoDataset({"dog": 10, "cat": 20})
    first = predictions()
    assert dataset.add(first, "first.jpg", image_id=11) == 2
    assert dataset.add(predictions(("cat", "dog")), "second.jpg", image_id=12) == 2
    assert dataset.add(predictions(class_ids=()), "empty.jpg", image_id=13) == 0
    path = dataset.save(tmp_path / "annotations.json")
    coco = COCO(str(path))
    assert set(coco.getImgIds()) == {11, 12, 13}
    assert [coco.anns[i]["category_id"] for i in range(1, 5)] == [10, 20, 20, 10]
    assert coco.getAnnIds(imgIds=[13]) == []
    assert coco.anns[1]["area"] == 13
    assert coco.anns[1]["bbox"] == [1., 0., 7., 5.]
    np.testing.assert_array_equal(coco.annToMask(coco.anns[1]), first.masks[0].numpy())
    # COCO's own loader must accept the prediction export and derive mask area.
    evaluated = coco.loadRes(first.to_coco(11, categories={"dog": 10, "cat": 20}))
    assert evaluated.anns[1]["area"] == 13
    snapshot = dataset.to_dict()
    snapshot["images"].clear()
    assert len(dataset.to_dict()["images"]) == 3


def test_detection_dataset():
    dataset = CocoDataset({"dog": 1, "cat": 2}, task="detect")
    dataset.add(predictions(masks=False), "image.jpg", image_id=1)
    data = dataset.to_dict()
    assert data["annotations"][0]["area"] == 48
    assert data["annotations"][0]["bbox"] == [0, 0, 8, 6]
    assert "segmentation" not in data["annotations"][0]


def test_dataset_rejects_invalid_updates_atomically():
    dataset = CocoDataset({"dog": 1, "cat": 2})
    dataset.add(predictions(), "first.jpg", image_id=1)
    before = dataset.to_dict()
    with pytest.raises(ValueError, match="Duplicate"):
        dataset.add(predictions(), "second.jpg", image_id=1)
    with pytest.raises(ValueError, match="Duplicate"):
        dataset.add(predictions(), "first.jpg", image_id=2)
    with pytest.raises(ValueError, match="Missing category"):
        dataset.add(predictions(("bird", "cat")), "second.jpg", image_id=2)
    with pytest.raises(ValueError, match="requires masks"):
        dataset.add(predictions(masks=False), "second.jpg", image_id=2)
    assert dataset.to_dict() == before


@pytest.mark.parametrize("categories", [{}, {"dog": 0}, {"dog": 1, "cat": 1}, {"dog": True}])
def test_invalid_category_mappings(categories):
    with pytest.raises(ValueError):
        CocoDataset(categories)


def test_empty_masks_and_scores_are_skipped():
    result = predictions()
    result.masks[0].zero_()
    result.scores[1] = float("nan")
    assert result.to_coco(1) == []
    result = predictions(class_ids=())
    assert result.to_coco(1) == []
