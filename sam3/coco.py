"""COCO detection/instance-segmentation exports for the high-level SAM3 API."""

from collections.abc import Mapping
from copy import deepcopy
import json
from math import isfinite
from pathlib import Path

import numpy as np


def _positive_id(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _categories(categories):
    if not isinstance(categories, Mapping) or not categories:
        raise ValueError("categories must map prompt names to positive integer IDs")
    output = dict(categories)
    if any(not isinstance(name, str) or not name.strip() for name in output):
        raise ValueError("category names must be non-empty strings")
    for value in output.values():
        _positive_id(value, "category ID")
    if len(set(output.values())) != len(output):
        raise ValueError("category IDs must be unique")
    return output


def _validate_task(task):
    if task not in ("detect", "segment"):
        raise ValueError("task must be 'detect' or 'segment'")


def _instances(results, image_id, categories, task):
    """Yield prediction rows and geometry for COCO ground-truth annotations."""
    _positive_id(image_id, "image_id")
    _validate_task(task)
    missing = set(results.names) - categories.keys()
    if missing:
        raise ValueError(f"Missing category IDs for prompts: {sorted(missing)}")
    width, height = results.image.size
    if task == "segment":
        if results.masks is None:
            raise ValueError("Segmentation export requires masks; use task='detect' for boxes")
        if tuple(results.masks.shape) != (len(results), height, width):
            raise ValueError("Mask dimensions must match the source image and detections")
        from pycocotools import mask as mask_utils

    for index, (box, score, label) in enumerate(
        zip(results.boxes.tolist(), results.scores.tolist(), results.labels, strict=True)
    ):
        if not isfinite(score):
            continue
        row = {"image_id": image_id, "category_id": categories[label], "score": float(score)}
        if task == "segment":
            # COCO RLE is column-major; compressed ASCII counts are JSON-safe.
            # Unlike polygon approximation this preserves holes and islands.
            binary = np.asfortranarray(np.asarray(results.masks[index], dtype=np.uint8))
            encoded = mask_utils.encode(binary)
            area = float(mask_utils.area(encoded))
            if area == 0:
                continue
            bbox = mask_utils.toBbox(encoded).tolist()
            row["segmentation"] = {
                "size": [height, width], "counts": encoded["counts"].decode("ascii"),
            }
            # Omit bbox from segmentation prediction results: COCO.loadRes
            # derives bbox and area from the mask rather than the detector box.
        else:
            if not all(isfinite(value) for value in box):
                continue
            x1, y1, x2, y2 = box
            x1, x2 = max(0, min(width, x1)), max(0, min(width, x2))
            y1, y2 = max(0, min(height, y1)), max(0, min(height, y2))
            if x2 <= x1 or y2 <= y1:
                continue
            bbox = [x1, y1, x2 - x1, y2 - y1]
            area = bbox[2] * bbox[3]
            row["bbox"] = bbox
        yield row, bbox, area


def prediction_rows(results, image_id, *, categories=None, task="segment"):
    """Return JSON-safe COCO predictions for one image, with confidence scores.

    Default IDs start at 1 in prompt order. Pass a fixed categories mapping
    when combining predictions from multiple images or evaluating a dataset.
    """
    categories = _categories(
        categories if categories is not None else
        {name: index + 1 for index, name in enumerate(results.names)}
    )
    return [row for row, _, _ in _instances(results, image_id, categories, task)]


def write_json(filename, data):
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


class CocoDataset:
    """Build a COCO auto-annotation dataset incrementally, without retaining masks.

    Use a stable prompt-to-category mapping and unique image IDs. Image files
    are not copied; file_name should be relative to your dataset image root.
    Exported pseudo-labels should be reviewed before training.
    """

    def __init__(self, categories, *, task="segment"):
        _validate_task(task)
        self._categories = _categories(categories)
        self._task = task
        self._image_ids = set()
        self._file_names = set()
        self._images = []
        self._annotations = []

    def add(self, results, file_name, *, image_id):
        """Append one image and its annotations, including images with no objects."""
        _positive_id(image_id, "image_id")
        if not isinstance(file_name, (str, Path)):
            raise TypeError("file_name must be a string or Path")
        file_name = str(file_name)
        if not file_name.strip():
            raise ValueError("file_name must not be empty")
        if image_id in self._image_ids or file_name in self._file_names:
            raise ValueError("Duplicate image ID or file name")
        width, height = results.image.size
        # Build before committing so invalid data never partially updates the dataset.
        annotations = []
        for row, bbox, area in _instances(results, image_id, self._categories, self._task):
            annotation = {
                "id": len(self._annotations) + len(annotations) + 1,
                "image_id": image_id,
                "category_id": row["category_id"],
                "bbox": bbox,
                "area": area,
                "iscrowd": 0,
            }
            if self._task == "segment":
                annotation["segmentation"] = row["segmentation"]
            annotations.append(annotation)
        self._images.append({
            "id": image_id, "file_name": file_name, "width": width, "height": height,
        })
        self._annotations.extend(annotations)
        self._image_ids.add(image_id)
        self._file_names.add(file_name)
        return len(annotations)

    def to_dict(self):
        """Return a JSON-safe COCO dataset snapshot (independent of the builder)."""
        return deepcopy({
            "info": {},
            "licenses": [],
            "images": self._images,
            "categories": [
                {"id": category_id, "name": name, "supercategory": ""}
                for name, category_id in self._categories.items()
            ],
            "annotations": self._annotations,
        })

    def save(self, filename):
        """Write the dataset JSON without copying the source images."""
        return write_json(filename, self.to_dict())
