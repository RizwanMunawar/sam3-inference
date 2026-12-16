"""Real checkpoint inference on repository images; no mocks or synthetic outputs."""
import json
import os
import time
from pathlib import Path

import pytest
import torch
from PIL import Image, ImageChops

from sam3 import SAM3

ROOT = Path(__file__).resolve().parents[1]
CONFIDENCE = 0.3


@pytest.fixture(scope="module")
def model():
    return SAM3(os.environ["SAM3_TEST_CHECKPOINT"], device="cpu")


@pytest.mark.parametrize(
    "filename,prompt",
    [("dogs.jpg", "dog"), ("apples.jpg", "apple"), ("car.jpg", "car")],
)
def test_real_image_inference(model, tmp_path, filename, prompt):
    source = ROOT / "assets" / "images" / filename
    with Image.open(source) as image:
        raw = image.convert("RGB")
    width, height = raw.size
    started = time.perf_counter()
    result = model.predict(source, prompts=prompt, conf=CONFIDENCE)
    elapsed = time.perf_counter() - started
    count = len(result)

    # Save evidence before assertions so a failed semantic check can be inspected.
    artifact_dir = Path(os.environ.get("SAM3_TEST_OUTPUT_DIR", str(tmp_path)))
    artifact_dir.mkdir(parents=True, exist_ok=True)
    stem = source.stem
    report = {
        "image": filename,
        "prompt": prompt,
        "confidence_threshold": CONFIDENCE,
        "detections": count,
        "labels": result.labels,
        "scores": result.scores.tolist(),
        "boxes_xyxy": result.boxes.tolist(),
        "inference_seconds": round(elapsed, 3),
        "device": "cpu",
    }
    (artifact_dir / f"{stem}.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    raw.save(artifact_dir / f"{stem}-input.png")
    output = result.save(artifact_dir / f"{stem}-prediction.png")
    print(f"{filename}: {count} {prompt} detections in {elapsed:.2f}s")

    assert count > 0, f"No {prompt} detected in {filename}"
    assert result.boxes.shape == (count, 4)
    assert result.masks.shape == (count, height, width)
    assert result.scores.shape == (count,)
    assert result.class_ids.shape == (count,)
    assert result.masks.dtype == torch.bool
    assert result.masks.flatten(1).any(dim=1).all(), "Empty predicted mask"
    assert result.labels == [prompt] * count
    for tensor in (result.boxes, result.masks, result.scores, result.class_ids):
        assert tensor.device.type == "cpu"
    assert torch.isfinite(result.boxes).all()
    assert torch.isfinite(result.scores).all()
    assert ((result.scores > CONFIDENCE) & (result.scores <= 1)).all()
    assert (result.boxes[:, 2:] > result.boxes[:, :2]).all()
    with Image.open(output) as image:
        assert image.size == (width, height)
        assert ImageChops.difference(raw, image.convert("RGB")).getbbox() is not None

    # Preserve the existing repeat-inference regression for cached text embeddings.
    if filename == "dogs.jpg":
        repeated = model.predict(source, prompts=prompt, conf=CONFIDENCE)
        torch.testing.assert_close(repeated.boxes, result.boxes)
        torch.testing.assert_close(repeated.scores, result.scores)
        torch.testing.assert_close(repeated.masks, result.masks, rtol=0, atol=0)
