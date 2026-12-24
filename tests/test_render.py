"""Image/video overlay regression tests (no weights required)."""

import numpy as np
import pytest
from PIL import Image

from sam3.visualize.render import PALETTE, render_predictions


def test_mask_extent_and_alpha():
    image = Image.new("RGB", (24, 16), (30, 40, 50))
    masks = np.zeros((2, 16, 24), dtype=bool)
    masks[0, 2:6, 10:20] = True  # deliberately outside the supplied box
    masks[1, 10:13, 4:9] = True
    boxes = [(0, 0, 5, 5), (4, 10, 9, 13)]
    ids = [0, 1]
    rendered = render_predictions(
        image, boxes, masks, ids, ["dog", "cat"], [0.9, 0.8],
        alpha=1, show_boxes=False,
    )
    assert rendered.getpixel((15, 4)) == PALETTE[0]
    assert rendered.getpixel((6, 11)) == PALETTE[1]
    assert rendered.getpixel((0, 0)) == (30, 40, 50)
    assert image.getpixel((15, 4)) == (30, 40, 50)
    transparent = render_predictions(
        image, boxes, masks, ids, ["dog", "cat"], [0.9, 0.8],
        alpha=0, show_boxes=False,
    )
    assert transparent.tobytes() == image.tobytes()


def test_overlap_blending_matches_previous_renderer_within_one_level_per_layer():
    image = Image.new("RGB", (20, 15), (100, 110, 120))
    masks = np.zeros((2, 15, 20), dtype=bool)
    masks[0, :10, :10] = True
    masks[1, 3:13, 5:15] = True
    pixels = np.array(image)
    for mask, color in zip(masks, PALETTE):
        pixels[mask] = (pixels[mask] * 0.65 + np.asarray(color) * 0.35).astype(np.uint8)
    rendered = render_predictions(
        image, (), masks, [0, 1], (), (), show_boxes=False,
    )
    np.testing.assert_allclose(np.asarray(rendered, dtype=np.int16), pixels.astype(np.int16), atol=2)


def test_boxes_only_and_label_options():
    image = Image.new("RGB", (160, 80))
    boxes = [(-4, 1, 60, 40), (float("nan"), 1, 60, 40), (90, 10, 155, 79)]
    ids = [0, 1, 2]
    labels = ["a long descriptive label", "invalid", "dog"]
    scores = [0.9, 0.6, 0.9]
    plain = render_predictions(image, boxes, None, ids, labels, scores, show_labels=False)
    marked = render_predictions(image, boxes, None, ids, labels, scores, font_size=14)
    assert plain.size == marked.size == image.size
    assert plain.tobytes() != marked.tobytes()
    assert plain.getpixel((0, 10)) == PALETTE[0]
    assert image.getpixel((0, 10)) == (0, 0, 0)
    with pytest.raises(ValueError):
        render_predictions(image, boxes, None, ids, labels, scores, line_width=0)
