"""Fast, dependency-light rendering shared by image and video inference."""

from functools import lru_cache
from math import isfinite

import numpy as np
from PIL import Image, ImageDraw, ImageFont


PALETTE = (
    (4, 42, 255), (0, 223, 183), (255, 68, 79), (255, 111, 221),
    (204, 237, 0), (11, 219, 235), (255, 160, 55), (160, 126, 255),
)


@lru_cache(maxsize=32)
def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Older Pillow releases have a fixed-size default font.
        return ImageFont.load_default()


def _text_color(color):
    # WCAG relative luminance: choose the higher-contrast black/white text.
    linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
              for v in (c / 255 for c in color)]
    luminance = sum(weight * value for weight, value in zip((0.2126, 0.7152, 0.0722), linear))
    return (0, 0, 0) if luminance > 0.179 else (255, 255, 255)


def render_predictions(
    image, boxes, masks, identifiers, labels, scores, *,
    show_boxes=True, show_masks=True, show_conf=True, show_labels=True,
    alpha=0.35, line_width=None, font_size=None,
):
    """Return a new RGB image with translucent masks and readable, clipped labels.

    Mask blending runs in Pillow's native paste implementation and touches only
    the mask's bounding rectangle, avoiding full-frame NumPy advanced indexing.
    Regions outside the detection box are not cropped away.
    """
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    if line_width is not None and (type(line_width) is not int or line_width < 1):
        raise ValueError("line_width must be a positive integer")
    if font_size is not None and (type(font_size) is not int or font_size < 1):
        raise ValueError("font_size must be a positive integer")
    canvas = image.copy() if image.mode == "RGB" else image.convert("RGB")
    width, height = canvas.size
    colors = [PALETTE[int(identifier) % len(PALETTE)] for identifier in identifiers]

    if show_masks and masks is not None and alpha > 0:
        opacity = round(255 * alpha)
        for mask, color in zip(masks, colors):
            # PIL mode 1 represents the boolean mask without creating a float
            # RGB array per instance. Crop to the mask's own bounds, not a box.
            mask_image = Image.fromarray(np.asarray(mask, dtype=bool))
            bounds = mask_image.getbbox()
            if bounds is None:
                continue
            region = mask_image.crop(bounds)
            if opacity != 255:
                region = region.convert("L").point([0] * 255 + [opacity])
            canvas.paste(color, bounds, region)

    if not show_boxes:
        return canvas
    draw = ImageDraw.Draw(canvas)
    stroke = line_width if line_width is not None else max(1, round(min(width, height) / 320))
    size = font_size if font_size is not None else max(11, min(32, round(min(width, height) / 40)))
    font = _font(size) if show_labels else None
    pad = max(2, size // 5)
    for box, color, label, score in zip(boxes, colors, labels, scores):
        x1, y1, x2, y2 = (float(v) for v in box)
        if not all(isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
            continue
        if x2 < 0 or y2 < 0 or x1 >= width or y1 >= height:
            continue
        x1, x2 = max(0, x1), min(width - 1, x2)
        y1, y2 = max(0, y1), min(height - 1, y2)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=stroke)
        if not show_labels:
            continue
        text = f"{label} {float(score):.2f}" if show_conf else str(label)
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        tag_w, tag_h = min(width, right - left + 2 * pad), min(height, bottom - top + 2 * pad)
        tx = max(0, min(round(x1), width - tag_w))
        ty = max(0, min(round(y1) - tag_h, height - tag_h))
        draw.rectangle((tx, ty, tx + tag_w - 1, ty + tag_h - 1), fill=color)
        draw.text((tx + pad - left, ty + pad - top), text, fill=_text_color(color), font=font)
    return canvas
