"""Benchmark mask-overlay rendering independently from model inference."""

import argparse
import statistics
import time
from math import ceil, sqrt

import numpy as np
from PIL import Image

from sam3.visualize.render import PALETTE, render_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--instances", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.width, args.height, args.instances, args.repeats) < 1:
        parser.error("All numeric arguments must be positive")

    width, height, count = args.width, args.height, args.instances
    image = Image.new("RGB", (width, height), (40, 50, 60))
    masks = np.zeros((count, height, width), dtype=bool)
    cells = ceil(sqrt(count))
    boxes = []
    for i in range(count):
        left, top = (i % cells) * width // cells, (i // cells) * height // cells
        right = min(width, left + max(1, width // cells // 2))
        bottom = min(height, top + max(1, height // cells // 2))
        masks[i, top:bottom, left:right] = True
        boxes.append((left, top, right, bottom))
    identifiers = list(range(count))
    alpha = 0.35

    def previous():
        pixels = np.array(image)
        for mask, identifier in zip(masks, identifiers):
            color = np.asarray(PALETTE[identifier % len(PALETTE)])
            pixels[mask] = (pixels[mask] * (1 - alpha) + color * alpha).astype(np.uint8)
        return Image.fromarray(pixels)

    def current():
        return render_predictions(
            image, boxes, masks, identifiers, (), (),
            show_boxes=False, alpha=alpha,
        )

    # Pillow rounds alpha composition; the old NumPy renderer truncated it.
    np.testing.assert_allclose(
        np.asarray(previous(), dtype=np.int16),
        np.asarray(current(), dtype=np.int16), atol=1,
    )
    medians = []
    for name, render in [("previous", previous), ("current", current)]:
        render()
        elapsed = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            render()
            elapsed.append(time.perf_counter() - start)
        median = statistics.median(elapsed)
        medians.append(median)
        print(f"{name}: {median * 1000:.2f} ms median")
    print(f"{medians[0] / medians[1]:.2f}x mask-overlay speedup (not model inference)")


if __name__ == "__main__":
    main()
