"""User-friendly image inference on top of the SAM 3 processor."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Sequence, Union

import numpy as np
import torch
from PIL import Image, ImageDraw

from .model_builder import build_sam3_image_model
from .model.sam3_image_processor import Sam3Processor


@dataclass
class Results:
    """Image predictions in pixel XYXY coordinates, with RGB source image."""

    image: Image.Image
    boxes: torch.Tensor
    masks: torch.Tensor
    scores: torch.Tensor
    class_ids: torch.Tensor
    names: tuple

    @property
    def labels(self):
        """Return one prompt label per detection."""
        return [self.names[i] for i in self.class_ids.tolist()]

    def __len__(self):
        return len(self.scores)

    def plot(self, show_boxes=True, show_masks=True, show_conf=True, alpha=0.35):
        """Return an annotated RGB PIL image without modifying the source."""
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
        canvas = self.image.copy()
        palette = [(4, 42, 255), (0, 223, 183), (255, 68, 79), (255, 111, 221)]
        boxes = self.boxes.tolist()
        scores = self.scores.tolist()
        ids = self.class_ids.tolist()
        if show_masks:
            pixels = np.array(canvas)
            for mask, idx in zip(self.masks.numpy(), ids):
                color = np.asarray(palette[idx % len(palette)])
                pixels[mask] = (pixels[mask] * (1 - alpha) + color * alpha).astype(np.uint8)
            canvas = Image.fromarray(pixels)
        if show_boxes:
            draw = ImageDraw.Draw(canvas)
            for box, score, idx in zip(boxes, scores, ids):
                color = palette[idx % len(palette)]
                draw.rectangle(box, outline=color, width=2)
                label = self.names[idx]
                if show_conf:
                    label = f"{label} {score:.2f}"
                draw.text((max(0, box[0]), max(0, box[1] - 13)), label, fill=color)
        return canvas

    def show(self, **kwargs):
        """Display predictions using the local image viewer."""
        self.plot(**kwargs).show()

    def save(self, filename="sam3_results.png", **kwargs):
        """Save an annotated image and return its path."""
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.plot(**kwargs).save(path)
        return path

    def save_yolo(self, filename="sam3_results.txt"):
        """Write YOLO detection annotations and return the output path.

        Each row contains the zero-based prompt ID and normalized XYWH.
        Clip boxes to the image and skip non-finite or degenerate boxes.
        An image with no detections produces an empty label file.
        """
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        width, height = self.image.size
        lines = []
        for box, class_id in zip(self.boxes.tolist(), self.class_ids.tolist()):
            if not all(isfinite(value) for value in box):
                continue
            x1, y1, x2, y2 = box
            x1, x2 = max(0, min(width, x1)), max(0, min(width, x2))
            y1, y2 = max(0, min(height, y1)), max(0, min(height, y2))
            if x2 <= x1 or y2 <= y1:
                continue
            cx, cy = (x1 + x2) / (2 * width), (y1 + y2) / (2 * height)
            bw, bh = (x2 - x1) / width, (y2 - y1) / height
            lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return path


class SAM3:
    """Load SAM 3 once and run image inference with one or more text prompts."""

    def __init__(
        self, model=None, device=None, *, compile=False, text_cache_size=16,
        imgsz=1008, backbone_precision="fp32",
    ):
        """Use a local checkpoint, or download the default SAM 3 weights."""
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if model is not None and not Path(model).is_file():
            raise FileNotFoundError(f"Checkpoint not found: {model}")
        if type(imgsz) is not int or imgsz not in (336, 672, 1008):
            raise ValueError("imgsz must be 336, 672, or 1008")
        network = build_sam3_image_model(
            checkpoint_path=str(model) if model is not None else None,
            device=self.device,
            compile=compile,
            resolution=imgsz,
        )
        self.processor = Sam3Processor(
            network, device=self.device, text_cache_size=text_cache_size,
            resolution=imgsz, backbone_precision=backbone_precision,
        )

    def __call__(self, source, prompts, **kwargs):
        return self.predict(source, prompts, **kwargs)

    def predict(
        self,
        source: Union[str, Path, Image.Image, np.ndarray],
        prompts: Union[str, Sequence[str]],
        conf: float = 0.5,
    ) -> Results:
        """Predict on one image; NumPy sources must be uint8 RGB HWC arrays.

        The image embedding is reused across prompts. Results are CPU tensors
        with masks shaped (N, H, W). Class IDs follow the input prompt order.
        """
        names = (prompts,) if isinstance(prompts, str) else tuple(prompts)
        if not names or any(not isinstance(p, str) or not p.strip() for p in names):
            raise ValueError("Provide at least one non-empty text prompt")
        names = tuple(p.strip() for p in names)
        if len(set(names)) != len(names):
            raise ValueError("Prompts must be unique")
        if not 0 <= conf <= 1:
            raise ValueError("conf must be between 0 and 1")

        if isinstance(source, (str, Path)):
            with Image.open(source) as opened:
                image = opened.convert("RGB")
        elif isinstance(source, Image.Image):
            image = source.convert("RGB")
        elif isinstance(source, np.ndarray):
            if source.dtype != np.uint8 or source.ndim != 3 or source.shape[2] != 3:
                raise ValueError("NumPy images must be uint8 RGB arrays of shape (H, W, 3)")
            image = Image.fromarray(source)
        else:
            raise TypeError("source must be an image path, PIL image, or RGB NumPy array")

        self.processor.set_confidence_threshold(conf)
        state = self.processor.set_image(image)
        boxes, masks, scores, class_ids = [], [], [], []
        for idx, prompt in enumerate(names):
            self.processor.reset_all_prompts(state)
            prediction = self.processor.set_text_prompt(prompt=prompt, state=state)
            score = prediction["scores"].detach().cpu().reshape(-1)
            boxes.append(prediction["boxes"].detach().cpu().reshape(-1, 4))
            masks.append(prediction["masks"].detach().cpu().reshape(len(score), image.height, image.width).bool())
            scores.append(score)
            class_ids.append(torch.full((len(score),), idx, dtype=torch.long))

        # Avoid allocating and copying result tensors for a single prompt.
        merge = lambda parts: parts[0] if len(parts) == 1 else torch.cat(parts)
        return Results(
            image=image,
            boxes=merge(boxes),
            masks=merge(masks),
            scores=merge(scores),
            class_ids=merge(class_ids),
            names=names,
        )
