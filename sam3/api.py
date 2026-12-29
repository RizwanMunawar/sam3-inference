"""User-friendly image inference on top of the SAM 3 processor."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import torch
from PIL import Image

from .model_builder import build_sam3_image_model
from .model.sam3_image_processor import Sam3Processor
from .visualize.render import render_predictions


@dataclass
class Results:
    """Image predictions in pixel XYXY coordinates, with RGB source image."""

    image: Image.Image
    boxes: torch.Tensor
    masks: Optional[torch.Tensor]
    scores: torch.Tensor
    class_ids: torch.Tensor
    names: tuple

    @property
    def labels(self):
        """Return one prompt label per detection."""
        return [self.names[i] for i in self.class_ids.tolist()]

    def __len__(self):
        return len(self.scores)

    def plot(
        self, show_boxes=True, show_masks=True, show_conf=True, alpha=0.35,
        show_labels=True, line_width=None, font_size=None,
    ):
        """Return an annotated RGB PIL image without modifying the source.

        Box-only results have no masks. The renderer still draws detections.
        """
        ids = self.class_ids.tolist()
        return render_predictions(
            self.image, self.boxes.tolist() if show_boxes else (),
            self.masks.numpy() if show_masks and self.masks is not None else None,
            ids, [self.names[i] for i in ids] if show_boxes else (),
            self.scores.tolist() if show_boxes else (),
            show_boxes=show_boxes, show_masks=show_masks, show_conf=show_conf,
            show_labels=show_labels, alpha=alpha, line_width=line_width, font_size=font_size,
        )

    def show(self, **kwargs):
        """Display predictions using the local image viewer."""
        self.plot(**kwargs).show()

    def save(self, filename="sam3_results.png", **kwargs):
        """Save an annotated image and return its path."""
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.plot(**kwargs).save(path)
        return path

    def to_coco(self, image_id, *, categories=None, task="segment"):
        """Return JSON-safe COCO prediction rows with pixel geometry and scores."""
        from .coco import prediction_rows
        return prediction_rows(self, image_id, categories=categories, task=task)

    def save_coco(self, filename="sam3_results.json", *, image_id, categories=None, task="segment"):
        """Write COCO prediction JSON; use task="detect" for boxes-only results."""
        from .coco import write_json
        return write_json(filename, self.to_coco(image_id, categories=categories, task=task))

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
        imgsz=1008, backbone_precision="fp32", cpu_packed_mlp=True,
        cpu_packed_attention=True, backbone_backend="pytorch",
    ):
        """Use a local checkpoint, or download the default SAM 3 weights."""
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if backbone_backend not in ("pytorch", "openvino"):
            raise ValueError("backbone_backend must be pytorch or openvino")
        if backbone_backend == "openvino":
            if torch.device(self.device).type != "cpu" or backbone_precision != "fp32" or compile:
                raise ValueError("OpenVINO requires device='cpu', FP32 and compile=False")
            # Export the standard graph, not the private oneDNN operators.
            cpu_packed_mlp = cpu_packed_attention = False
            from .model.openvino_backend import OpenVINOBackbone
            try:
                import openvino  # noqa: F401
            except ImportError as exc:
                raise ImportError("Install sam3-inference[openvino] to use the OpenVINO backend") from exc
        if model is not None and not Path(model).is_file():
            raise FileNotFoundError(f"Checkpoint not found: {model}")
        if type(imgsz) is not int or imgsz not in (336, 672, 1008):
            raise ValueError("imgsz must be 336, 672, or 1008")
        network = build_sam3_image_model(
            checkpoint_path=str(model) if model is not None else None,
            device=self.device,
            compile=compile,
            resolution=imgsz,
            cpu_packed_mlp=cpu_packed_mlp,
            cpu_packed_attention=cpu_packed_attention,
        )
        if backbone_backend == "openvino":
            neck = network.backbone.vision_backbone
            neck.openvino_backbone = OpenVINOBackbone(neck.trunk, imgsz)
        self.processor = Sam3Processor(
            network, device=self.device, text_cache_size=text_cache_size,
            resolution=imgsz, backbone_precision=backbone_precision,
            retain_mask_logits=False,
        )

    def __call__(self, source, prompts, **kwargs):
        return self.predict(source, prompts, **kwargs)

    def predict_batch(
        self, sources, prompts, conf=0.5, *, batch_size=2,
        return_masks=True, stream=False,
    ):
        """Batch image inference with shared text prompts and original-size results.

        Accept an iterable of image paths, PIL images or RGB uint8 arrays.
        Return a list in source order, or a lazy iterator when stream=True.
        Only batch_size images are encoded at once. Full masks are the
        default; batch_size=1 uses the ordinary single-image path.
        """
        from .batch import predict_batch
        return predict_batch(
            self, sources, prompts, conf, batch_size=batch_size,
            return_masks=return_masks, stream=stream,
        )

    def predict(
        self,
        source: Union[str, Path, Image.Image, np.ndarray],
        prompts: Union[str, Sequence[str]],
        conf: float = 0.5,
        *,
        return_masks: bool = True,
        prune_masks: bool = False,
    ) -> Results:
        """Predict on one image; NumPy sources must be uint8 RGB HWC arrays.

        The image embedding is reused across prompts. Results are CPU tensors
        with masks shaped (N, H, W), or None when return_masks=False.
        Class IDs follow input prompt order. Opt-in prune_masks decodes only
        accepted instance queries; mask edges may differ by floating-point rounding.
        """
        names = _validate_prediction_options(prompts, conf, return_masks, prune_masks)
        image = _load_image(source)
        state = self.processor.set_image(image)
        return self._predict_prepared(image, state, names, conf, return_masks, prune_masks)

    def prepare(self, source) -> "ImageSession":
        """Encode an image once for repeated, independent text-prompt queries.

        Holds image features on the model device until closed. Use with
        unchanged model weights, device and precision; calls on one model
        must be sequential (not thread-safe).
        """
        image = _load_image(source).copy()
        return ImageSession(self, image, self.processor.set_image(image))

    def _predict_prepared(self, image, state, names, conf, return_masks, prune_masks):
        self.processor.set_confidence_threshold(conf)
        boxes, masks, scores, class_ids = [], [], [], []
        for idx, prompt in enumerate(names):
            self.processor.reset_all_prompts(state)
            options = {}
            if not return_masks:
                options["return_masks"] = False
            elif prune_masks:
                options["prune_masks"] = True
            prediction = self.processor.set_text_prompt(prompt=prompt, state=state, **options)
            score = prediction["scores"].detach().cpu().reshape(-1)
            boxes.append(prediction["boxes"].detach().cpu().reshape(-1, 4))
            if return_masks:
                masks.append(prediction["masks"].detach().cpu().reshape(len(score), image.height, image.width).bool())
            scores.append(score)
            class_ids.append(torch.full((len(score),), idx, dtype=torch.long))

        # Avoid allocating and copying result tensors for a single prompt.
        merge = lambda parts: parts[0] if len(parts) == 1 else torch.cat(parts)
        return Results(
            image=image,
            boxes=merge(boxes),
            masks=merge(masks) if return_masks else None,
            scores=merge(scores),
            class_ids=merge(class_ids),
            names=names,
        )


class ImageSession:
    """Reusable image features for interactive text queries on one image.

    Results use the same grounding and mask decoder as SAM3.predict.
    A session owns its feature state and must be closed to release it.
    """

    def __init__(self, model, image, state):
        self._model = model
        self._image = image
        self._state = state

    def predict(self, prompts, conf=0.5, *, return_masks=True, prune_masks=False):
        """Run new prompts without recomputing the visual backbone."""
        if self._state is None:
            raise RuntimeError("Image session is closed")
        names = _validate_prediction_options(prompts, conf, return_masks, prune_masks)
        # Grounding overwrites prompt fields and results. Start from a fresh
        # mapping each time while sharing the immutable vision tensors.
        state = dict(self._state)
        state["backbone_out"] = dict(self._state["backbone_out"])
        return self._model._predict_prepared(
            self._image.copy(), state, names, conf, return_masks, prune_masks,
        )

    def close(self):
        """Release references to the device-resident image features."""
        self._state = self._image = self._model = None

    def __enter__(self):
        if self._state is None:
            raise RuntimeError("Image session is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def _validate_prediction_options(prompts, conf, return_masks, prune_masks):
    names = (prompts,) if isinstance(prompts, str) else tuple(prompts)
    if not names or any(not isinstance(p, str) or not p.strip() for p in names):
        raise ValueError("Provide at least one non-empty text prompt")
    names = tuple(p.strip() for p in names)
    if len(set(names)) != len(names):
        raise ValueError("Prompts must be unique")
    if not 0 <= conf <= 1:
        raise ValueError("conf must be between 0 and 1")
    if type(return_masks) is not bool or type(prune_masks) is not bool:
        raise TypeError("return_masks and prune_masks must be boolean")
    if prune_masks and not return_masks:
        raise ValueError("prune_masks requires return_masks=True")
    return names


def _load_image(source):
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
    return image
