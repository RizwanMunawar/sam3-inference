"""Native SAM3 video tracking with a persistent text prompt."""

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import os
from typing import Iterator

import numpy as np
from PIL import Image, ImageDraw


@dataclass
class VideoResults:
    """Predictions for one frame, with native IDs scoped to the video session."""

    frame_index: int
    prompt: str
    boxes: np.ndarray
    masks: np.ndarray
    scores: np.ndarray
    track_ids: np.ndarray

    def __len__(self):
        return len(self.track_ids)

    @classmethod
    def _from_output(cls, frame_index, prompt, outputs):
        masks = np.array(outputs["out_binary_masks"], dtype=bool, copy=True)
        height, width = masks.shape[1:]
        boxes = np.array(outputs["out_boxes_xywh"], dtype=np.float32, copy=True)
        # Native output is normalized top-left XYWH; expose pixel XYXY.
        boxes *= [width, height, width, height]
        boxes[:, 2:] += boxes[:, :2]
        return cls(
            frame_index, prompt, boxes, masks,
            np.array(outputs["out_probs"], dtype=np.float32, copy=True),
            np.array(outputs["out_obj_ids"], dtype=np.int64, copy=True),
        )

    def plot(self, image: Image.Image, alpha=0.35) -> Image.Image:
        """Overlay masks, boxes and IDs on the corresponding RGB video frame."""
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
        if image.size != (self.masks.shape[2], self.masks.shape[1]):
            raise ValueError("Image size must match the original video frame")
        pixels = np.array(image.convert("RGB"))
        palette = [(4, 42, 255), (0, 223, 183), (255, 68, 79), (255, 111, 221)]
        for mask, track_id in zip(self.masks, self.track_ids):
            color = np.asarray(palette[int(track_id) % len(palette)])
            pixels[mask] = (pixels[mask] * (1 - alpha) + color * alpha).astype(np.uint8)
        canvas = Image.fromarray(pixels)
        draw = ImageDraw.Draw(canvas)
        for box, score, track_id in zip(self.boxes, self.scores, self.track_ids):
            color = palette[int(track_id) % len(palette)]
            draw.rectangle(box.tolist(), outline=color, width=2)
            draw.text(
                (max(0, float(box[0])), max(0, float(box[1]) - 13)),
                f"{self.prompt} #{track_id} {score:.2f}",
                fill=color,
            )
        return canvas


def _build_predictor(checkpoint_path):
    # Keep video dependencies optional for image-only installations.
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Native SAM3 video tracking requires a CUDA GPU")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1 or int(os.environ.get("RANK", "0")) != 0:
        raise RuntimeError("SAM3Video supports single-GPU inference only")
    from .model.sam3_video_predictor import Sam3VideoPredictor
    return Sam3VideoPredictor(checkpoint_path=checkpoint_path)


class SAM3Video:
    """Load the native CUDA video predictor once and reuse it across videos.

    Each track() call opens a new session with one semantic text prompt.
    Exhaust or explicitly close the iterator before starting another call.
    """

    def __init__(self, model=None):
        if model is not None and not Path(model).is_file():
            raise FileNotFoundError(f"Checkpoint not found: {model}")
        self._predictor = _build_predictor(str(model) if model is not None else None)
        self._active = False

    def track(self, source, prompts) -> Iterator[VideoResults]:
        """Propagate a single text prompt from frame zero through an MP4 video."""
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Video not found: {source}")
        if path.suffix.lower() != ".mp4":
            raise ValueError("Native video tracking accepts an MP4 file")
        if not isinstance(prompts, str) or not prompts.strip() or prompts.strip() == "visual":
            raise ValueError("Provide one non-empty semantic text prompt")
        if self._active:
            raise RuntimeError("Finish or close the active video iterator first")
        prompt = prompts.strip()
        self._active = True
        session_id = None
        try:
            session_id = self._predictor.handle_request({
                "type": "start_session", "resource_path": str(path),
            })["session_id"]
            self._predictor.handle_request({
                "type": "add_prompt", "session_id": session_id,
                "frame_index": 0, "text": prompt,
            })
            # The propagation stream includes frame zero; do not emit the
            # preliminary prompt response, which precedes hotstart filtering.
            stream = self._predictor.handle_stream_request({
                "type": "propagate_in_video", "session_id": session_id,
                "propagation_direction": "forward", "start_frame_index": 0,
            })
            with closing(stream):
                for response in stream:
                    yield VideoResults._from_output(
                        response["frame_index"], prompt, response["outputs"],
                    )
        finally:
            try:
                if session_id is not None:
                    self._predictor.handle_request({
                        "type": "close_session", "session_id": session_id,
                    })
            finally:
                self._active = False

    def save_video(self, source, prompts, filename="sam3_video.mp4", alpha=0.35):
        """Run native tracking and save an annotated MP4 (without audio)."""
        import cv2

        source, filename = Path(source), Path(filename)
        if source.resolve() == filename.resolve():
            raise ValueError("Output video must differ from the input")
        if filename.suffix.lower() != ".mp4":
            raise ValueError("Output filename must have an .mp4 extension")
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
        cap = cv2.VideoCapture(str(source))
        writer = None
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video: {source}")
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if not np.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
                raise RuntimeError("Invalid video metadata")
            filename.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(
                str(filename), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height),
            )
            if not writer.isOpened():
                raise RuntimeError(f"Could not create video: {filename}")
            count = 0
            with closing(self.track(source, prompts)) as results:
                for result in results:
                    ok, frame = cap.read()
                    if not ok or result.frame_index != count:
                        raise RuntimeError("Video frames and tracking outputs are not aligned")
                    rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    annotated = np.asarray(result.plot(rgb, alpha=alpha))
                    writer.write(cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
                    count += 1
            if count == 0 or cap.read()[0]:
                raise RuntimeError("Tracking did not return every video frame")
        finally:
            cap.release()
            if writer is not None:
                writer.release()
        return filename
