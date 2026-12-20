# SAM3 Inference

![Python 3.11 | 3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue?logo=python&logoColor=white)
![PyTorch 2.7](https://img.shields.io/badge/PyTorch-2.7-EE4B2B?logo=pytorch&logoColor=white)
[![Inference CI](https://github.com/RizwanMunawar/sam3-inference/actions/workflows/inference-ci.yml/badge.svg)](https://github.com/RizwanMunawar/sam3-inference/actions/workflows/inference-ci.yml)
[![SAM3 weights](https://img.shields.io/badge/Hugging%20Face-SAM3-yellow)](https://huggingface.co/facebook/sam3)

A lightweight, inference-focused implementation of [Meta's Segment Anything 3 (SAM 3)](https://github.com/facebookresearch/sam3). Detect and segment objects in images using text prompts, without custom model training.

![Prompt-based SAM3 image inference](assets/image-inference-demo.jpg)

## Features

- Single or multiple text prompts per image.
- Bounding boxes, instance masks, confidence scores and class labels.
- Automatic CUDA or CPU device selection for image inference.
- Built-in visualization and image saving.
- YOLO detection annotation generation and frame-by-frame video inference.
- Advanced geometric prompts through the low-level image processor.

This repository focuses on inference. Training, evaluation and agent workflows are not included; use the [official SAM3 repository](https://github.com/facebookresearch/sam3) for those workflows.

## Installation

Use Python **3.11 or 3.12**. PyTorch 2.7.0 and torchvision 0.22.0 are the versions used in CPU CI.

Create and activate an environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

On Windows, activate with `.venv\Scripts\activate` (Command Prompt) or `.venv\Scripts\Activate.ps1` (PowerShell).

Install PyTorch and torchvision for your device using **one** of the following options:

**CPU:**

```bash
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cpu
```

**NVIDIA GPU (CUDA 12.6 wheels):**

```bash
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
```

The GPU option requires a compatible NVIDIA GPU and driver. For other platforms or CUDA versions, see the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

Clone and install the repository:

```bash
git clone https://github.com/RizwanMunawar/sam3-inference.git
cd sam3-inference
python -m pip install -e .
```

Optional dependencies:

| Extra | Purpose | Installation |
| --- | --- | --- |
| `video` | OpenCV and additional video utilities | `python -m pip install -e ".[video]"` |
| `visualization` | Additional visualization utilities, including the legacy OpenCV helper | `python -m pip install -e ".[visualization]"` |
| `dev` | Regression tests and coverage | `python -m pip install -e ".[dev]"` |

The high-level image API uses Pillow and does not require OpenCV.

## Model weights

Request access to [facebook/sam3](https://huggingface.co/facebook/sam3) on Hugging Face, then download the official `sam3.pt` checkpoint to your working directory.

Alternatively, after access has been approved, authenticate with Hugging Face:

```bash
python -c "from huggingface_hub import login; login()"
```

Then use `SAM3()` to download the default SAM3 checkpoint automatically. `SAM3("sam3.pt")` uses a local checkpoint instead.

The real-checkpoint CI currently verifies **SAM3**. [SAM3.1 weights](https://huggingface.co/facebook/sam3.1) are available separately, but SAM3.1 compatibility is not established by this regression suite.

## Quick start

```python
from sam3 import SAM3

model = SAM3("sam3.pt")
results = model.predict("assets/images/dogs.jpg", prompts="dog")
results.save("output.jpg")
```

The same model can be reused for any number of images and prompts.

### Multiple text prompts

```python
results = model.predict(
    "assets/images/dogs.jpg",
    prompts=["white dog", "black dog"],
    conf=0.5,
)
results.show()
```

Each prompt is evaluated separately using the same image embedding. Class IDs follow the order of the prompts, and overlapping predictions from different prompts are retained.

### Input and inference options

| Option | Description |
| --- | --- |
| `source` | Local image path, PIL image, or uint8 RGB NumPy array of shape `(H, W, 3)`. |
| `prompts` | A nonempty text prompt or a sequence of unique, nonempty text prompts. |
| `conf` | Confidence threshold from 0 to 1 (default: 0.5). |
| `device` | Set at model initialization. Automatically selects CUDA when available, otherwise CPU. |
| `text_cache_size` | Number of reusable text embeddings cached by the model (default: 16; 0 disables caching). |

To explicitly run on CPU:

```python
model = SAM3("sam3.pt", device="cpu")
```

For CUDA, use `device="cuda"` with a compatible PyTorch installation.

### Working with results

```python
results = model("assets/images/dogs.jpg", prompts=["white dog", "black dog"])

print(results.boxes)
print(results.scores)
print(results.labels)
print(len(results))

image = results.plot(show_boxes=True, show_masks=True, show_conf=True, alpha=0.35)
results.save("predictions/dogs.png")
```

| Attribute | Description |
| --- | --- |
| `boxes` | CPU tensor of shape `(N, 4)` in pixel XYXY coordinates. |
| `masks` | Boolean CPU tensor of shape `(N, H, W)`. |
| `scores` | CPU tensor of shape `(N,)` containing confidence scores. |
| `class_ids` | CPU tensor of shape `(N,)` containing zero-based prompt indices. |
| `names` | Tuple of prompt names, in input order. |
| `labels` | List containing the prompt name for each detection. |
| `image` | Original RGB PIL image. |

`plot()` returns an annotated PIL image without modifying the source, `show()` opens the local image viewer, and `save()` writes an annotated image and returns its path. Here, `N` is the number of detections, and `H` and `W` are the original image dimensions.

## Auto-annotation in YOLO format

![SAM3 auto-annotation workflow](assets/sam3-autoannotate.png)

Generate YOLO **object detection** labels for a folder of images using one or more prompts. Each output row contains a class ID followed by normalized center x, center y, width and height.

```python
from pathlib import Path
from sam3 import SAM3

model = SAM3("sam3.pt")
prompts = ["dog", "cat"]
images_dir = Path("assets/images")
labels_dir = Path("yolo_labels")
labels_dir.mkdir(exist_ok=True)

for source in sorted(images_dir.iterdir()):
    if not source.is_file() or source.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue

    results = model(source, prompts=prompts, conf=0.5)
    w, h = results.image.size
    lines = []

    for box, class_id in zip(results.boxes.tolist(), results.class_ids.tolist()):
        x1, y1, x2, y2 = box
        x1, x2 = max(0, min(w, x1)), max(0, min(w, x2))
        y1, y2 = max(0, min(h, y1)), max(0, min(h, y2))
        if x2 <= x1 or y2 <= y1:
            continue

        cx, cy = (x1 + x2) / (2 * w), (y1 + y2) / (2 * h)
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    (labels_dir / f"{source.stem}.txt").write_text(
        "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
    )
```

The prompt order defines the dataset's class IDs (in this example, `dog=0` and `cat=1`). Review generated annotations before training a downstream detector. Use unique image stems to avoid annotation filename collisions. This example exports bounding boxes, not segmentation polygons.

The existing OpenCV-based `sam3.visualize.utils.draw_box_and_masks` and `save_yolo_annotations` helpers are also available with the `visualization` extra.

## Video inference

Install video dependencies first:

```bash
python -m pip install -e ".[video]"
```

Process video frames independently using the same image model:

```python
import cv2
import numpy as np
from sam3 import SAM3

model = SAM3("sam3.pt")
cap = cv2.VideoCapture("input.mp4")
if not cap.isOpened():
    cap.release()
    raise RuntimeError("Could not open input video")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
writer = cv2.VideoWriter(
    "output.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
)
if not writer.isOpened():
    cap.release()
    writer.release()
    raise RuntimeError("Could not open output video writer")

try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = model(rgb, prompts="dog", conf=0.5)
        annotated = np.asarray(results.plot())
        writer.write(cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
finally:
    cap.release()
    writer.release()
```

This is frame-by-frame segmentation, not object tracking: it does not maintain identities or temporal state or copy the audio track. The high-level `SAM3` API accepts images, not a video filename.

The original low-level native video predictor remains available in `sam3.model_builder` for advanced tracking workflows, but requires CUDA and is not covered by the real-checkpoint CPU integration test.

## Advanced prompt-based inference

The original image model builder and processor remain available for users who need more control.

```python
from PIL import Image
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

device = "cpu"
model = build_sam3_image_model(checkpoint_path="sam3.pt", device=device)
processor = Sam3Processor(model, device=device)

with Image.open("assets/images/dogs.jpg") as image:
    state = processor.set_image(image.convert("RGB"))

predictions = processor.set_text_prompt(prompt="dog", state=state)
```

Use geometric box prompts with normalized center x, center y, width and height coordinates:

```python
processor.reset_all_prompts(state)
predictions = processor.add_geometric_prompt(
    box=[0.5, 0.5, 0.3, 0.3],
    label=True,
    state=state,
)
```

`label=True` supplies a positive example, and `False` supplies a negative example. The low-level processor also allows text and geometric prompts to be combined. The high-level `SAM3.predict()` interface currently accepts text prompts only.

## Testing

Run the CPU regression tests locally with the test dependencies installed:

```bash
python -m pip install -e ".[dev]"
python -m pip install psutil scipy "opencv-python-headless<4.12"
python -m pytest -ra
```

The [Inference CI workflow](.github/workflows/inference-ci.yml) runs CPU regression tests on Python 3.11 and 3.12. It also runs a real SAM3 checkpoint smoke test on dog, apple and car images, validating boxes, masks, labels, scores, annotated output and repeated inference with cached text embeddings.

The checkpoint job requires a repository secret named `HF_TOKEN` with approved access to `facebook/sam3`. Download the `sam3-real-image-predictions` artifact from the [GitHub Actions runs](https://github.com/RizwanMunawar/sam3-inference/actions/workflows/inference-ci.yml) to inspect input images, predictions and JSON results.

These are regression and smoke tests, not an annotated accuracy benchmark. CUDA execution, native video tracking, full video and annotation workflows, and SAM3.1 still need end-to-end regression coverage.

## License and references

This project is licensed under the [SAM License](LICENSE).

- [Official SAM3 implementation and research](https://github.com/facebookresearch/sam3)
- [SAM3 model weights](https://huggingface.co/facebook/sam3)
- [Explore this repository with DeepWiki](https://deepwiki.com/RizwanMunawar/sam3-inference)
