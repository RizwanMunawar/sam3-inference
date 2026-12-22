# SAM3 Inference

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4B2B?logo=pytorch&logoColor=white)
[![Inference CI](https://github.com/RizwanMunawar/sam3-inference/actions/workflows/inference-ci.yml/badge.svg)](https://github.com/RizwanMunawar/sam3-inference/actions/workflows/inference-ci.yml)
[![Hugging Face weights](https://img.shields.io/badge/Hugging%20Face-SAM3-yellow?logo=huggingface)](https://huggingface.co/facebook/sam3)
[![GitHub stars](https://img.shields.io/github/stars/RizwanMunawar/sam3-inference)](https://github.com/RizwanMunawar/sam3-inference/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/RizwanMunawar/sam3-inference)](https://github.com/RizwanMunawar/sam3-inference/forks)
[![License](https://img.shields.io/badge/License-SAM-blue)](LICENSE)
![README views](https://komarev.com/ghpvc/?username=RizwanMunawar-sam3-inference&label=README%20views&color=blue)

Use [SAM 3](https://github.com/facebookresearch/sam3) to find and segment objects with text prompts. No custom training is needed.

## Installation

Use Python 3.11 or 3.12. Install PyTorch for your device first.

**CPU:**

```bash
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cpu
```

**NVIDIA GPU (CUDA 12.6):**

```bash
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
```

For other devices, see the [PyTorch guide](https://pytorch.org/get-started/locally/).

```bash
git clone https://github.com/RizwanMunawar/sam3-inference.git
cd sam3-inference
python -m pip install -e .
```

**Weights:** Request access to [facebook/sam3](https://huggingface.co/facebook/sam3) and download the official `sam3.pt` checkpoint to the repository directory. Or authenticate with Hugging Face and call `SAM3()` to download the default weights. The examples below use the local checkpoint.

## Python examples

Run these examples from the repository root. Sample images are in [assets/images](assets/images).

### 1. Segment objects in an image

```python
from sam3 import SAM3

model = SAM3("sam3.pt")
results = model.predict("assets/images/dogs.jpg", prompts="dog")

print(f"Found {len(results)} dogs")
results.save("outputs/dogs.jpg")
```

### 2. Detect multiple classes

Each prompt gets its own class ID, starting at zero.

```python
from sam3 import SAM3

model = SAM3("sam3.pt")
results = model.predict(
    "assets/images/zoo.jpg",
    prompts=["zebra", "giraffe"],
    conf=0.5,
)

for label, score in zip(results.labels, results.scores.tolist()):
    print(f"{label}: {score:.2f}")

results.save("outputs/zoo.jpg")
```

### 3. Read boxes, masks, and scores

Boxes use pixel coordinates `(x1, y1, x2, y2)`. Masks contain True or False values for each pixel.

```python
from sam3 import SAM3

model = SAM3("sam3.pt")
results = model("assets/images/car.jpg", prompts="car")

for box, mask, score in zip(results.boxes, results.masks, results.scores):
    print("Box:", box.tolist())
    print("Mask pixels:", int(mask.sum().item()))
    print("Score:", float(score))
```

### 4. Save each mask as an image

```python
from pathlib import Path
from PIL import Image
from sam3 import SAM3

model = SAM3("sam3.pt")
results = model("assets/images/apples.jpg", prompts="apple")

output_dir = Path("outputs/masks")
output_dir.mkdir(parents=True, exist_ok=True)

for i, mask in enumerate(results.masks):
    image = Image.fromarray(mask.numpy().astype("uint8") * 255)
    image.save(output_dir / f"apple_{i}.png")
```

### 5. Show masks or bounding boxes

```python
from sam3 import SAM3

model = SAM3("sam3.pt")
results = model("assets/images/birds.jpg", prompts="bird")

results.save(
    "outputs/birds_masks.png",
    show_boxes=False,
    show_masks=True,
    alpha=0.5,
)
results.save(
    "outputs/birds_boxes.png",
    show_boxes=True,
    show_masks=False,
    show_conf=True,
)
```

Use `results.show()` to view the annotated image on your computer. `results.plot()` returns an annotated PIL image.

### 6. Use PIL or NumPy images

NumPy images must be RGB with `uint8` values and shape `(H, W, 3)`.

```python
import numpy as np
from PIL import Image
from sam3 import SAM3

model = SAM3("sam3.pt")
image = Image.open("assets/images/dogs.jpg").convert("RGB")

pil_results = model(image, prompts="dog")
array_results = model(np.asarray(image), prompts="dog")

print(len(pil_results), len(array_results))
```

### 7. Run inference on a folder

Load the model once and use it for every image.

```python
from pathlib import Path
from sam3 import SAM3

model = SAM3("sam3.pt")
output_dir = Path("outputs/batch")

for path in sorted(Path("assets/images").glob("*.jpg")):
    results = model(path, prompts="car", conf=0.5)
    results.save(output_dir / path.name)
    print(path.name, len(results))
```

### 8. Export YOLO detection labels

This exports normalized bounding boxes, not segmentation polygons.

```python
from pathlib import Path
from sam3 import SAM3

model = SAM3("sam3.pt")
prompts = ["dog", "cat"]

for path in sorted(Path("assets/images").glob("*.jpg")):
    results = model(path, prompts=prompts, conf=0.5)
    results.save_yolo(Path("outputs/labels") / f"{path.stem}.txt")
```

The prompt order sets the class IDs: `dog=0`, `cat=1`. Empty detections produce empty label files. Review the labels before training.

### 9. Native video tracking

Install the video dependencies and use a CUDA-enabled PyTorch installation:

```bash
python -m pip install -e ".[video]"
```

Load the native video model, apply a text prompt once, and propagate masks across the whole video.

```python
from sam3 import SAM3Video

model = SAM3Video("sam3.pt")

for result in model.track("input.mp4", prompts="person"):
    print(result.frame_index)
    print(result.track_ids)
    print(result.boxes)
    print(result.masks.shape)
    print(result.scores)
```

Each result contains pixel XYXY boxes, boolean masks of shape (N, H, W), initial detection confidence scores and native tracking IDs. IDs persist across frames within the same session, but may change if tracking is lost.

Save an annotated video with masks, bounding boxes and track IDs:

```python
from sam3 import SAM3Video

model = SAM3Video("sam3.pt")
model.save_video("input.mp4", prompts="person", filename="output.mp4")
```

The native tracker uses temporal memory, not independent image predictions. Use one text prompt per session; adding another semantic prompt resets native tracking state. Video tracking uses one NVIDIA CUDA GPU and may require substantial GPU memory for long videos. MP4 output preserves frame size and FPS, but not audio. Exhaust the result iterator or call its close() method before starting another video.

The image-only SAM3 API remains unchanged.

### 10. Use a box prompt (advanced)

The low-level processor accepts normalized box coordinates: center x, center y, width, height.

```python
from PIL import Image
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

network = build_sam3_image_model(
    checkpoint_path="sam3.pt",
    device="cpu",
)
processor = Sam3Processor(network)

image = Image.open("assets/images/dogs.jpg").convert("RGB")
state = processor.set_image(image)
predictions = processor.add_geometric_prompt(
    box=[0.5, 0.5, 0.3, 0.3],
    label=True,
    state=state,
)
print(predictions.keys())
```

`label=True` is a positive box; `label=False` is a negative one. The high-level `SAM3.predict()` API supports text prompts only.

## Faster image inference

The default input size is 1008 and the default precision is FP32. Try smaller input sizes for faster inference on CPU or GPU:

```python
from sam3 import SAM3

model = SAM3("sam3.pt", device="cpu", imgsz=672)
results = model("assets/images/dogs.jpg", prompts="dog")
results.save("output.jpg")
```

For a CUDA GPU supporting bfloat16, combine the smaller input size with mixed precision in the visual backbone:

```python
from sam3 import SAM3

model = SAM3("sam3.pt", device="cuda", imgsz=672, backbone_precision="bf16")
results = model("assets/images/dogs.jpg", prompts="dog")
results.save("output.jpg")
```

Use 336, 672 or 1008 for `imgsz`. The experimental `backbone_precision` options are `fp32`, `bf16` (CPU or compatible CUDA), and `fp16` (CUDA only). Smaller images and lower precision may change detections, especially small objects. BF16 on CPU may be slower without hardware acceleration. Output boxes and masks still use the original image dimensions.

Benchmark the same image and prompt with warmed-up models, excluding model loading:

```bash
python benchmarks/image_inference.py --device cpu --preset 1008:fp32 --preset 672:fp32 --preset 336:fp32
python benchmarks/image_inference.py --device cuda --preset 1008:fp32 --preset 672:bf16
```

Use `--source` and `--prompt` to try your own images, or `--threads` to compare CPU thread counts. The benchmark reports median latency, relative speed and detection count. Compare the predictions visually before selecting a faster preset.

## Common options

- `SAM3("sam3.pt", device="cpu")` uses CPU. Use `device="cuda"` for a supported NVIDIA GPU.
- `SAM3()` downloads default weights after Hugging Face access and authentication.
- `model.predict(source, prompts, conf=0.5)` accepts a path, PIL image, or RGB NumPy array.
- `results.boxes`, `results.masks`, `results.scores`, `results.class_ids`, and `results.labels` hold predictions.
- `results.save(path)` saves an annotated image. `results.save_yolo(path)` saves YOLO detection labels.

## Tests

```bash
python -m pip install -e ".[dev]"
python -m pip install psutil scipy "opencv-python-headless<4.12"
python -m pytest -ra
```

[Inference CI](.github/workflows/inference-ci.yml) runs CPU checks. Its real-checkpoint tests require an `HF_TOKEN` secret with approved SAM3 access. SAM3.1, CUDA, and native video tracking are not covered by that checkpoint test.

## License

Licensed under the [SAM License](LICENSE). For training and other workflows, see the [official SAM3 repository](https://github.com/facebookresearch/sam3).
