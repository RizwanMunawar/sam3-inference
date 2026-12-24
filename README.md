# SAM3 Inference

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4B2B?logo=pytorch&logoColor=white)
[![Inference CI](https://github.com/RizwanMunawar/sam3-inference/actions/workflows/inference-ci.yml/badge.svg)](https://github.com/RizwanMunawar/sam3-inference/actions/workflows/inference-ci.yml)
[![Hugging Face weights](https://img.shields.io/badge/Hugging%20Face-SAM3-yellow?logo=huggingface)](https://huggingface.co/facebook/sam3)
[![GitHub stars](https://img.shields.io/github/stars/RizwanMunawar/sam3-inference)](https://github.com/RizwanMunawar/sam3-inference/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/RizwanMunawar/sam3-inference)](https://github.com/RizwanMunawar/sam3-inference/forks)
[![License](https://img.shields.io/badge/License-SAM-blue)](LICENSE)
![README views](https://komarev.com/ghpvc/?username=RizwanMunawar-sam3-inference&label=README%20views&color=blue)

Detect, segment, track, and annotate objects with text prompts using Meta's [SAM 3](https://github.com/facebookresearch/sam3). No custom training required.

https://github.com/user-attachments/assets/47fa9fa6-487e-4965-b628-ba9168c7bbdd

## Installation

Use Python 3.11 or 3.12. Choose the PyTorch installation for your device.

**CPU:**

```bash
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cpu
```

**NVIDIA GPU (CUDA 12.6):**

```bash
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
```

For other configurations, see the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

```bash
git clone https://github.com/RizwanMunawar/sam3-inference.git
cd sam3-inference
python -m pip install -e .
```

Request access to [SAM 3 weights on Hugging Face](https://huggingface.co/facebook/sam3) and download `sam3.pt` to the repository directory. Alternatively, authenticate with Hugging Face and use `SAM3()` to download the default checkpoint.

## Image inference and auto-annotation

```python
from sam3 import SAM3

model = SAM3("sam3.pt")
results = model.predict("assets/images/dogs.jpg", prompts="dog")

print(len(results))  # Number of detections
results.save("outputs/dogs.jpg")
```

Detect multiple classes and export YOLO labels:

```python
results = model.predict(
    "assets/images/zoo.jpg", prompts=["zebra", "giraffe"], conf=0.5
)

print(results.boxes, results.masks, results.scores, results.labels)
results.save("outputs/zoo.jpg")
results.save_yolo("outputs/zoo.txt")
```

- Images can be file paths, PIL images, or RGB uint8 NumPy arrays.
- Boxes use pixel XYXY coordinates; masks are boolean tensors of shape `(N, H, W)`.
- YOLO export writes normalized detection boxes, not segmentation polygons. Class IDs follow prompt order; review annotations before training.

## Native video tracking

Install the optional video dependencies on a CUDA-enabled system:

```bash
python -m pip install -e ".[video]"
```

```python
from sam3 import SAM3Video

model = SAM3Video("sam3.pt")
model.save_video("input.mp4", prompts="person", filename="outputs/tracked.mp4")
```

Use `model.track("input.mp4", prompts="person")` to iterate over frame results, including masks, boxes, scores and native track IDs. Tracking uses temporal memory, supports one text prompt per session and requires a single CUDA GPU. Finish or close the iterator before starting another video. Exported MP4 files do not include audio.

## Faster image inference

```python
from sam3 import SAM3

model = SAM3("sam3.pt", device="cpu", imgsz=672)
# For a compatible NVIDIA GPU:
# model = SAM3("sam3.pt", device="cuda", imgsz=672, backbone_precision="bf16")
```

Supported image sizes are 336, 672 and 1008 (default). Smaller inputs or lower precision may change detections. Benchmark your own images with [benchmarks/image_inference.py](benchmarks/image_inference.py).

## License

[SAM License](LICENSE). The original SAM 3 model is developed by [Meta AI](https://github.com/facebookresearch/sam3).
