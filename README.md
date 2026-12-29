# SAM3 Inference

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4B2B?logo=pytorch&logoColor=white)
[![Inference CI](https://github.com/RizwanMunawar/sam3-inference/actions/workflows/inference-ci.yml/badge.svg)](https://github.com/RizwanMunawar/sam3-inference/actions/workflows/inference-ci.yml)
[![Hugging Face weights](https://img.shields.io/badge/Hugging%20Face-SAM3-yellow?logo=huggingface)](https://huggingface.co/facebook/sam3)
[![GitHub stars](https://img.shields.io/github/stars/RizwanMunawar/sam3-inference)](https://github.com/RizwanMunawar/sam3-inference/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/RizwanMunawar/sam3-inference)](https://github.com/RizwanMunawar/sam3-inference/forks)
[![License](https://img.shields.io/badge/License-SAM-blue)](LICENSE)
![README views](https://komarev.com/ghpvc/?username=RizwanMunawar-sam3-inference&label=README%20views&color=blue)

Speed-focused [SAM 3](https://github.com/facebookresearch/sam3) inference for text-prompted detection, segmentation, auto-annotation, and native video tracking. Original SAM 3 weights, 1008-pixel inputs, and FP32 precision are preserved by default.

https://github.com/user-attachments/assets/47fa9fa6-487e-4965-b628-ba9168c7bbdd

## CPU inference speed

[![CPU inference comparison](https://github.com/RizwanMunawar/sam3-inference/actions/workflows/cpu-inference.yml/badge.svg)](https://github.com/RizwanMunawar/sam3-inference/actions/workflows/cpu-inference.yml)

<!-- cpu-inference-results:start -->
| Image | Prompt | Original SAM 3 (ms) | This Repo (ms) | Speedup | Output agreement |
| --- | --- | ---: | ---: | ---: | --- |
| Pending first comparison | — | — | — | — | — |
<!-- cpu-inference-results:end -->

## Installation

Python 3.11 or 3.12 is required. Install PyTorch for your device ([installation guide](https://pytorch.org/get-started/locally/)), then install SAM3 Inference:

```bash
# CPU (for NVIDIA GPUs, install the CUDA build instead)
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cpu
pip install "sam3-inference @ git+https://github.com/RizwanMunawar/sam3-inference.git"
```

Request access to the [SAM 3 checkpoint](https://huggingface.co/facebook/sam3), then download `sam3.pt` or authenticate with Hugging Face to let `SAM3()` download it automatically. Use a separate Python environment from upstream SAM 3 because both packages use the `sam3` namespace.

## Image inference

```python
from sam3 import SAM3

model = SAM3("sam3.pt")  # Automatically selects CUDA or CPU
results = model.predict("image.jpg", prompts="dog", conf=0.5)
results.save("outputs/image.jpg")

print(results.boxes, results.masks, results.scores, results.labels)
```

Pass a path, PIL image, or RGB NumPy array. Boxes use pixel XYXY coordinates; masks are boolean tensors at the original image size. Pass `device="cpu"` or `device="cuda"` to select a device explicitly.

### Detection and auto-annotation

```python
results = model.predict("image.jpg", prompts=["car", "truck"], return_masks=False)
results.save_yolo("outputs/labels.txt")
results.save("outputs/detections.jpg")

# COCO instance segmentation annotations
results = model.predict("image.jpg", prompts=["car", "truck"])
results.save_coco("outputs/predictions.json", image_id=1, categories={"car": 1, "truck": 2})
```

Use `return_masks=False` for faster box-only detection. YOLO export writes normalized detection boxes. COCO export supports full instance masks.

### Repeated prompts and batch inference

```python
with model.prepare("image.jpg") as session:
    dogs = session.predict("dog")
    cats = session.predict("cat")

results = model.predict_batch(["image1.jpg", "image2.jpg"], prompts="person", batch_size=2)
```

Image sessions reuse visual features across prompts. Batch inference improves throughput when hardware and memory permit. For large datasets use `stream=True`; for exact single-image execution use `batch_size=1`.

## Native video tracking

Install the video extra on a CUDA-enabled system.

```bash
pip install "sam3-inference[video] @ git+https://github.com/RizwanMunawar/sam3-inference.git"
```

```python
from sam3 import SAM3Video

tracker = SAM3Video("sam3.pt")
tracker.save_video("input.mp4", prompts="person", filename="outputs/tracked.mp4")
```

Native temporal tracking preserves object IDs across frames. Use `tracker.track()` for per-frame results. Video tracking requires one CUDA GPU and one text prompt per session; exported videos have no audio.

## CLI

```bash
sam3-inference predict image.jpg --model sam3.pt --prompt dog --output result.png
sam3-inference track input.mp4 --model sam3.pt --prompt person --output tracked.mp4
sam3-inference --help
```

## Performance options

| Option | Usage |
| --- | --- |
| `return_masks=False` | Skip mask computation for detection. |
| `model.prepare(image)` | Reuse image features for multiple prompts. |
| `predict_batch(..., batch_size=2)` | Process multiple images together. |
| `prune_masks=True` | Decode only accepted queries. |
| `imgsz=672` or `336` | Reduce input resolution. |
| `backbone_precision="bf16"` or `"fp16"` | Enable mixed-precision backbone inference (FP16 requires CUDA). |

Full-resolution FP32 segmentation is the default. Supported CPUs cache oneDNN-packed MLP and attention projection weights. Set `cpu_packed_mlp=False, cpu_packed_attention=False` to reduce memory usage. CUDA inference reuses unpadded attention windows and rotates query/key features together. Reduced resolution, mixed precision, and opt-in mask pruning may affect outputs; validate on your data.

### OpenVINO CPU (experimental)

```bash
pip install "sam3-inference[openvino] @ git+https://github.com/RizwanMunawar/sam3-inference.git"
```

```python
model = SAM3("sam3.pt", device="cpu", backbone_backend="openvino")
results = model.predict("image.jpg", prompts="dog")
```

OpenVINO compiles the FP32 visual backbone for a single image at the configured resolution. The first prediction includes compilation and feature parity validation; larger batches use PyTorch. The experimental backend requires additional memory. Its real-checkpoint output agreement and timing are reported separately in PR and manual CPU comparison runs.

For CUDA, `SAM3("sam3.pt", device="cuda", compile=True)` enables PyTorch compilation; measure after warmup.

## License

[SAM License](LICENSE). Original SAM 3 model by [Meta AI](https://github.com/facebookresearch/sam3).
