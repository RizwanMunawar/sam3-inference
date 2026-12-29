# SAM3 Inference

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4B2B?logo=pytorch&logoColor=white)
[![Inference CI](https://github.com/RizwanMunawar/sam3-inference/actions/workflows/inference-ci.yml/badge.svg)](https://github.com/RizwanMunawar/sam3-inference/actions/workflows/inference-ci.yml)
[![Package CI](https://github.com/RizwanMunawar/sam3-inference/actions/workflows/package-ci.yml/badge.svg)](https://github.com/RizwanMunawar/sam3-inference/actions/workflows/package-ci.yml)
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

After the first official PyPI release, install with:

```bash
python -m pip install sam3-inference
```

Until that release is published, install directly from GitHub (no repository checkout needed):

```bash
python -m pip install "sam3-inference @ git+https://github.com/RizwanMunawar/sam3-inference.git"
```

The distribution and CLI are named `sam3-inference`. The Python import namespace is `sam3`: use `from sam3 import SAM3`. Use a dedicated virtual environment: the bundled `sam3` namespace is not meant to be installed alongside the upstream SAM 3 package.

For local development:

```bash
git clone https://github.com/RizwanMunawar/sam3-inference.git
cd sam3-inference
python -m pip install -e ".[dev]"
```

Request access to [SAM 3 weights on Hugging Face](https://huggingface.co/facebook/sam3) and download `sam3.pt` to a location of your choice. Alternatively, authenticate with Hugging Face and use `SAM3()` to download the default checkpoint.

## Command line

Once installed, the CLI works from any directory.

```bash
sam3-inference --version
sam3-inference --help

# Segmentation
sam3-inference predict image.jpg --model sam3.pt --prompt person --output person.png

# Detection only, with YOLO labels and structured JSON
sam3-inference predict image.jpg --model sam3.pt --prompt car --prompt truck \
    --device cpu --detect-only --yolo labels.txt --json detections.json

# Export full binary masks for programmatic use
sam3-inference predict image.jpg --model sam3.pt --prompt dog --mask-output masks.npz
```

Use `python -m sam3` if the console script is not on your PATH. The default output is `outputs/<image-stem>-sam3.png`; raw mask export stores a boolean `masks` array in an NPZ file. Run `sam3-inference predict --help` for all flags. If the checkpoint is omitted, the model uses Hugging Face authentication and its standard cache.

## Image inference

```python
from sam3 import SAM3

model = SAM3("sam3.pt")
results = model.predict("image.jpg", prompts="dog", conf=0.5)

print(results.boxes, results.masks, results.scores, results.labels)
results.save("outputs/image.jpg", alpha=0.35, line_width=2, font_size=16)
```

The image can be a path, PIL image, or RGB uint8 NumPy array. Boxes are pixel XYXY; masks are boolean tensors of shape `(N, H, W)`.

Customize overlays using `show_boxes`, `show_masks`, `show_labels`, `show_conf`, `alpha`, `line_width`, and `font_size`. Use `results.plot()` for an annotated PIL image.

### Interactive prompts without re-encoding

For interactive labeling tools, search interfaces, or repeated queries on the same image, prepare it once:

```python
with model.prepare("assets/images/zoo.jpg") as session:
    zebras = session.predict("zebra")
    giraffes = session.predict("giraffe", conf=0.4)
    boxes = session.predict(["zebra", "giraffe"], return_masks=False)
```

The session reuses the visual backbone features, not predictions. Each call runs the same grounding and mask decoder as `predict()`, at the original resolution and precision. The first preparation still pays the full image-backbone cost; subsequent calls avoid it. For a known list of prompts, a single `predict(..., prompts=[...])` already reuses image features.

Close the session (or use `with`) to release its feature tensors. Sessions retain device memory and are only valid while the model weights, device and precision stay unchanged. Calls on a shared model are sequential, not thread-safe.

Compare repeated queries and verify prediction parity on your CPU or GPU:

```bash
python benchmarks/image_session.py --device cpu --prompt dog --prompt "white dog"
```

## Batch inference

Run several images through the visual backbone and text-conditioned grounding heads together. Each image gets its own `Results` with masks at the original image dimensions, confidence scores and prompt-order class IDs.

```python
images = ["image1.jpg", "image2.jpg", "image3.jpg"]
results = model.predict_batch(images, prompts=["person", "car"], batch_size=2)

for result in results:
    print(result.labels, result.boxes)
```

For large datasets, pass an iterable and stream the results instead of retaining all output masks:

```python
from pathlib import Path

paths = Path("images").glob("*.jpg")
for index, result in enumerate(model.predict_batch(paths, "person", batch_size=2, stream=True)):
    result.save_yolo(f"outputs/{index}.txt")
```

- Full-resolution masks and the model's configured precision/resolution are unchanged. Batched kernels can introduce small numerical differences, particularly near confidence and mask thresholds.
- Set `return_masks=False` for batched detection only. Query pruning is not used in the batched path.
- Batching improves throughput rather than single-image latency. Start with batch size 2 and tune for available CPU/GPU memory; larger batches are not always faster. Set `batch_size=1` for exact single-image execution.
- Benchmark throughput and output parity on your own data; the speedup depends on hardware and workload.

```bash
python benchmarks/batch_inference.py --device cuda --source images/*.jpg --batch-size 1 2 4
python benchmarks/batch_inference.py --device cpu --batch-size 1 2 --threads 4
```

## Detection and auto-annotation

Reuse the loaded model and skip segmentation when only boxes are needed:

```python
results = model.predict(
    "zoo.jpg",
    prompts=["zebra", "giraffe"],
    return_masks=False,
)
results.save("outputs/zoo.jpg")
results.save_yolo("outputs/zoo.txt")
```

In detection-only mode, `results.masks` is `None`. YOLO export writes normalized detection boxes, not segmentation polygons. Class IDs follow prompt order; review labels before training.

### COCO detection and segmentation export

Export lossless instance masks as compressed COCO RLE (including holes and disconnected regions), or export boxes only. Prediction JSON contains confidence scores and is suitable for evaluation with pycocotools.

```python
results = model.predict("assets/images/zoo.jpg", prompts=["zebra", "giraffe"])
categories = {"zebra": 1, "giraffe": 2}
results.save_coco("outputs/predictions.json", image_id=1, categories=categories)
# Use task="detect" for detection-only predictions.
```

For multiple images, build a COCO auto-annotation dataset with consistent category IDs, unique image IDs, segmentation masks, bounding boxes and areas:

```python
from sam3.coco import CocoDataset

dataset = CocoDataset(categories, task="segment")
dataset.add(results, "zoo.jpg", image_id=1)
dataset.save("outputs/annotations.json")
```

Pass the same category mapping across images, even if prompt order changes. Negative images with zero detections are retained. Segmentation prediction rows omit detector boxes so COCO evaluation calculates mask-derived area and bounding boxes. Review pseudo-labels before training; source images are not copied.

## Native video tracking

Install video dependencies on a CUDA-enabled system:

```bash
python -m pip install "sam3-inference[video] @ git+https://github.com/RizwanMunawar/sam3-inference.git"
```

```python
from sam3 import SAM3Video

tracker = SAM3Video("sam3.pt")
tracker.save_video("input.mp4", prompts="person", filename="outputs/tracked.mp4")
```

Or use the CLI:

```bash
sam3-inference track input.mp4 --model sam3.pt --prompt person --output tracked.mp4
```

Use `tracker.track()` for per-frame masks, boxes, scores, and native IDs. Native temporal tracking uses one text prompt per session and one CUDA GPU. Exhaust or close the iterator before another video. Annotated MP4 output has no audio.

## Speed and memory

| Option | Effect |
| --- | --- |
| `return_masks=False` | Skip mask decoding and upsampling entirely. |
| `prune_masks=True` | Decode only queries above the confidence threshold. Opt-in; mask boundaries can differ slightly due to numerical rounding. |
| `imgsz=672` or `336` | Reduce visual-backbone computation compared with the default 1008. |
| `backbone_precision="bf16"` | Mixed-precision vision backbone on CPU or compatible CUDA; `"fp16"` is CUDA only. |

Full-resolution inference retains the original model weights, 1008-pixel input and FP32 configuration. The feature pyramid skips levels that the grounding backbone discards. Reusing unpadded attention windows between global attention layers is experimental and disabled by default after mixed CPU timing results. Decoder attention no longer materializes unused attention weights during eval. These operations can change floating-point rounding, but do not remove any image tokens, learned layers or accepted detections intentionally.

On CPU, tune PyTorch threads before loading the model rather than assuming all available logical cores are fastest. For example, compare 2, 4 and 8 threads with the same input and checkpoint. The package does not silently change global PyTorch thread settings.

```python
import torch
from sam3 import SAM3

torch.set_num_threads(4)  # process-wide; tune for your CPU
model = SAM3("sam3.pt", device="cpu")
result = model.predict("assets/images/dogs.jpg", "dog")
```

Full masks remain the default. Smaller inputs and reduced precision may change detections; benchmark on your data and hardware. Mixed precision is not always faster on CPU.

```python
# Optional faster segmentation on a compatible NVIDIA GPU
from sam3 import SAM3

model = SAM3("sam3.pt", device="cuda", imgsz=672, backbone_precision="bf16")
results = model.predict("assets/images/dogs.jpg", prompts="dog", prune_masks=True)
```

Benchmark full masks, pruned masks, and detections without including model loading or drawing:

```bash
python benchmarks/image_inference.py --device cpu --task all --preset 1008:fp32 --preset 672:fp32
python benchmarks/image_inference.py --device cuda --task all --preset 672:bf16
python benchmarks/render_masks.py
```

### Measure speed and accuracy parity

Compare the same checkpoint with a separate checkout of upstream SAM3 (or a previous version of this repository). Both run in separate processes at full resolution with no rendering or text cache. The benchmark reports model loading, cold inference, warm vision and grounding time, detection counts, box/score agreement and per-instance mask IoU; it fails on a parity regression.

```bash
python benchmarks/compare_checkpoint.py --reference-root ../sam3 \
  --weights sam3.pt --device cpu --threads 4 \
  --source assets/images/dogs.jpg assets/images/apples.jpg --prompt dog apple
python benchmarks/profile_vision.py --device cpu --threads 4
# Full-sized randomly initialized vision architecture (slow CPU run)
python benchmarks/profile_vision.py --device cpu --threads 4 --full
```

Use `--reference-python /path/to/venv/bin/python` if upstream needs a separate environment, and `--device cuda` for GPU profiling. Some upstream revisions have CUDA-only paths or different dependencies.

### Full-resolution performance notes

#### What changed

- Experimental (off by default): retain unpadded 24×24 visual token windows across adjacent local attention blocks in eval/no-grad mode. The global-attention blocks still see the full grid; training and padded shapes use the original code.
- Keep all neck parameters for checkpoint compatibility, but avoid computing the lowest-resolution features immediately removed by the visual-language backbone.
- Use scaled-dot-product attention in the decoder when attention weights are not returned to a caller in eval mode. Avoid an unnecessary presence score clone and redundant image conversion/normalization allocation.
- Eager image construction no longer precomputes positional grids for unrelated strides. Compile-mode initialization retains its original precomputation.
- Remove the fallback for a timm version older than the package's minimum supported version and a dead stage counter. No declared dependency was safely removable: core dependencies and optional visualization/video extras still have import sites. Keep the native video tracker and public exports.

These are full-size, full-precision algorithmic and allocation optimizations, not quantization or pruning. Different kernel layouts and fused attention may change floating-point rounding.

#### Local CPU measurement

PyTorch 2.7.0+cpu, four intra-op threads, 1008×1008 input, randomly initialized 8-block visual network with 128 channels (SAM3 uses 32 blocks and 1024 channels). This isolates the window/FPN changes, not checkpoint inference or model accuracy.

| Metric | Previous operator path | Optimized operator path |
|---|---:|---:|
| Median of 3 warm runs | 0.576 s | 0.540 s |
| Relative speed | 1.00× | 1.07× |
| Maximum absolute feature difference | — | 6.26e-7 |

CPU profile of the optimized path: attention 46.3%, linear GEMM 28.1%, oneDNN convolution 8.4%, tensor copies 7.2% of self CPU time. The actual speed depends on hardware and model workload; this small experiment does not establish a multi-fold end-to-end speedup.

A follow-up full-size random-weight visual encoder experiment (32 blocks, 1024 channels, four CPU threads) recorded one original and one optimized pass: 58.15 s vs 63.10 s (0.92×), with a maximum final feature difference of 0.0. These single-pass timings are order-sensitive and do not establish a regression or speedup conclusively. Since the full-size test did not demonstrate acceleration, window reuse remains disabled by default; the profiler can enable it explicitly. FPN skipping and the decoder/allocation improvements remain active. Use `--full` in the profiler to repeat a full-size experiment.

#### Runtime feasibility

A small 64-channel rotary-attention module was tested with the installed PyTorch 2.7 exporter, ONNX Runtime 1.32 and OpenVINO 2026.5.1. ONNX opset 18 export failed on the complex `aten::view_as_complex` operation; OpenVINO direct conversion and CPU FP32 execution passed output tolerance (atol 1e-5, rtol 1e-4). This is not an export of the complete model, and neither backend is enabled by default. A production implementation requires whole-backbone conversion, memory/performance measurements and real checkpoint output parity.

#### Checkpoint validation

The local environment has no CUDA device or authorized SAM3 checkpoint. The real CPU checkpoint CI job now compares the PR with its base revision using the existing authorized checkpoint secret. The benchmark requires identical detection counts, close boxes/scores, and at least 0.995 mask IoU per matching query. Compare against upstream in a separate environment using `benchmarks/compare_checkpoint.py`. Until these measurements are available, no claim of actual SAM3 detection accuracy parity or multi-fold speedup is made. Native video and CUDA tests require a CUDA environment.

## License

[SAM License](LICENSE). The original SAM 3 model is developed by [Meta AI](https://github.com/facebookresearch/sam3).
