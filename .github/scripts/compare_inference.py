"""Compare fresh-image SAM3 inference on CPU or CUDA, with shared FP32 checkpoint."""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

cases = [("dogs.jpg", "dog"), ("apples.jpg", "apple"), ("car.jpg", "car")]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--upstream", type=Path, required=True)
parser.add_argument("--optimized", type=Path, required=True)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
parser.add_argument("--threads", type=int, default=4)
parser.add_argument("--output", type=Path, default=Path("inference-results.json"))
parser.add_argument("--packed", action="store_true", help="Also measure the unpacked CPU fallback (CPU only)")
args = parser.parse_args()
if args.device == "cuda" and not torch.cuda.is_available():
    parser.error("CUDA device unavailable")
if args.packed and args.device != "cpu":
    parser.error("--packed is CPU only")
if args.threads < 1:
    parser.error("--threads must be positive")
checkpoint = args.checkpoint.resolve(strict=True)
workspace = args.optimized.resolve(strict=True)

# Isolate the two implementations, which share the "sam3" import name.
# Each worker loads its model once. Time fresh image encoding, prompting,
# and full-mask postprocessing, excluding model loading, disk IO and drawing.
worker = """
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

root, variant, checkpoint, images, output, device, threads = sys.argv[1:]
sys.path.insert(0, root)
import sam3
assert Path(sam3.__file__).resolve().is_relative_to(Path(root).resolve())
torch.set_num_threads(int(threads))
torch.set_num_interop_threads(1)
torch.manual_seed(0)
def synchronize():
    if device == "cuda":
        torch.cuda.synchronize()
def strict_fp32():
    # Upstream enables TF32 at import; both variants must use true FP32.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

if variant == "original":
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    model = build_sam3_image_model(
        checkpoint_path=checkpoint, device=device, load_from_HF=False
    )
    processor = Sam3Processor(model, resolution=1008, device=device, confidence_threshold=0.3)

    def predict(image, prompt):
        state = processor.set_text_prompt(prompt, processor.set_image(image))
        # Match SAM3's public CPU result contract on both devices.
        return state["boxes"].cpu(), state["scores"].cpu(), state["masks"].squeeze(1).cpu()
else:
    from sam3 import SAM3
    # Disable text caching to compare identical fresh-prompt workloads.
    model = SAM3(checkpoint, device=device, imgsz=1008, backbone_precision="fp32",
        text_cache_size=0, cpu_packed_mlp=variant != "unpacked",
        cpu_packed_attention=variant != "unpacked")
    processor = model.processor

    def predict(image, prompt):
        result = model.predict(image, prompts=prompt, conf=0.3)
        return result.boxes, result.scores, result.masks

strict_fp32()
network = model if variant == "original" else model.processor.model
assert all(p.dtype == torch.float32 for p in network.parameters() if p.is_floating_point())
# Time complete public calls independently of stage probes. Stage probes use
# one extra prediction so CUDA synchronization cannot distort the main median.
stages = {}
def instrument(obj, name, label):
    original = getattr(obj, name)
    def timed(*args, **kwargs):
        synchronize()
        start = time.perf_counter()
        output = original(*args, **kwargs)
        synchronize()
        stages[label] = (time.perf_counter() - start) * 1000
        return output
    setattr(obj, name, timed)
    return original

with torch.inference_mode():
    for filename, prompt in [("dogs.jpg", "dog"), ("apples.jpg", "apple"), ("car.jpg", "car")]:
        with Image.open(Path(images) / filename) as source:
            image = source.convert("RGB")
        # One untimed warmup followed by three independent timed predictions.
        warmup = predict(image, prompt)
        del warmup
        timings = []
        for _ in range(3):
            synchronize()
            start = time.perf_counter()
            boxes, scores, masks = predict(image, prompt)
            synchronize()
            timings.append((time.perf_counter() - start) * 1000)
        print(variant, filename, timings, flush=True)
        stages.clear()
        hooks = [(processor, "set_image", "image"), (processor, "set_text_prompt", "prompt_and_masks")]
        original_methods = [(obj, name, instrument(obj, name, label)) for obj, name, label in hooks]
        try:
            profiled = predict(image, prompt)
            del profiled
        finally:
            for obj, name, original in original_methods:
                setattr(obj, name, original)
        print(variant, filename, "stage timings (ms)", stages, flush=True)
        assert boxes.shape == (len(scores), 4)
        assert masks.shape == (len(scores), image.height, image.width)
        assert masks.dtype == torch.bool
        assert torch.isfinite(boxes).all() and torch.isfinite(scores).all()
        order = scores.argsort(descending=True, stable=True)
        np.savez_compressed(Path(output) / f"{filename}.npz",
            boxes=boxes[order].cpu().numpy(),
            scores=scores[order].cpu().numpy(),
            masks=masks[order].cpu().numpy(),
            timings=timings, image_ms=stages["image"], prompt_ms=stages["prompt_and_masks"])
        del boxes, scores, masks
    if variant != "original":
        blocks = model.processor.model.backbone.vision_backbone.trunk.blocks
        packed = sum(bool(block.mlp._packed_weights) for block in blocks)
        projections = sum(int(block.attn.qkv._packed is not None) + int(block.attn.proj._packed is not None)
                          for block in blocks)
        print(f"FP32 oneDNN packed MLP layers: {packed}/{len(blocks)}; projections: {projections}/{2*len(blocks)}", flush=True)
"""

rows = []
with tempfile.TemporaryDirectory() as temp:
    temp = Path(temp)
    variants = [("original", args.upstream.resolve(strict=True)), ("optimized", workspace)]
    if args.packed:
        variants.append(("unpacked", workspace))
    for variant, root in variants:
        output = temp / variant
        output.mkdir()
        subprocess.run([sys.executable, "-c", worker, str(root), variant,
            str(checkpoint), str(workspace / "assets/images"), str(output), args.device, str(args.threads)], check=True)

    for filename, prompt in cases:
        with np.load(temp / "original" / f"{filename}.npz") as original, np.load(
            temp / "optimized" / f"{filename}.npz"
        ) as optimized:
            old_ms = statistics.median(original["timings"])
            new_ms = statistics.median(optimized["timings"])
            a, b = original["masks"], optimized["masks"]
            matched = len(a) == len(b) and len(a) > 0
            min_iou = None
            agrees = False
            if matched:
                intersection = np.count_nonzero(a & b, axis=(1, 2))
                union = np.count_nonzero(a | b, axis=(1, 2))
                min_iou = float(np.min(np.divide(intersection, union,
                    out=np.zeros(len(a), dtype=float), where=union > 0)))
                agrees = (min_iou >= 0.995 and
                    np.allclose(original["boxes"], optimized["boxes"], rtol=0, atol=0.1) and
                    np.allclose(original["scores"], optimized["scores"], rtol=0, atol=0.001))
            rows.append(dict(image=filename, prompt=prompt, original_ms=old_ms,
                optimized_ms=new_ms, original_count=len(a), optimized_count=len(b),
                min_iou=min_iou, agrees=bool(agrees), speedup=old_ms/new_ms,
                target_met=bool(old_ms/new_ms >= 2.0),
                original_image_ms=float(original["image_ms"]),
                optimized_image_ms=float(optimized["image_ms"]),
                original_prompt_ms=float(original["prompt_ms"]),
                optimized_prompt_ms=float(optimized["prompt_ms"])))
            if args.packed:
                with np.load(temp / "unpacked" / f"{filename}.npz") as packed:
                    rows[-1]["unpacked_ms"] = statistics.median(packed["timings"])
                    rows[-1]["unpacked_agrees"] = bool(
                        np.array_equal(original["masks"], packed["masks"]) and
                        original["boxes"].shape == packed["boxes"].shape and
                        np.allclose(original["boxes"], packed["boxes"], rtol=0, atol=0.1) and
                        np.allclose(original["scores"], packed["scores"], rtol=0, atol=0.001))

import platform
cpuinfo = Path("/proc/cpuinfo")
cpu = next((line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines()
            if line.startswith("model name")), platform.processor()) if cpuinfo.exists() else platform.processor()
with checkpoint.open("rb") as stream:
    checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
report = dict(rows=rows, cpu=cpu, torch=str(torch.__version__),
    backend="pytorch", device=args.device, threads=args.threads,
    gpu=torch.cuda.get_device_name(0) if args.device == "cuda" else None,
    checkpoint_sha256=checkpoint_hash, baseline=subprocess.check_output(["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True).strip(),
    revision=os.environ.get("GITHUB_SHA") or subprocess.check_output(["git", "-C", str(workspace), "rev-parse", "HEAD"], text=True).strip(), date=datetime.now(timezone.utc).date().isoformat())
def json_native(value):
    """Normalize NumPy scalar results from benchmark computations."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__}")

args.output.write_text(json.dumps(report, indent=2, allow_nan=False, default=json_native) + "\n")
print(json.dumps(report, indent=2, default=json_native))

# Show the same comparison in the PR check without committing to its
# branch or pushing unmerged PR measurements to the public README.
lines = [
    f"## {args.device.upper()} inference comparison ({report['backend']})",
    "",
    "| Image | Prompt | Original SAM 3 (ms) | This Repo (ms) | Speedup | Output agreement |",
    "| --- | --- | ---: | ---: | ---: | --- |",
]
for row in rows:
    old, new = row["original_ms"], row["optimized_ms"]
    agreement = f"{row['original_count']}/{row['optimized_count']} objects"
    if row["min_iou"] is not None:
        agreement += f", min IoU {row['min_iou']:.4f}"
    agreement += " (match)" if row["agrees"] else " (check)"
    lines.append(f"| {row['image']} | {row['prompt']} | {old:,.1f} | {new:,.1f} | {old/new:.2f}× | {agreement} |")
lines += ["", f"Device: {report['gpu'] or cpu} · {args.threads} threads · PyTorch {torch.__version__}.",
    "FP32, 1008 px, confidence 0.3, text cache disabled; median of 3 after 1 warmup.",
    f"Compared revision: `{report['revision']}`; upstream: `{report['baseline']}` (compatibility fixes only; no reduced precision).",
    "Counts are original/optimized. Agreement requires min mask IoU ≥ 0.995, boxes within 0.1 px and scores within 0.001."]
lines += ["", "Separate synchronized stage probes (ms):",
          "| Image | Original image | Optimized image | Original prompt/masks | Optimized prompt/masks | 2× target |",
          "| --- | ---: | ---: | ---: | ---: | --- |"]
for row in rows:
    lines.append(f"| {row['image']} | {row['original_image_ms']:.1f} | {row['optimized_image_ms']:.1f} | "
                 f"{row['original_prompt_ms']:.1f} | {row['optimized_prompt_ms']:.1f} | "
                 f"{'met' if row['target_met'] else 'not met'} |")
if args.packed:
    lines += ["", "CPU unpacked fallback A/B (median ms; mask bitwise agreement):"]
    for row in rows:
        lines.append(f"- {row['image']}: {row['unpacked_ms']:.1f} ms; agreement {row['unpacked_agrees']}")
print("\n".join(lines))
if os.environ.get("GITHUB_STEP_SUMMARY"):
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
        summary.write("\n".join(lines) + "\n")
if not all(row["agrees"] for row in rows) and not os.environ.get("GITHUB_ACTIONS"):
    raise SystemExit("Output agreement regression")
