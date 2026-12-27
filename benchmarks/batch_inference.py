"""Measure real SAM3 batch throughput and compare with single-image predictions."""

import argparse
import statistics
import time
from pathlib import Path

import torch

from sam3 import SAM3


def compare(result, baseline):
    """Fail on changed detections; allow small floating-point kernel differences."""
    assert result.image.size == baseline.image.size
    assert result.labels == baseline.labels
    torch.testing.assert_close(result.class_ids, baseline.class_ids, rtol=0, atol=0)
    scale = result.boxes.new_tensor([result.image.width, result.image.height] * 2)
    torch.testing.assert_close(result.boxes / scale, baseline.boxes / scale, rtol=0, atol=1e-3)
    torch.testing.assert_close(result.scores, baseline.scores, rtol=1e-3, atol=1e-4)
    if baseline.masks is None:
        assert result.masks is None
        return None
    assert result.masks.shape == baseline.masks.shape
    if not len(result):
        return 1.0
    intersection = (result.masks & baseline.masks).flatten(1).sum(1)
    union = (result.masks | baseline.masks).flatten(1).sum(1)
    iou = torch.where(union > 0, intersection.float() / union.clamp_min(1), 1.0)
    assert (iou >= 0.995).all(), f"Mask IoU below 0.995: {iou.tolist()}"
    return iou.min().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="sam3.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--source", nargs="+", type=Path,
                        default=[Path("assets/images/dogs.jpg"), Path("assets/images/apples.jpg")])
    parser.add_argument("--prompt", action="append")
    parser.add_argument("--conf", type=float, default=0.3)
    parser.add_argument("--batch-size", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--detect-only", action="store_true")
    args = parser.parse_args()
    if any(size < 1 for size in args.batch_size) or args.repeats < 1 or args.warmup < 0:
        parser.error("batch sizes and repeats must be positive; warmup must be nonnegative")
    if args.threads is not None:
        if args.threads < 1:
            parser.error("threads must be positive")
        torch.set_num_threads(args.threads)
    prompts = args.prompt or ["dog", "apple"]
    device = torch.device(args.device)
    model = SAM3(args.weights, device=args.device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def run(size):
        return model.predict_batch(args.source, prompts, conf=args.conf, batch_size=size,
                                   return_masks=not args.detect_only)

    baseline = None
    baseline_time = None
    print(f"Device: {device}; resolution: 1008; precision: fp32; images: {len(args.source)}")
    for size in dict.fromkeys([1, *args.batch_size]):
        for _ in range(args.warmup):
            run(size)
        samples = []
        min_iou = 1.0
        for _ in range(args.repeats):
            sync()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            results = run(size)
            sync()
            samples.append(time.perf_counter() - started)
            if baseline is None:
                baseline = results
            for result, expected in zip(results, baseline, strict=True):
                iou = compare(result, expected)
                if iou is not None:
                    min_iou = min(min_iou, iou)
        median = statistics.median(samples)
        if baseline_time is None:
            baseline_time = median
        peak = (f" | CUDA peak: {torch.cuda.max_memory_allocated(device) / 2**20:.0f} MiB"
                if device.type == "cuda" else "")
        mask_info = "" if args.detect_only else f" | minimum mask IoU: {min_iou:.5f}"
        print(f"batch={size}: {median:.3f}s median | {len(args.source) / median:.2f} images/s | "
              f"{baseline_time / median:.2f}x vs batch=1{mask_info}{peak}", flush=True)
    print("Prediction parity checks passed.")


if __name__ == "__main__":
    main()
