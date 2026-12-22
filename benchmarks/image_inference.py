"""Compare SAM3 image inference presets on the same images and device."""

import argparse
import gc
import statistics
import time

import torch

from sam3 import SAM3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="sam3.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--source", default="assets/images/dogs.jpg")
    parser.add_argument("--prompt", default="dog")
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--threads", type=int)
    parser.add_argument(
        "--preset", action="append", metavar="SIZE:PRECISION",
        help="Repeat to compare presets; defaults to 1008:fp32 and 672:fp32.",
    )
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 1 or (args.threads is not None and args.threads < 1):
        parser.error("repeats, warmup and threads must be positive")
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    baseline = None
    print(f"Device: {device}; PyTorch: {torch.__version__}; CPU threads: {torch.get_num_threads()}")
    for preset in args.preset or ["1008:fp32", "672:fp32"]:
        size, precision = preset.split(":")
        model = SAM3(
            args.weights, device=args.device, imgsz=int(size),
            backbone_precision=precision,
        )
        sync()
        for _ in range(args.warmup):
            model.predict(args.source, prompts=args.prompt, conf=args.conf)
        times = []
        for _ in range(args.repeats):
            sync()
            started = time.perf_counter()
            result = model.predict(args.source, prompts=args.prompt, conf=args.conf)
            sync()
            times.append(time.perf_counter() - started)
        assert result.boxes.shape == (len(result), 4)
        assert result.masks.shape == (len(result), result.image.height, result.image.width)
        assert torch.isfinite(result.boxes).all()
        assert torch.isfinite(result.scores).all()
        median = statistics.median(times)
        if baseline is None:
            baseline = median
        print(f"{preset}: {median:.3f}s median | {baseline / median:.2f}x vs first | "
              f"{len(result)} detections | samples: {[round(t, 3) for t in times]}")
        del result, model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
