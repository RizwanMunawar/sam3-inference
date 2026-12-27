"""Benchmark independent image queries versus a reusable image session."""

import argparse
import statistics
import time

import torch
from PIL import Image

from sam3 import SAM3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="sam3.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--source", default="assets/images/dogs.jpg")
    parser.add_argument("--prompt", action="append")
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    prompts = args.prompt or ["dog", "white dog"]
    model = SAM3(args.weights, device=args.device)
    with Image.open(args.source) as opened:
        image = opened.convert("RGB")
    device = torch.device(args.device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def timed(fn):
        sync()
        started = time.perf_counter()
        value = fn()
        sync()
        return value, time.perf_counter() - started

    # Warm the model and text cache identically before timing either path.
    expected = [model.predict(image, p, conf=args.conf) for p in prompts]
    cold_calls, setup_times, prepared_calls = [], [], []
    for _ in range(args.repeats):
        for prompt in prompts:
            _, elapsed = timed(lambda: model.predict(image, prompt, conf=args.conf))
            cold_calls.append(elapsed)
        session, setup = timed(lambda: model.prepare(image))
        setup_times.append(setup)
        with session:
            for prompt, baseline in zip(prompts, expected):
                result, elapsed = timed(lambda: session.predict(prompt, conf=args.conf))
                prepared_calls.append(elapsed)
                assert result.labels == baseline.labels
                torch.testing.assert_close(result.boxes, baseline.boxes)
                torch.testing.assert_close(result.scores, baseline.scores)
                torch.testing.assert_close(result.masks, baseline.masks, rtol=0, atol=0)

    cold = statistics.median(cold_calls)
    warm = statistics.median(prepared_calls)
    print(f"Independent query: {cold:.3f}s median")
    print(f"One-time preparation: {statistics.median(setup_times):.3f}s median")
    print(f"Prepared query: {warm:.3f}s median | {cold / warm:.2f}x")
    print(f"Total for {len(prompts)} queries: ordinary {sum(cold_calls) / args.repeats:.3f}s; "
          f"prepared {(sum(setup_times) + sum(prepared_calls)) / args.repeats:.3f}s (mean)")
    print("Prediction parity checks passed.")


if __name__ == "__main__":
    main()
