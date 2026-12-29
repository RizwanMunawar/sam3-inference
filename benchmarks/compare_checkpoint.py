"""Compare the same SAM3 checkpoint across separate source trees.

Each source runs in a fresh Python process (the upstream and fork both own
the sam3 namespace). Pass a checkout of upstream SAM3 or the previous main
branch as --reference-root. Install compatible dependencies first.
"""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time


def worker(args):
    # The script can be invoked from a different checkout or virtualenv.
    sys.path.insert(0, str(Path(args.root).resolve()))
    import numpy as np
    import torch
    from PIL import Image
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    def clock():
        sync()
        return time.perf_counter()

    start = clock()
    model = build_sam3_image_model(checkpoint_path=args.weights, device=str(device))
    # Compare the original low-level image processor on both trees: no text
    # cache, no reduced resolution, no mask pruning or reduced precision.
    processor = Sam3Processor(model, device=str(device), confidence_threshold=args.conf)
    load_seconds = clock() - start
    report = {"torch": torch.__version__, "device": str(device),
              "threads": args.threads, "load_seconds": load_seconds, "images": []}
    for index, (source, prompt) in enumerate(zip(args.source, args.prompt, strict=True)):
        with Image.open(source) as opened:
            image = opened.convert("RGB")
        def predict():
            start = clock()
            state = processor.set_image(image)
            encoded = clock()
            state = processor.set_text_prompt(prompt, state)
            # Measure including transfer to host, excluding disk I/O/drawing.
            outputs = {name: state[name].detach().cpu().numpy()
                       for name in ("boxes", "scores", "masks")}
            end = clock()
            return (encoded-start, end-encoded, end-start), outputs
        cold, _ = predict()
        for _ in range(args.warmup):
            predict()
        samples = []
        for _ in range(args.repeats):
            sample, outputs = predict()
            samples.append(sample)
        np.savez(Path(args.output) / f"{index}.npz", **outputs)
        medians = [statistics.median(row[i] for row in samples) for i in range(3)]
        report["images"].append({"source": source, "prompt": prompt,
                                 "cold_seconds": cold[2], "vision_seconds": medians[0],
                                 "grounding_seconds": medians[1], "total_seconds": medians[2],
                                 "count": len(outputs["scores"]), "samples": samples})
    (Path(args.output) / "report.json").write_text(json.dumps(report, indent=2))


def compare(args):
    import numpy as np
    script = Path(__file__).resolve()
    root = script.parents[1]
    with tempfile.TemporaryDirectory() as directory:
        results = {}
        for key, tree, executable in (("reference", args.reference_root, args.reference_python),
                                      ("optimized", root, sys.executable)):
            out = Path(directory) / key
            out.mkdir()
            command = [executable, str(script), "--worker", "--root", str(tree),
                       "--output", str(out), "--weights", args.weights, "--device", args.device,
                       "--threads", str(args.threads), "--warmup", str(args.warmup),
                       "--repeats", str(args.repeats), "--conf", str(args.conf),
                       "--source", *args.source, "--prompt", *args.prompt]
            subprocess.run(command, check=True)
            results[key] = json.loads((out / "report.json").read_text())
        print(json.dumps(results, indent=2))
        for index, source in enumerate(args.source):
            with np.load(Path(directory)/"reference"/f"{index}.npz") as ref, \
                 np.load(Path(directory)/"optimized"/f"{index}.npz") as opt:
                assert ref["scores"].shape == opt["scores"].shape, f"{source}: detection count mismatch"
                # Query order is unchanged; report score/geometry tolerances and
                # per-instance mask IoU instead of claiming bitwise parity.
                np.testing.assert_allclose(opt["boxes"], ref["boxes"], rtol=1e-4, atol=0.05)
                np.testing.assert_allclose(opt["scores"], ref["scores"], rtol=1e-4, atol=1e-4)
                a, b = ref["masks"].astype(bool), opt["masks"].astype(bool)
                assert a.shape == b.shape
                axes = tuple(range(1, a.ndim))
                union = (a | b).sum(axis=axes)
                intersection = (a & b).sum(axis=axes)
                iou = np.divide(intersection, union, out=np.ones_like(union, dtype=float), where=union != 0)
                assert (iou >= 0.995).all(), f"{source}: mask IoU below 0.995"
                old = results["reference"]["images"][index]["total_seconds"]
                new = results["optimized"]["images"][index]["total_seconds"]
                print(f"{source}: {old:.3f}s -> {new:.3f}s ({old/new:.2f}x); "
                      f"{len(iou)} detections, min mask IoU {iou.min() if iou.size else 'n/a'}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-root")
    p.add_argument("--reference-python", default=sys.executable)
    p.add_argument("--weights", required=True)
    p.add_argument("--source", nargs="+", required=True)
    p.add_argument("--prompt", nargs="+", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--root", help=argparse.SUPPRESS)
    p.add_argument("--output", help=argparse.SUPPRESS)
    args = p.parse_args()
    if len(args.source) != len(args.prompt) or args.threads < 1 or args.repeats < 1 or args.warmup < 0:
        p.error("provide one prompt per image; use positive threads/repeats and nonnegative warmup")
    if not args.worker and not args.reference_root:
        p.error("--reference-root is required")
    (worker if args.worker else compare)(args)


if __name__ == "__main__":
    main()
