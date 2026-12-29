"""Command-line entry point for image inference and native video tracking."""

import argparse
import json
from pathlib import Path
import sys

from . import __version__


def _range_01(value):
    try:
        value = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number between 0 and 1") from exc
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return value


def _common_options(parser):
    parser.add_argument("source", type=Path, help="Input file")
    parser.add_argument("--model", "--weights", type=Path,
                        help="Local SAM3 checkpoint; omit to use the Hugging Face checkpoint")
    parser.add_argument("-o", "--output", type=Path, help="Annotated output file")
    parser.add_argument("--alpha", type=_range_01, default=0.35, help="Mask overlay opacity")
    parser.add_argument("--hide-boxes", action="store_true")
    parser.add_argument("--hide-masks", action="store_true")
    parser.add_argument("--hide-labels", action="store_true")
    parser.add_argument("--hide-conf", action="store_true")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="sam3-inference",
        description="Detect, segment and track objects with SAM 3 text prompts.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    image = commands.add_parser("predict", help="Detect or segment objects in an image")
    _common_options(image)
    image.add_argument("-p", "--prompt", action="append", required=True,
                       help="Text prompt; repeat for multiple classes")
    image.add_argument("--device", help="PyTorch device, e.g. cpu, cuda, cuda:0 (auto by default)")
    image.add_argument("--conf", "--confidence", type=_range_01, default=0.5)
    image.add_argument("--imgsz", type=int, choices=(336, 672, 1008), default=1008)
    image.add_argument("--backbone-precision", choices=("fp32", "bf16", "fp16"), default="fp32")
    image.add_argument("--backbone-backend", choices=("pytorch", "openvino"), default="pytorch",
                       help="Visual backbone execution backend (OpenVINO is CPU FP32 only)")
    image.add_argument("--compile", action="store_true", help="Compile the PyTorch model where supported")
    modes = image.add_mutually_exclusive_group()
    modes.add_argument("--detect-only", action="store_true", help="Skip mask decoding")
    modes.add_argument("--prune-masks", action="store_true", help="Decode only accepted mask queries")
    image.add_argument("--yolo", type=Path, help="Optional YOLO detection-label output (.txt)")
    image.add_argument("--json", dest="json_path", type=Path,
                       help="Optional boxes, labels and confidence scores (.json)")
    image.add_argument("--mask-output", type=Path, help="Optional raw boolean masks (.npz)")

    video = commands.add_parser("track", help="Native temporal tracking in an MP4 (CUDA only)")
    _common_options(video)
    video.add_argument("-p", "--prompt", required=True, help="One text prompt for the whole video")
    return parser


def _validate_paths(source, model, outputs):
    if not source.is_file():
        raise FileNotFoundError(f"Input file not found: {source}")
    if model is not None and not model.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {model}")
    protected = {source.resolve()}
    if model is not None:
        protected.add(model.resolve())
    for output in outputs:
        if output is None:
            continue
        resolved = output.resolve()
        if resolved in protected:
            raise ValueError("Output paths must be distinct from input, checkpoint and other outputs")
        if output.is_dir():
            raise ValueError(f"Output must be a file: {output}")
        protected.add(resolved)


def _require_suffix(path, allowed):
    if path is not None and path.suffix.lower() not in allowed:
        raise ValueError(f"Output {path} must end in one of: {', '.join(allowed)}")


def _render_options(args):
    return {
        "alpha": args.alpha, "show_boxes": not args.hide_boxes,
        "show_masks": not args.hide_masks, "show_labels": not args.hide_labels,
        "show_conf": not args.hide_conf,
    }


def _run_predict(args):
    output = args.output or Path("outputs") / f"{args.source.stem}-sam3.png"
    _require_suffix(output, (".png", ".jpg", ".jpeg", ".webp"))
    _require_suffix(args.yolo, (".txt",))
    _require_suffix(args.json_path, (".json",))
    _require_suffix(args.mask_output, (".npz",))
    if args.detect_only and args.mask_output is not None:
        raise ValueError("--mask-output requires segmentation; remove --detect-only")
    prompts = [prompt.strip() for prompt in args.prompt]
    if any(not prompt for prompt in prompts) or len(set(prompts)) != len(prompts):
        raise ValueError("Prompts must be non-empty and unique")
    _validate_paths(args.source, args.model, (output, args.yolo, args.json_path, args.mask_output))

    from . import SAM3

    model = SAM3(
        args.model, device=args.device, imgsz=args.imgsz,
        backbone_precision=args.backbone_precision, compile=args.compile,
        backbone_backend=args.backbone_backend,
    )
    result = model.predict(
        args.source, prompts, conf=args.conf,
        return_masks=not args.detect_only, prune_masks=args.prune_masks,
    )
    result.save(output, **_render_options(args))
    if args.yolo is not None:
        result.save_yolo(args.yolo)
    if args.json_path is not None:
        data = {
            "width": result.image.width, "height": result.image.height,
            "names": list(result.names), "labels": result.labels,
            "class_ids": result.class_ids.tolist(), "boxes_xyxy": result.boxes.tolist(),
            "scores": result.scores.tolist(),
        }
        args.json_path.parent.mkdir(parents=True, exist_ok=True)
        args.json_path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.mask_output is not None:
        import numpy as np

        args.mask_output.parent.mkdir(parents=True, exist_ok=True)
        # File object preserves the caller's extension exactly (including .NPZ).
        with args.mask_output.open("wb") as file:
            np.savez_compressed(file, masks=result.masks.numpy())
    print(f"{len(result)} detections | {output}")


def _run_track(args):
    output = args.output or Path("outputs") / f"{args.source.stem}-tracked.mp4"
    if args.source.suffix.lower() != ".mp4":
        raise ValueError("Native video tracking requires an MP4 source")
    _require_suffix(output, (".mp4",))
    if not args.prompt.strip() or args.prompt.strip() == "visual":
        raise ValueError("Provide one non-empty semantic text prompt")
    _validate_paths(args.source, args.model, (output,))

    from . import SAM3Video

    tracker = SAM3Video(args.model)
    tracker.save_video(args.source, args.prompt.strip(), filename=output, **_render_options(args))
    print(f"Tracked video | {output}")


def main(argv=None):
    """Run a CLI command; return a process status code for console scripts."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "predict":
            _run_predict(args)
        else:
            _run_track(args)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        if args.command == "track" and isinstance(exc, ImportError):
            print("Install video dependencies with the [video] extra.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0
