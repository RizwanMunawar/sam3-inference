"""Apply only FP32/device compatibility fixes to a clean, pinned upstream checkout."""
import argparse
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("upstream", type=Path)
parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
args = parser.parse_args()
root = args.upstream.resolve(strict=True)
expected = "8a0d491a3db545df8ef4a72893a01dbb5de8a33d"
assert subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip() == expected


if args.device == "cpu":
    # Upstream precomputes these two caches on CUDA unconditionally.
    # Move only their device; retain the original operators and weights.
    for filename, original in (
        ("position_encoding.py", 'torch.zeros((1, 1) + size, device="cuda")'),
        ("decoder.py", 'feat_size, feat_size, device="cuda"'),
    ):
        path = root / "sam3/model" / filename
        source = path.read_text()
        assert source.count(original) == 1, filename
        path.write_text(source.replace(original, original.replace('"cuda"', '"cpu"')))

    # ROI coordinates are already on CPU in this comparison. Upstream
    # unnecessarily requests pinned accelerator memory before using them.
    path = root / "sam3/model/geometry_encoders.py"
    source = path.read_text()
    original = (
        "            scale = torch.tensor([W, H, W, H], dtype=boxes_xyxy.dtype)\n"
        "            scale = scale.pin_memory().to(device=boxes_xyxy.device, non_blocking=True)"
    )
    assert source.count(original) == 1, "Unexpected upstream geometry encoder"
    path.write_text(source.replace(original, "            scale = boxes_xyxy.new_tensor([W, H, W, H])"))

# The pinned upstream fused MLP explicitly casts its operands to BF16,
# contradicting the FP32 benchmark. Keep the same fused activation operator
# and checkpoint, removing only the explicit casts for both devices.
path = root / "sam3/perflib/fused.py"
source = path.read_text()
casts = (
    "    self = self.to(torch.bfloat16)\n"
    "    mat1 = mat1.to(torch.bfloat16)\n"
    "    mat2 = mat2.to(torch.bfloat16)\n"
)
assert source.count(casts) == 1, "Use a clean pinned upstream checkout"
path.write_text(source.replace(casts, ""))

# Exercise the actual patched helper and the following FP32 Linear.
# Load the module in isolation, avoiding GPU-only video imports.
import importlib.util
import torch

spec = importlib.util.spec_from_file_location("baseline_fused", path)
fused = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fused)
with torch.inference_mode():
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    first = torch.nn.Linear(16, 32).to(args.device).eval()
    second = torch.nn.Linear(32, 16).to(args.device).eval()
    x = torch.randn(2, 3, 16, device=args.device)
    for activation in (torch.nn.GELU, torch.nn.ReLU):
        hidden = fused.addmm_act(activation, first, x)
        assert hidden.dtype == torch.float32
        actual = second(hidden)
        expected = second(activation()(first(x)))
        torch.testing.assert_close(actual, expected)
print(f"Upstream {args.device} fused MLP FP32 smoke test passed")

if args.device == "cpu":
    # Exercise upstream ROI pooling on the empty geometric prompt used
    # by text inference, as well as non-empty box prompts.
    import sys

    sys.path.insert(0, str(root))
    from sam3.model_builder import _create_geometry_encoder

    encoder = _create_geometry_encoder().eval()
    features = torch.randn(2, 256, 12, 16)
    with torch.inference_mode():
        for count in (0, 1, 2):
            boxes = torch.tensor([0.5, 0.5, 0.25, 0.25]).repeat(count, 2, 1)
            mask = torch.zeros(2, count, dtype=torch.bool)
            labels = torch.ones(count, 2, dtype=torch.long)
            embeddings, output_mask = encoder._encode_boxes(boxes, mask, labels, features)
            assert embeddings.shape == (count, 2, 256)
            assert embeddings.device.type == "cpu" and torch.isfinite(embeddings).all()
            torch.testing.assert_close(output_mask, mask)
    print("Upstream CPU geometry encoder smoke test passed")
