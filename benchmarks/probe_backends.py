"""Optional ONNX Runtime / OpenVINO compatibility probe for ViT rotary attention.

Run in a disposable environment with compatible numpy, onnx, onnxruntime
and openvino versions. This tests a small attention module, not SAM3 export.
"""
import tempfile
from pathlib import Path

import numpy as np
import torch

from sam3.model.vitdet import Attention


def main():
    torch.manual_seed(42)
    model = Attention(64, num_heads=4, input_size=(4, 4), use_rope=True).eval()
    x = torch.randn(1, 4, 4, 64)
    with torch.inference_mode():
        expected = model(x)
        try:
            import onnxruntime
            with tempfile.TemporaryDirectory() as directory:
                path = str(Path(directory) / "attention.onnx")
                torch.onnx.export(model, x, path, opset_version=18)
                session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
                actual = session.run(None, {session.get_inputs()[0].name: x.numpy()})[0]
            np.testing.assert_allclose(actual, expected.numpy(), atol=1e-5, rtol=1e-4)
            print("ONNX Runtime: rotary attention parity passed")
        except Exception as exc:
            print("ONNX Runtime probe failed:", type(exc).__name__, str(exc)[:500])

        try:
            import openvino as ov
            converted = ov.convert_model(model, example_input=x)
            compiled = ov.Core().compile_model(
                converted, "CPU", {"INFERENCE_PRECISION_HINT": "f32"}
            )
            actual = compiled(x.numpy())[0]
            np.testing.assert_allclose(actual, expected.numpy(), atol=1e-5, rtol=1e-4)
            print("OpenVINO: FP32 rotary attention parity passed")
        except Exception as exc:
            print("OpenVINO probe failed:", type(exc).__name__, str(exc)[:500])


if __name__ == "__main__":
    main()
