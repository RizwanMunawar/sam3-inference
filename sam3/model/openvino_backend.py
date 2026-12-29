"""Optional OpenVINO FP32 inference for the loaded image ViT, without changing its weights."""

import torch


def _validate_feature_map(actual, reference):
    # FP32 accumulation/reduction order differs across the two runtimes.
    # A full-resolution 32-layer ViT showed near-zero differences up to
    # 4.43e-4; retain the relative tolerance and bound absolute rounding.
    if not torch.isfinite(actual).all() or not torch.isfinite(reference).all():
        raise AssertionError("OpenVINO feature validation found non-finite values")
    torch.testing.assert_close(actual, reference, rtol=1e-3, atol=5e-4)


class OpenVINOBackbone:
    """Compile a static, single-image ViT graph once and reuse it on CPU.

    The neck, text encoder and segmentation decoder remain native PyTorch.
    Other batch sizes use the original trunk. The compiler requires additional
    memory and its first invocation is substantially slower than steady state.
    """

    def __init__(self, trunk, resolution):
        try:
            import openvino as ov
        except ImportError as exc:
            raise ImportError("Install sam3-inference[openvino] to use the OpenVINO backend") from exc
        self.trunk = trunk
        self.shape = (1, 3, resolution, resolution)
        self.ov = ov
        self.core = ov.Core()
        self.compiled = None
        self.signature = None

    def _signature(self):
        # Recompile after changing weights or thread count. A static graph
        # must never silently continue using outdated checkpoint parameters.
        tensors = (*self.trunk.parameters(), *self.trunk.buffers())
        return (
            torch.get_num_threads(),
            tuple((id(t), t.data_ptr(), t._version, t.dtype, t.device) for t in tensors),
        )

    def __call__(self, image):
        if (
            self.trunk.training or torch.is_grad_enabled()
            or image.device.type != "cpu" or image.dtype != torch.float32
            or tuple(image.shape) != self.shape
            or torch.is_autocast_enabled("cpu")
            or any(t.device.type != "cpu" or t.dtype != torch.float32
                   for t in self.trunk.parameters())
            or any(torch.is_inference(t) for t in (*self.trunk.parameters(), *self.trunk.buffers()))
        ):
            return self.trunk(image)

        signature = self._signature()
        if self.compiled is None or self.signature != signature:
            self.compiled = None
            # The high-level inference API runs under inference_mode. Trace
            # using normal tensors and the standard, unpacked PyTorch graph.
            with torch.inference_mode(False), torch.no_grad():
                example = image.detach().clone()
                converted = self.ov.convert_model(
                    self.trunk, example_input=example, input=[list(self.shape)],
                )
                compiled = self.core.compile_model(converted, "CPU", {
                    "INFERENCE_PRECISION_HINT": "f32",
                    "PERFORMANCE_HINT": "LATENCY",
                    "INFERENCE_NUM_THREADS": torch.get_num_threads(),
                })
                del converted

            # Validate the converted feature map(s) once against the same
            # checkpoint before serving future predictions from this graph.
            expected = self.trunk(image)
            output = self._infer(compiled, image)
            for actual, reference in zip(output, expected, strict=True):
                _validate_feature_map(actual, reference)
            self.compiled = compiled
            self.signature = signature
            return output

        return self._infer(self.compiled, image)

    @staticmethod
    def _infer(compiled, image):
        output = compiled([image.detach().contiguous().numpy()])
        # Do not alias runtime buffers: image sessions may retain old features
        # while later requests reuse the same compiled model.
        return [torch.from_numpy(output[port].copy()) for port in compiled.outputs]
