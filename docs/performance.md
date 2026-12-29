# Full-resolution performance notes

## What changed

- Experimental (off by default): retain unpadded 24×24 visual token windows across adjacent local attention blocks in eval/no-grad mode. The global-attention blocks still see the full grid; training and padded shapes use the original code.
- Keep all neck parameters for checkpoint compatibility, but avoid computing the lowest-resolution features immediately removed by the visual-language backbone.
- Use scaled-dot-product attention in the decoder when attention weights are not returned to a caller in eval mode. Avoid an unnecessary presence score clone and redundant image conversion/normalization allocation.
- Eager image construction no longer precomputes positional grids for unrelated strides. Compile-mode initialization retains its original precomputation.
- Remove the fallback for a timm version older than the package's minimum supported version and a dead stage counter. No declared dependency was safely removable: core dependencies and optional visualization/video extras still have import sites. Keep the native video tracker and public exports.

These are full-size, full-precision algorithmic and allocation optimizations, not quantization or pruning. Different kernel layouts and fused attention may change floating-point rounding.

## Local CPU measurement

PyTorch 2.7.0+cpu, four intra-op threads, 1008×1008 input, randomly initialized 8-block visual network with 128 channels (SAM3 uses 32 blocks and 1024 channels). This isolates the window/FPN changes, not checkpoint inference or model accuracy.

| Metric | Previous operator path | Optimized operator path |
|---|---:|---:|
| Median of 3 warm runs | 0.576 s | 0.540 s |
| Relative speed | 1.00× | 1.07× |
| Maximum absolute feature difference | — | 6.26e-7 |

CPU profile of the optimized path: attention 46.3%, linear GEMM 28.1%, oneDNN convolution 8.4%, tensor copies 7.2% of self CPU time. The actual speed depends on hardware and model workload; this small experiment does not establish a multi-fold end-to-end speedup.

A follow-up full-size random-weight visual encoder experiment (32 blocks, 1024 channels, four CPU threads) recorded one original and one optimized pass: 58.15 s vs 63.10 s (0.92×), with a maximum final feature difference of 0.0. These single-pass timings are order-sensitive and do not establish a regression or speedup conclusively. Since the full-size test did not demonstrate acceleration, window reuse remains disabled by default; the profiler can enable it explicitly. FPN skipping and the decoder/allocation improvements remain active. Use `--full` in the profiler to repeat a full-size experiment.

## Runtime feasibility

A small 64-channel rotary-attention module was tested with the installed PyTorch 2.7 exporter, ONNX Runtime 1.32 and OpenVINO 2026.5.1. ONNX opset 18 export failed on the complex `aten::view_as_complex` operation; OpenVINO direct conversion and CPU FP32 execution passed output tolerance (atol 1e-5, rtol 1e-4). This is not an export of the complete model, and neither backend is enabled by default. A production implementation requires whole-backbone conversion, memory/performance measurements and real checkpoint output parity.

## Checkpoint validation

The local environment has no CUDA device or authorized SAM3 checkpoint. The real CPU checkpoint CI job now compares the PR with its base revision using the existing authorized checkpoint secret. The benchmark requires identical detection counts, close boxes/scores, and at least 0.995 mask IoU per matching query. Compare against upstream in a separate environment using `benchmarks/compare_checkpoint.py`. Until these measurements are available, no claim of actual SAM3 detection accuracy parity or multi-fold speedup is made. Native video and CUDA tests require a CUDA environment.
