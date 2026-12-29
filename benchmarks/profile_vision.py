"""Weight-free visual-backbone profile; not an end-to-end SAM3 benchmark."""
import argparse
import statistics
import time

import torch
from torch import nn

from sam3.model.necks import Sam3DualViTDetNeck
from sam3.model.position_encoding import PositionEmbeddingSine
from sam3.model.vitdet import ViT
from sam3.model.vl_combiner import SAM3VLBackbone


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--full", action="store_true", help="Use the full 32-block, 1024-channel vision architecture")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    torch.manual_seed(42)
    print("torch", torch.__version__, "threads", torch.get_num_threads(), "device", device)
    # SAM3's 72x72 token grid, 24x24 windows, 7 local + 1 global block;
    # 128 channels instead of 1024 for a resource-bounded benchmark.
    if args.full:
        from sam3.model_builder import _create_vision_backbone
        neck = _create_vision_backbone(enable_inst_interactivity=False)
        vit = neck.trunk
    else:
        vit = ViT(img_size=1008, patch_size=14, embed_dim=128, depth=8,
                  num_heads=4, mlp_ratio=4.625, window_size=24,
                  global_att_blocks=(7,), rel_pos_blocks=(), use_rope=True,
                  pretrain_img_size=336, retain_cls_token=False).eval()
        neck = Sam3DualViTDetNeck(vit, PositionEmbeddingSine(64), 64)
    model = SAM3VLBackbone(neck, nn.Identity(), scalp=1).eval().to(device)
    x = torch.rand(1, 3, 1008, 1008, device=device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def run(fast):
        vit.reuse_windows = fast
        model.skip_discarded_levels = fast
        sync()
        start = time.perf_counter()
        out = model.forward_image(x)
        sync()
        return time.perf_counter() - start, out["vision_features"]

    with torch.inference_mode():
        _, ref = run(False)
        _, opt = run(True)
        torch.testing.assert_close(ref, opt, rtol=1e-5, atol=1e-6)
        vals = {False: [], True: []}
        for _ in range(args.repeats):
            for flag in (False, True):
                elapsed, _ = run(flag)
                vals[flag].append(elapsed)
        print("samples", vals, "speedup",
              statistics.median(vals[False]) / statistics.median(vals[True]),
              "max_error", float((ref-opt).abs().max()))
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(activities=activities) as prof:
            run(True)
        print(prof.key_averages().table(
            sort_by="self_cuda_time_total" if device.type == "cuda" else "self_cpu_time_total",
            row_limit=12))


if __name__ == "__main__":
    main()
