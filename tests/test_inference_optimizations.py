"""Compare optimized full-precision operators with their original paths."""
import pytest
import torch
from torch import nn

from sam3.model.necks import Sam3DualViTDetNeck
from sam3.model.position_encoding import PositionEmbeddingSine
from sam3.model.vitdet import ViT
from sam3.model.vl_combiner import SAM3VLBackbone


@pytest.mark.parametrize("size", [28, 32])
@pytest.mark.parametrize("batch", [1, 2])
def test_window_reuse_matches_original_with_and_without_padding(size, batch):
    # 28/4 = 7 (padded), 32/4 = 8 (tiled). Both have two local
    # blocks followed by global attention, twice.
    torch.manual_seed(7)
    model = ViT(img_size=size, patch_size=4, embed_dim=32, depth=6,
                num_heads=4, mlp_ratio=2, window_size=4,
                global_att_blocks=(2, 5), rel_pos_blocks=(), use_rope=True,
                pretrain_img_size=16, retain_cls_token=False,
                return_interm_layers=True).eval()
    image = torch.randn(batch, 3, size, size)
    with torch.inference_mode():
        model.reuse_windows = False
        reference = model(image)
        model.reuse_windows = True
        optimized = model(image)
    for a, b in zip(reference, optimized, strict=True):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("dual", [False, True])
def test_discarded_neck_level_is_not_executed(dual):
    class Trunk(nn.Module):
        channel_list = [16]
        def forward(self, x):
            return [x]

    neck = Sam3DualViTDetNeck(Trunk(), PositionEmbeddingSine(8), 8,
                             add_sam2_neck=dual)
    model = SAM3VLBackbone(neck, nn.Identity(), scalp=1).eval()
    image = torch.randn(2, 16, 8, 8)
    calls = []
    hook = neck.convs[-1].register_forward_hook(lambda *_: calls.append(1))
    with torch.inference_mode():
        model.skip_discarded_levels = False
        reference = model.forward_image(image)
        assert calls == [1]
        model.skip_discarded_levels = True
        optimized = model.forward_image(image)
        assert calls == [1]
    hook.remove()
    for key in ("backbone_fpn", "vision_pos_enc"):
        for a, b in zip(reference[key], optimized[key], strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        if dual:
            for a, b in zip(reference["sam2_backbone_out"][key],
                            optimized["sam2_backbone_out"][key], strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
