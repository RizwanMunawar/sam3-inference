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


@pytest.mark.skipif(not torch.backends.mkldnn.is_available(), reason="oneDNN not available")
def test_packed_cpu_mlp_matches_fp32_and_invalidates_cache():
    from sam3.model.vitdet import PackedMlp

    torch.manual_seed(11)
    mlp = PackedMlp(in_features=256, hidden_features=512).eval()
    image = torch.randn(2, 16, 16, 256)
    with torch.inference_mode():
        mlp.cpu_packed = False
        reference = mlp(image)
        mlp.cpu_packed = True
        optimized = mlp(image)
        if mlp._packing_failed:
            pytest.skip("packed oneDNN linear not supported on this CPU")
        torch.testing.assert_close(reference, optimized, atol=2e-6, rtol=2e-5)
        assert set(mlp._packed_weights) == {"fc1", "fc2"}
        first = mlp._packed_weights["fc1"][1]
        mlp(image)
        assert mlp._packed_weights["fc1"][1] is first
        mlp.fc1.weight.add_(0.001)
        changed = mlp(image)
        assert mlp._packed_weights["fc1"][1] is not first
        mlp.cpu_packed = False
        torch.testing.assert_close(changed, mlp(image), atol=2e-6, rtol=2e-5)
        assert set(mlp.state_dict()) == {"fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"}
        mlp.to(dtype=torch.float64)
        assert not mlp._packed_weights


def test_packed_mlp_training_uses_standard_path():
    from sam3.model.vitdet import PackedMlp

    mlp = PackedMlp(in_features=256, hidden_features=512).train()
    x = torch.randn(2, 16, 16, 256, requires_grad=True)
    mlp(x).sum().backward()
    assert x.grad is not None
    assert not mlp._packed_weights


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_window_reuse_and_residual_match_reference():
    torch.manual_seed(19)
    model = ViT(img_size=32, patch_size=4, embed_dim=64, depth=4,
                num_heads=4, mlp_ratio=2, window_size=4,
                global_att_blocks=(3,), rel_pos_blocks=(), use_rope=True,
                pretrain_img_size=16, retain_cls_token=False).cuda().eval()
    image = torch.randn(2, 3, 32, 32, device="cuda")
    with torch.inference_mode():
        model.reuse_windows = False
        for block in model.blocks:
            block.inplace_cuda_residual = False
            block.attn.fuse_cuda_rope = False
        reference = model(image)
        model.reuse_windows = None
        for block in model.blocks:
            block.inplace_cuda_residual = True
            block.attn.fuse_cuda_rope = True
        optimized = model(image)
    torch.testing.assert_close(reference[0], optimized[0], atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.backends.mkldnn.is_available(), reason="oneDNN unavailable")
def test_packed_attention_projections_match_reference():
    from sam3.model.vitdet import Attention

    torch.manual_seed(27)
    model = Attention(dim=256, num_heads=4, use_rope=True, input_size=(24, 24)).eval()
    x = torch.randn(1, 24, 24, 256)
    with torch.inference_mode():
        model.qkv.cpu_packed = model.proj.cpu_packed = False
        reference = model(x)
        model.qkv.cpu_packed = model.proj.cpu_packed = True
        optimized = model(x)
        if model.qkv._packing_failed or model.proj._packing_failed:
            pytest.skip("packed oneDNN attention projection not supported")
        torch.testing.assert_close(reference, optimized, atol=3e-6, rtol=3e-5)
        assert model.qkv._packed is not None and model.proj._packed is not None
        assert not any("packed" in key for key in model.state_dict())
        first = model.qkv._packed[1]
        model(x)
        assert model.qkv._packed[1] is first
        model.qkv.weight.add_(0.001)
        changed = model(x)
        assert model.qkv._packed[1] is not first
        model.qkv.cpu_packed = model.proj.cpu_packed = False
        torch.testing.assert_close(changed, model(x), atol=3e-6, rtol=3e-5)


def test_combined_rope_matches_two_projections():
    from sam3.model.vitdet import apply_rotary_enc, apply_rotary_enc_pair, compute_axial_cis

    qkv = torch.randn(2, 16, 3, 4, 8).permute(2, 0, 3, 1, 4)
    freqs = compute_axial_cis(dim=8, end_x=4, end_y=4)
    q, k = apply_rotary_enc(qkv[0], qkv[1], freqs)
    torch.testing.assert_close(apply_rotary_enc_pair(qkv[:2], freqs), torch.stack([q, k]),
                               atol=0, rtol=0)


def test_openvino_feature_validation_tolerates_fp32_rounding_only():
    from sam3.model.openvino_backend import _validate_feature_map

    reference = torch.tensor([0.0, 0.002, 1.0])
    actual = reference + torch.tensor([0.000443, -0.0004, 0.0008])
    with pytest.raises(AssertionError):
        torch.testing.assert_close(actual, reference, rtol=1e-3, atol=1e-4)
    _validate_feature_map(actual, reference)

    with pytest.raises(AssertionError):
        _validate_feature_map(torch.tensor([0.001, 0.002, 1.0]), reference)
    for value in (float("nan"), float("inf")):
        invalid = torch.tensor([value, 0.002, 1.0])
        with pytest.raises(AssertionError, match="non-finite"):
            _validate_feature_map(invalid, invalid)


def test_openvino_static_backbone_fp32_and_batch_fallback():
    pytest.importorskip("openvino")
    from sam3.model.openvino_backend import OpenVINOBackbone

    torch.manual_seed(28)
    net = ViT(img_size=32, patch_size=4, embed_dim=64, depth=2, num_heads=4,
              mlp_ratio=2, window_size=4, global_att_blocks=(1,), rel_pos_blocks=(),
              use_rope=True, pretrain_img_size=16, retain_cls_token=False,
              cpu_packed_mlp=False, cpu_packed_attention=False).eval()
    backend = OpenVINOBackbone(net, 32)
    with torch.inference_mode():
        x = torch.randn(1, 3, 32, 32)
        reference = net(x)[0]
        result = backend(x)[0]
        torch.testing.assert_close(result, reference, atol=1e-5, rtol=1e-5)
        compiled = backend.compiled
        assert compiled is not None
        snapshot = result.clone()
        backend(x + 1)
        assert backend.compiled is compiled
        torch.testing.assert_close(result, snapshot, atol=0, rtol=0)
        batch = torch.randn(2, 3, 32, 32)
        torch.testing.assert_close(backend(batch)[0], net(batch)[0], atol=0, rtol=0)
        net.blocks[0].attn.qkv.weight.add_(0.001)
        changed = backend(x)[0]
        assert backend.compiled is not compiled
        torch.testing.assert_close(changed, net(x)[0], atol=1e-5, rtol=1e-5)
