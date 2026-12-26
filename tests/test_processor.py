"""Exercise actual preprocessing and postprocessing without gated weights."""
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import sam3
from PIL import Image

from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model.box_ops import box_cxcywh_to_xyxy, box_xyxy_to_cxcywh
from sam3.model.tokenizer_ve import SimpleTokenizer
from pathlib import Path


@pytest.fixture
def processor():
    network = Mock()
    network.inst_interactive_predictor = None
    network.backbone.forward_image.return_value = {"image_features": torch.ones(1)}
    network.backbone.forward_text.return_value = {"language_features": torch.ones(1)}
    network.forward_grounding.return_value = {
        "pred_boxes": torch.tensor([[[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 1., 1.]]]),
        "pred_logits": torch.tensor([[[10.], [-10.]]]),
        "presence_logit_dec": torch.tensor([[10.]]),
        "pred_masks": torch.tensor([[[[10., 10.], [10., 10.]], [[-10., -10.], [-10., -10.]]]]),
    }
    return Sam3Processor(network, resolution=16, device="cpu")


def test_preprocess_and_grounding(processor):
    state = processor.set_image(Image.new("RGB", (20, 12), "white"))
    tensor = processor.model.backbone.forward_image.call_args.args[0]
    assert tensor.shape == (1, 3, 16, 16)
    assert tensor.dtype == torch.float32
    torch.testing.assert_close(tensor, torch.ones_like(tensor))
    assert (state["original_width"], state["original_height"]) == (20, 12)
    result = processor.set_text_prompt("dog", state)
    torch.testing.assert_close(result["boxes"], torch.tensor([[5., 3., 15., 9.]]))
    assert result["masks"].shape == (1, 1, 12, 20)
    assert result["masks"].dtype == torch.bool
    assert result["masks"].all()
    assert 0.99 < result["scores"].item() <= 1
    assert not result["scores"].requires_grad


def test_threshold_and_reset(processor):
    state = processor.set_image(Image.new("RGB", (20, 12)))
    processor.set_text_prompt("dog", state)
    processor.set_confidence_threshold(1.0, state)
    assert state["boxes"].shape == (0, 4)
    assert state["masks"].shape == (0, 1, 12, 20)
    assert state["scores"].numel() == 0
    processor.reset_all_prompts(state)
    assert "boxes" not in state and "geometric_prompt" not in state
    assert "language_features" not in state["backbone_out"]
    assert "image_features" in state["backbone_out"]
    processor.set_confidence_threshold(0.5)
    processor.set_text_prompt("cat", state)
    assert state["scores"].numel() == 1
    processor.model.backbone.forward_image.assert_called_once()


def test_prompt_before_image(processor):
    with pytest.raises(ValueError, match="set_image"):
        processor.set_text_prompt("dog", {})


def test_batch_preprocessing(processor):
    state = processor.set_image_batch([Image.new("RGB", (20, 12)), Image.new("RGB", (5, 7))])
    assert state["original_widths"] == [20, 5]
    assert state["original_heights"] == [12, 7]
    assert processor.model.backbone.forward_image.call_args.args[0].shape == (2, 3, 16, 16)


def test_box_round_trip():
    boxes = torch.tensor([[0.5, 0.5, 0.25, 0.75], [0., 0., 0., 0.]])
    torch.testing.assert_close(box_xyxy_to_cxcywh(box_cxcywh_to_xyxy(boxes)), boxes)


def test_tokenizer_asset():
    path = Path(sam3.__file__).resolve().parent / "assets" / "bpe_simple_vocab_16e6.txt.gz"
    tokenizer = SimpleTokenizer(bpe_path=str(path))
    tokens = tokenizer.encode("a white dog")
    assert tokens and tokens == tokenizer.encode("a white dog")
    assert tokens != tokenizer.encode("a black cat")


def test_text_cache_reuses_only_text_embedding(processor):
    processor.text_cache_size = 2
    processor.model.training = False
    first = processor.set_image(Image.new("RGB", (20, 12)))
    a = processor.set_text_prompt("dog", first)
    expected = {key: a[key].clone() for key in ("boxes", "masks", "scores")}
    second = processor.set_image(Image.new("RGB", (20, 12)))
    b = processor.set_text_prompt("dog", second)
    for key, value in expected.items():
        torch.testing.assert_close(b[key], value, rtol=0, atol=0)
    assert processor.model.backbone.forward_text.call_count == 1
    assert processor.model.backbone.forward_image.call_count == 2
    assert processor.model.forward_grounding.call_count == 2
    processor.set_text_prompt("cat", second)
    processor.set_text_prompt("bird", second)
    assert list(processor._text_cache) == ["cat", "bird"]
    processor.set_text_prompt("dog", second)
    assert processor.model.backbone.forward_text.call_count == 4
    processor.clear_text_cache()
    assert not processor._text_cache


def test_training_mode_bypasses_cache(processor):
    processor.text_cache_size = 2
    processor.model.training = True
    state = processor.set_image(Image.new("RGB", (20, 12)))
    processor.set_text_prompt("dog", state)
    processor.set_text_prompt("dog", state)
    assert processor.model.backbone.forward_text.call_count == 2
    assert not processor._text_cache


def test_position_encoding_cpu_precompute():
    from sam3.model.position_encoding import PositionEmbeddingSine

    encoder = PositionEmbeddingSine(16, precompute_resolution=64)
    x = torch.zeros(2, 1, 16, 16)
    result = encoder(x)
    assert result.device.type == "cpu"
    assert result.shape == (2, 16, 16, 16)
    fresh = PositionEmbeddingSine(16)(x)
    torch.testing.assert_close(result, fresh, rtol=0, atol=0)


@pytest.mark.parametrize("image", [
    np.zeros((12, 20, 3), dtype=np.uint8),
    torch.zeros((3, 12, 20), dtype=torch.uint8),
    Image.new("RGBA", (20, 12)),
])
def test_low_level_source_dimensions(processor, image):
    state = processor.set_image(image)
    assert (state["original_width"], state["original_height"]) == (20, 12)
    predictions = processor.set_text_prompt("dog", state)
    torch.testing.assert_close(predictions["boxes"], torch.tensor([[5., 3., 15., 9.]]))
    assert predictions["masks"].shape == (1, 1, 12, 20)


def test_processor_default_device_matches_model():
    model = torch.nn.Linear(1, 1).cpu()
    processor = Sam3Processor(model, resolution=16)
    assert torch.device(processor.device).type == "cpu"
    assert processor.find_stage.img_ids.device.type == "cpu"



def test_mixed_precision_backbone_returns_float32_features(processor):
    processor.backbone_precision = "bf16"

    def forward_image(image):
        assert torch.is_autocast_enabled("cpu")
        return {"image_features": torch.ones(1, dtype=torch.bfloat16),
                "nested": [torch.ones(1, dtype=torch.bfloat16), torch.ones(1, dtype=torch.bool)]}

    processor.model.backbone.forward_image.side_effect = forward_image
    state = processor.set_image(Image.new("RGB", (20, 12)))
    assert state["backbone_out"]["image_features"].dtype == torch.float32
    assert state["backbone_out"]["nested"][0].dtype == torch.float32
    assert state["backbone_out"]["nested"][1].dtype == torch.bool
    assert not torch.is_autocast_enabled("cpu")
    predictions = processor.set_text_prompt("dog", state)
    assert predictions["masks"].shape == (1, 1, 12, 20)


def test_fp16_rejected_on_cpu(processor):
    with pytest.raises(ValueError, match="requires CUDA"):
        Sam3Processor(processor.model, resolution=16, device="cpu", backbone_precision="fp16")


def test_reduced_resolution_checkpoint_regenerates_rope(tmp_path):
    from sam3.model_builder import _load_checkpoint
    from sam3.model.vitdet import ViT

    class TinyModel(torch.nn.Module):
        inst_interactive_predictor = None

        def __init__(self, size):
            super().__init__()
            self.backbone = ViT(
                img_size=size, pretrain_img_size=28, patch_size=14,
                embed_dim=32, depth=1, num_heads=2, global_att_blocks=(0,),
                window_size=2, rel_pos_blocks=(), use_rope=True, use_interp_rope=True,
                pretrain_use_cls_token=False, retain_cls_token=False,
            )

    original = TinyModel(56)
    smaller = TinyModel(28).eval()
    key = next(k for k in smaller.state_dict() if k.endswith(".freqs_cis"))
    expected = smaller.state_dict()[key].clone()
    checkpoint = tmp_path / "tiny.pt"
    torch.save({"model": {"detector." + k: v for k, v in original.state_dict().items()}}, checkpoint)
    _load_checkpoint(smaller, checkpoint, resolution=672)
    torch.testing.assert_close(smaller.state_dict()[key], expected)
    with torch.inference_mode():
        features = smaller.backbone(torch.zeros(1, 3, 28, 28))
    assert features[-1].shape[-2:] == (2, 2)


def test_detection_only_and_mode_reset(processor):
    state = processor.set_image(Image.new("RGB", (20, 12)))
    normal = processor.set_text_prompt("dog", state)
    expected_boxes = normal["boxes"].clone()
    expected_scores = normal["scores"].clone()
    result = processor.set_text_prompt("dog", state, return_masks=False)
    assert "masks" not in result and "masks_logits" not in result
    assert processor.model.forward_grounding.call_args.kwargs["return_masks"] is False
    torch.testing.assert_close(result["boxes"], expected_boxes)
    torch.testing.assert_close(result["scores"], expected_scores)
    processor.set_confidence_threshold(0.7, state)
    assert processor.model.forward_grounding.call_args.kwargs["return_masks"] is False
    assert "masks" not in state
    result = processor.set_text_prompt("dog", state)
    assert result["masks"].shape == (1, 1, 12, 20)


def test_pruned_masks_selection_and_empty_result(processor):
    state = processor.set_image(Image.new("RGB", (20, 12)))
    expected = processor.set_text_prompt("dog", state)["masks"].clone()
    outputs = processor.model.forward_grounding.return_value
    outputs["mask_query_indices"] = torch.tensor([0])
    outputs["pred_masks"] = outputs["pred_masks"][:, :1]
    processor.retain_mask_logits = False
    result = processor.set_text_prompt("dog", state, prune_masks=True)
    assert processor.model.forward_grounding.call_args.kwargs["mask_filter_threshold"] == 0.5
    assert "masks_logits" not in result
    torch.testing.assert_close(result["masks"], expected, rtol=0, atol=0)
    outputs["mask_query_indices"] = torch.empty(0, dtype=torch.long)
    del outputs["pred_masks"]
    result = processor.set_text_prompt("dog", state, prune_masks=True)
    assert result["boxes"].shape == (0, 4)
    assert result["masks"].shape == (0, 1, 12, 20)


def test_chunked_mask_resize_preserves_threshold_and_empty_shape():
    from sam3.model.inference_utils import resize_binary_masks
    import torch.nn.functional as F

    generator = torch.Generator().manual_seed(12)
    logits = torch.randn(7, 4, 5, generator=generator)
    logits[0, 0, 0] = 1e-8
    size = (13, 17)
    expected = F.interpolate(
        logits.unsqueeze(1), size, mode="bilinear", align_corners=False
    ).sigmoid() > 0.5
    # Force one mask per chunk to exercise the bounded-memory branch.
    actual = resize_binary_masks(logits, size, max_working_bytes=1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(resize_binary_masks(logits, size), expected, rtol=0, atol=0)
    assert resize_binary_masks(logits[:0], size).shape == (0, 1, 13, 17)


def test_grounding_skips_or_prunes_segmentation_head():
    from types import SimpleNamespace
    from sam3.model.sam3_image import Sam3Image
    from sam3.model.maskformer_segmentation import UniversalSegmentationHead

    model = Mock()
    model.training = False
    model.num_interactive_steps_val = 0
    model.segmentation_head = Mock(spec=UniversalSegmentationHead)
    model.segmentation_head.no_dec = False
    model.segmentation_head.aux_masks = False
    model._encode_prompt.return_value = (None, None, {})
    model._run_encoder.return_value = ({}, {
        "encoder_hidden_states": torch.ones(1),
        "pos_embed": None, "padding_mask": None, "vis_feat_sizes": [],
    }, None)
    hs = torch.arange(2 * 1 * 3 * 4).reshape(2, 1, 3, 4).float()
    model._run_decoder.side_effect = lambda **kwargs: (dict(
        kwargs["out"],
        pred_logits=torch.tensor([[[10.], [-10.], [8.]]]),
        presence_logit_dec=torch.tensor([[10.]]),
    ), hs)
    args = (model, {}, SimpleNamespace(img_ids=torch.tensor([0])), None, None)
    normal = Sam3Image.forward_grounding(*args)
    assert "mask_query_indices" not in normal
    assert model._run_segmentation_heads.call_args.kwargs["hs"] is hs
    model._run_segmentation_heads.reset_mock()
    boxes = Sam3Image.forward_grounding(*args, return_masks=False)
    assert "pred_logits" in boxes
    model._run_segmentation_heads.assert_not_called()
    pruned = Sam3Image.forward_grounding(*args, mask_filter_threshold=0.5)
    assert pruned["mask_query_indices"].tolist() == [0, 2]
    torch.testing.assert_close(
        model._run_segmentation_heads.call_args.kwargs["hs"], hs[:, :, [0, 2], :]
    )
    model._run_segmentation_heads.reset_mock()
    pruned = Sam3Image.forward_grounding(*args, mask_filter_threshold=1.0)
    assert pruned["mask_query_indices"].numel() == 0
    model._run_segmentation_heads.assert_not_called()



def test_batched_grounding_uses_independent_queries_and_original_sizes(processor):
    images = [Image.new("RGB", (20, 12)), Image.new("RGB", (5, 7))]
    state = processor.set_image_batch(images)
    model = processor.model
    model.forward_grounding.return_value = {
        "pred_boxes": torch.tensor([
            [[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 1., 1.]],
            [[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 1., 1.]],
        ]),
        "pred_logits": torch.tensor([[[10.], [-10.]], [[-10.], [10.]]]),
        "presence_logit_dec": torch.tensor([[10.], [10.]]),
        "pred_masks": torch.tensor([
            [[[10., 10.], [10., 10.]], [[-10., -10.], [-10., -10.]]],
            [[[-10., -10.], [-10., -10.]], [[10., 10.], [10., 10.]]],
        ]),
    }
    results = processor.set_text_prompt_batch("dog", state)
    model.backbone.forward_image.assert_called_once()
    model.backbone.forward_text.assert_called_once()
    model.forward_grounding.assert_called_once()
    model._get_dummy_prompt.assert_called_once_with(num_prompts=2)
    stage = model.forward_grounding.call_args.kwargs["find_input"]
    assert stage.img_ids.tolist() == [0, 1]
    assert stage.text_ids.tolist() == [0, 0]
    assert "language_features" not in state["backbone_out"]
    torch.testing.assert_close(results[0]["boxes"], torch.tensor([[5., 3., 15., 9.]]))
    torch.testing.assert_close(results[1]["boxes"], torch.tensor([[0., 0., 5., 7.]]))
    assert results[0]["masks"].shape == (1, 1, 12, 20)
    assert results[1]["masks"].shape == (1, 1, 7, 5)
    assert all(result["masks"].all() for result in results)

    model.forward_grounding.return_value.pop("pred_masks")
    processor.set_confidence_threshold(1.0)
    empty = processor.set_text_prompt_batch("cat", state, return_masks=False)
    assert model.forward_grounding.call_args.kwargs["return_masks"] is False
    assert all(result["boxes"].shape == (0, 4) and "masks" not in result for result in empty)


def test_batched_grounding_requires_prepared_batch(processor):
    with pytest.raises(ValueError, match="set_image_batch"):
        processor.set_text_prompt_batch("dog", {})
