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
