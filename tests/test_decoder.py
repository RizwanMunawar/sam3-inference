"""Regression coverage for decoder coordinate caches on CPU and device moves."""
import pytest
import torch
from sam3.model_builder import _create_transformer_decoder


def test_decoder_precomputes_coordinates_on_cpu():
    with torch.device("cpu"):
        decoder = _create_transformer_decoder().eval()
    coords_h, coords_w = decoder.compilable_cord_cache
    assert coords_h.device.type == coords_w.device.type == "cpu"
    assert coords_h.shape == coords_w.shape == (72,)
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2]]])
    with torch.inference_mode():
        result = decoder._get_rpb_matrix(boxes, (4, 5))
        repeat = decoder._get_rpb_matrix(boxes, (4, 5))
    assert result.shape == (1, 8, 1, 20)
    assert result.device.type == "cpu"
    assert torch.isfinite(result).all()
    torch.testing.assert_close(result, repeat)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_decoder_cache_follows_device_move():
    with torch.device("cpu"):
        decoder = _create_transformer_decoder().eval()
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2]]])
    with torch.inference_mode():
        expected = decoder._get_rpb_matrix(boxes, (4, 5))
        decoder.to("cuda")
        actual = decoder._get_rpb_matrix(boxes.to("cuda"), (4, 5))
        assert actual.device.type == "cuda"
        torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=1e-5)
        decoder.to("cpu")
        torch.testing.assert_close(decoder._get_rpb_matrix(boxes, (4, 5)), expected)
