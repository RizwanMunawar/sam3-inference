"""Exercise actual ROI pooling with and without geometric prompts on CPU."""
import pytest
import torch

from sam3.model_builder import _create_geometry_encoder


@pytest.mark.parametrize("count", [0, 1, 2])
def test_box_encoding_on_cpu(count):
    encoder = _create_geometry_encoder().eval()
    boxes = torch.tensor([0.5, 0.5, 0.25, 0.25]).repeat(count, 2, 1)
    mask = torch.zeros(2, count, dtype=torch.bool)
    labels = torch.ones(count, 2, dtype=torch.long)
    features = torch.randn(2, 256, 12, 16)
    with torch.inference_mode():
        embeddings, output_mask = encoder._encode_boxes(boxes, mask, labels, features)
    assert embeddings.shape == (count, 2, 256)
    assert embeddings.device.type == "cpu"
    assert torch.isfinite(embeddings).all()
    torch.testing.assert_close(output_mask, mask)
