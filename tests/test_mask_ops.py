# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
"""Regression coverage for the mask-to-box operation used by native video tracking."""

import pytest
import torch

from sam3.perflib.masks_ops import masks_to_boxes


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64, torch.bool])
def test_masks_to_boxes(dtype):
    masks = torch.zeros((3, 10, 12), dtype=dtype)
    masks[0, 2:6, 3:9] = 1
    masks[1, 0:3, 7:12] = 1
    masks[2, 9, 0] = 1
    expected = torch.tensor([[3, 2, 8, 5], [7, 0, 11, 2], [0, 9, 0, 9]], dtype=torch.float32)
    torch.testing.assert_close(masks_to_boxes(masks, [1, 2, 3]), expected)


def test_masks_to_boxes_empty():
    boxes = masks_to_boxes(torch.empty((0, 10, 12)), [])
    assert boxes.shape == (0, 4)
    assert boxes.dtype == torch.float32
