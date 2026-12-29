# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
from collections import OrderedDict
from typing import Dict, List

import numpy as np
import PIL
import torch

from sam3.model import box_ops

from sam3.model.data_misc import FindStage, interpolate
from sam3.model.inference_utils import detection_indices, detection_probabilities, resize_binary_masks
from torchvision.transforms import v2


class Sam3Processor:
    """ """

    def __init__(
        self, model, resolution=1008, device=None, confidence_threshold=0.5,
        text_cache_size=0, backbone_precision="fp32", retain_mask_logits=True,
    ):
        if not isinstance(text_cache_size, int) or text_cache_size < 0:
            raise ValueError("text_cache_size must be a non-negative integer")
        self.model = model
        self.text_cache_size = text_cache_size
        self._text_cache = OrderedDict()
        self.resolution = resolution
        if device is None:
            parameter = next(model.parameters(), None)
            device = parameter.device if parameter is not None else torch.device("cpu")
        self.device = device
        device_type = torch.device(device).type
        if backbone_precision not in ("fp32", "bf16", "fp16"):
            raise ValueError("backbone_precision must be fp32, bf16, or fp16")
        if backbone_precision != "fp32" and device_type not in ("cpu", "cuda"):
            raise ValueError("Mixed backbone precision requires CPU or CUDA")
        if backbone_precision == "fp16" and device_type != "cuda":
            raise ValueError("fp16 backbone precision requires CUDA")
        if backbone_precision == "bf16" and device_type == "cuda":
            with torch.cuda.device(device):
                if not torch.cuda.is_bf16_supported():
                    raise ValueError("This CUDA device does not support bfloat16")
        self.backbone_precision = backbone_precision
        self.retain_mask_logits = retain_mask_logits
        self.transform = v2.Compose(
            [
                v2.ToDtype(torch.uint8, scale=True),
                v2.Resize(size=(resolution, resolution)),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
            ]
        )
        self.confidence_threshold = confidence_threshold

        self.find_stage = FindStage(
            img_ids=torch.tensor([0], device=device, dtype=torch.long),
            text_ids=torch.tensor([0], device=device, dtype=torch.long),
            input_boxes=None,
            input_boxes_mask=None,
            input_boxes_label=None,
            input_points=None,
            input_points_mask=None,
        )

    @staticmethod
    def _fp32_features(value):
        """Restore float32 feature tensors at the grounding boundary."""
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            return value.float()
        if isinstance(value, dict):
            return {key: Sam3Processor._fp32_features(item) for key, item in value.items()}
        if isinstance(value, list):
            return [Sam3Processor._fp32_features(item) for item in value]
        if isinstance(value, tuple):
            return tuple(Sam3Processor._fp32_features(item) for item in value)
        return value

    def _forward_image(self, image):
        if self.backbone_precision == "fp32":
            return self.model.backbone.forward_image(image)
        dtype = torch.bfloat16 if self.backbone_precision == "bf16" else torch.float16
        with torch.autocast(device_type=torch.device(self.device).type, dtype=dtype):
            features = self.model.backbone.forward_image(image)
        # Keep the text encoder and grounding heads in their original precision.
        return self._fp32_features(features)

    @torch.inference_mode()
    def set_image(self, image, state=None):
        """Sets the image on which we want to do predictions."""
        if state is None:
            state = {}

        if isinstance(image, PIL.Image.Image):
            if image.mode != "RGB":
                image = image.convert("RGB")
        elif not isinstance(image, (torch.Tensor, np.ndarray)):
            raise ValueError("Image must be a PIL image, NumPy array, or tensor")

        # torchvision converts HWC NumPy images and PIL images to CHW tensors.
        # Read the original dimensions after conversion, before resizing.
        image = v2.functional.to_image(image)
        if image.ndim != 3 or image.shape[0] != 3:
            raise ValueError("Image must have three RGB channels")
        height, width = image.shape[-2:]
        image = self.transform(image.to(self.device)).unsqueeze(0)

        state["original_height"] = height
        state["original_width"] = width
        state["backbone_out"] = self._forward_image(image)
        inst_interactivity_en = self.model.inst_interactive_predictor is not None
        if inst_interactivity_en and "sam2_backbone_out" in state["backbone_out"]:
            sam2_backbone_out = state["backbone_out"]["sam2_backbone_out"]
            sam2_backbone_out["backbone_fpn"][0] = (
                self.model.inst_interactive_predictor.model.sam_mask_decoder.conv_s0(
                    sam2_backbone_out["backbone_fpn"][0]
                )
            )
            sam2_backbone_out["backbone_fpn"][1] = (
                self.model.inst_interactive_predictor.model.sam_mask_decoder.conv_s1(
                    sam2_backbone_out["backbone_fpn"][1]
                )
            )
        return state

    @torch.inference_mode()
    def set_image_batch(self, images: List[np.ndarray], state=None):
        """Sets the image batch on which we want to do predictions."""
        if state is None:
            state = {}

        if not isinstance(images, list):
            raise ValueError("Images must be a list of PIL images or tensors")
        assert len(images) > 0, "Images list must not be empty"
        assert isinstance(
            images[0], PIL.Image.Image
        ), "Images must be a list of PIL images"

        state["original_heights"] = [image.height for image in images]
        state["original_widths"] = [image.width for image in images]

        images = [
            self.transform(v2.functional.to_image(image).to(self.device))
            for image in images
        ]
        images = torch.stack(images, dim=0)
        state["backbone_out"] = self._forward_image(images)
        inst_interactivity_en = self.model.inst_interactive_predictor is not None
        if inst_interactivity_en and "sam2_backbone_out" in state["backbone_out"]:
            sam2_backbone_out = state["backbone_out"]["sam2_backbone_out"]
            sam2_backbone_out["backbone_fpn"][0] = (
                self.model.inst_interactive_predictor.model.sam_mask_decoder.conv_s0(
                    sam2_backbone_out["backbone_fpn"][0]
                )
            )
            sam2_backbone_out["backbone_fpn"][1] = (
                self.model.inst_interactive_predictor.model.sam_mask_decoder.conv_s1(
                    sam2_backbone_out["backbone_fpn"][1]
                )
            )
        return state

    @torch.inference_mode()
    def set_text_prompt(self, prompt: str, state: Dict, *, return_masks=True, prune_masks=False):
        """Sets the text prompt and run the inference"""

        if "backbone_out" not in state:
            raise ValueError("You must call set_image before set_text_prompt")

        text_outputs = self._encode_text(prompt)
        # will erase the previous text prompt if any
        state["backbone_out"].update(text_outputs)
        if "geometric_prompt" not in state:
            state["geometric_prompt"] = self.model._get_dummy_prompt()

        return self._forward_grounding(state, return_masks=return_masks, prune_masks=prune_masks)

    @torch.inference_mode()
    def set_text_prompt_batch(self, prompt: str, state: Dict, *, return_masks=True):
        """Ground one text prompt on every image in a prepared image batch.

        Return one state per image, with boxes and masks in original image
        coordinates. Full masks and detection-only mode are supported.
        """
        if "backbone_out" not in state or "original_heights" not in state:
            raise ValueError("You must call set_image_batch before set_text_prompt_batch")
        heights = state["original_heights"]
        widths = state["original_widths"]
        count = len(heights)
        if count != len(widths) or count == 0:
            raise ValueError("Invalid image batch dimensions")

        # Use one text embedding for all images. Each image gets an independent
        # query and geometric prompt; no prompt or result state is shared.
        backbone_out = dict(state["backbone_out"])
        backbone_out.update(self._encode_text(prompt))
        find_stage = FindStage(
            img_ids=torch.arange(count, device=self.device, dtype=torch.long),
            text_ids=torch.zeros(count, device=self.device, dtype=torch.long),
            input_boxes=None,
            input_boxes_mask=None,
            input_boxes_label=None,
            input_points=None,
            input_points_mask=None,
        )
        options = {} if return_masks else {"return_masks": False}
        outputs = self.model.forward_grounding(
            backbone_out=backbone_out,
            find_input=find_stage,
            geometric_prompt=self.model._get_dummy_prompt(num_prompts=count),
            find_target=None,
            **options,
        )

        # Each image can have a different aspect ratio, size and number of
        # accepted queries. Only the model forward pass is batched.
        keys = ["pred_logits", "presence_logit_dec", "pred_boxes"]
        if return_masks:
            keys.append("pred_masks")
        results = []
        for index, (height, width) in enumerate(zip(heights, widths, strict=True)):
            per_image = {key: outputs[key][index:index + 1] for key in keys}
            results.append(self._postprocess_grounding(
                {"original_height": height, "original_width": width},
                per_image, return_masks=return_masks, prune_masks=False,
            ))
        return results

    def clear_text_cache(self):
        """Clear cached text embeddings after changing model weights or precision."""
        self._text_cache.clear()

    def _encode_text(self, prompt):
        # Only reuse embeddings for an eval-mode model with a fixed device/dtype.
        # Autocast changes numerical behavior, so bypass the cache in that mode.
        device_type = torch.device(self.device).type
        if (not self.text_cache_size or self.model.training
                or torch.is_autocast_enabled(device_type)):
            return self.model.backbone.forward_text([prompt], device=self.device)
        if prompt in self._text_cache:
            self._text_cache.move_to_end(prompt)
            return self._text_cache[prompt]
        outputs = self.model.backbone.forward_text([prompt], device=self.device)
        self._text_cache[prompt] = outputs
        if len(self._text_cache) > self.text_cache_size:
            self._text_cache.popitem(last=False)
        return outputs

    @torch.inference_mode()
    def add_geometric_prompt(self, box: List, label: bool, state: Dict):
        """Adds a box prompt and run the inference.
        The image needs to be set, but not necessarily the text prompt.
        The box is assumed to be in [center_x, center_y, width, height] format and normalized in [0, 1] range.
        The label is True for a positive box, False for a negative box.
        """
        if "backbone_out" not in state:
            raise ValueError("You must call set_image before set_text_prompt")

        if "language_features" not in state["backbone_out"]:
            # Looks like we don't have a text prompt yet. This is allowed, but we need to set the text prompt to "visual" for the model to rely only on the geometric prompt
            dummy_text_outputs = self.model.backbone.forward_text(
                ["visual"], device=self.device
            )
            state["backbone_out"].update(dummy_text_outputs)

        if "geometric_prompt" not in state:
            state["geometric_prompt"] = self.model._get_dummy_prompt()

        # adding a batch and sequence dimension
        boxes = torch.tensor(box, device=self.device, dtype=torch.float32).view(1, 1, 4)
        labels = torch.tensor([label], device=self.device, dtype=torch.bool).view(1, 1)
        state["geometric_prompt"].append_boxes(boxes, labels)

        return self._forward_grounding(state)

    def reset_all_prompts(self, state: Dict):
        """Removes all the prompts and results"""
        if "backbone_out" in state:
            backbone_keys_to_del = [
                "language_features",
                "language_mask",
                "language_embeds",
            ]
            for key in backbone_keys_to_del:
                if key in state["backbone_out"]:
                    del state["backbone_out"][key]

        keys_to_del = ["geometric_prompt", "boxes", "masks", "masks_logits", "scores",
                       "_return_masks", "_prune_masks"]
        for key in keys_to_del:
            if key in state:
                del state[key]

    @torch.inference_mode()
    def set_confidence_threshold(self, threshold: float, state=None):
        """Sets the confidence threshold for the masks"""
        self.confidence_threshold = threshold
        if state is not None and "boxes" in state:
            # we need to filter the boxes again
            # In principle we could do this more efficiently since we would only need
            # to rerun the heads. But this is simpler and not too inefficient
            return self._forward_grounding(
                state, return_masks=state.get("_return_masks", True),
                prune_masks=state.get("_prune_masks", False),
            )
        return state

    @torch.inference_mode()
    def _forward_grounding(self, state: Dict, *, return_masks=True, prune_masks=False):
        if prune_masks and not return_masks:
            raise ValueError("prune_masks requires return_masks=True")
        options = {}
        if not return_masks:
            options["return_masks"] = False
        elif prune_masks:
            options["mask_filter_threshold"] = self.confidence_threshold
        outputs = self.model.forward_grounding(
            backbone_out=state["backbone_out"],
            find_input=self.find_stage,
            geometric_prompt=state["geometric_prompt"],
            find_target=None,
            **options,
        )

        return self._postprocess_grounding(
            state, outputs, return_masks=return_masks, prune_masks=prune_masks,
        )

    def _postprocess_grounding(self, state, outputs, *, return_masks, prune_masks):
        """Apply identical per-image selection, pixel geometry and mask resizing."""
        probabilities = detection_probabilities(outputs)
        selected = outputs.get("mask_query_indices")
        if selected is None:
            selected = detection_indices(probabilities, self.confidence_threshold)
        out_probs = probabilities.reshape(-1).index_select(0, selected)
        out_bbox = outputs["pred_boxes"].flatten(0, 1).index_select(0, selected)

        boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)
        img_h, img_w = state["original_height"], state["original_width"]
        scale_fct = boxes.new_tensor([img_w, img_h, img_w, img_h])
        state["boxes"] = boxes * scale_fct[None, :]
        state["scores"] = out_probs
        state["_return_masks"], state["_prune_masks"] = return_masks, prune_masks
        # A state can be reused for a different mode or confidence threshold.
        state.pop("masks_logits", None)
        state.pop("masks", None)
        if not return_masks:
            return state

        if "mask_query_indices" in outputs and selected.numel() == 0:
            state["masks"] = torch.empty(
                (0, 1, img_h, img_w), dtype=torch.bool, device=boxes.device
            )
            if self.retain_mask_logits:
                state["masks_logits"] = boxes.new_empty((0, 1, img_h, img_w))
            return state

        out_masks = outputs["pred_masks"].flatten(0, 1)
        if "mask_query_indices" not in outputs:
            out_masks = out_masks.index_select(0, selected)
        if self.retain_mask_logits:
            # Preserve the original low-level probability output.
            masks = interpolate(
                out_masks.unsqueeze(1), (img_h, img_w),
                mode="bilinear", align_corners=False,
            ).sigmoid_()
            state["masks_logits"] = masks
            state["masks"] = masks > 0.5
        else:
            state["masks"] = resize_binary_masks(out_masks, (img_h, img_w))
        return state
