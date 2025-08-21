from dataclasses import dataclass
from functools import lru_cache

import torch
import torchvision.transforms.functional as F
from attr import dataclass
from loguru import logger
from PIL.Image import Image
from transformers import (
    AutoImageProcessor,
    Mask2FormerConfig,
    Mask2FormerForUniversalSegmentation,
)


# caching should work with and without stramlit
# lru_cache is safe because models are always the same
@lru_cache(maxsize=1)
def load_models():
    """Return Mask2Former panoptic segmentation fine-tuned on cityscapes data set
    with associated preprocessing and configuration.
    """
    model_processor = AutoImageProcessor.from_pretrained(
        "facebook/mask2former-swin-large-cityscapes-panoptic",
        use_fast=False,  # there does not exist a fast version
    )
    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        "facebook/mask2former-swin-large-cityscapes-panoptic",
    )
    model_config = Mask2FormerConfig.from_pretrained(
        "facebook/mask2former-swin-large-cityscapes-panoptic",
    )
    logger.info(
        "Loaded Mask2Former panoptic segmentation with preprocessing and configuration."
    )
    return model_processor, model, model_config


@dataclass
class SegmentationResult:
    """Objects identified with the panoptic segmentation."""

    object_images: list[Image]
    labels: list[str]
    scores: list[float]


def bounding_box(mask: torch.Tensor) -> tuple[int]:
    """Calculate position of the bounding box given a binary mask."""
    # find the indices of non-zero elements in the mask
    indices = torch.where(mask)
    if len(indices[0]) == 0:
        return None

    x_min = torch.min(indices[1])
    y_min = torch.min(indices[0])
    x_max = torch.max(indices[1])
    y_max = torch.max(indices[0])

    return x_min, y_min, x_max, y_max


def get_labels() -> list[str]:
    """Return class labels which are supported by the panoptic segmentation."""
    _, _, model_config = load_models()
    return list(model_config.id2label.values())


def run_segmentation(
    images: list[Image],
) -> list[SegmentationResult]:
    """Perform the panoptic segmentation on a list of images."""
    model_processor, model, model_config = load_models()
    logger.info(f"Calculate panoptic segmentation of {len(images)} images.")

    inputs = model_processor(images=images, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    model_results = model_processor.post_process_panoptic_segmentation(
        outputs,
        target_sizes=[image.size[::-1] for image in images],
    )

    # postprocessing of the results
    # cut out objects, blacken background
    segmentation_results = []
    for image, result in zip(images, model_results, strict=True):
        cropped_objects = []
        labels = []
        scores = []

        for segmented_object in result["segments_info"]:
            label_id = segmented_object["label_id"]
            label = model_config.id2label[label_id]
            mask = result["segmentation"] == segmented_object["id"]
            image_tensor = F.pil_to_tensor(image)
            cropped_object = image_tensor * mask
            x1, y1, x2, y2 = bounding_box(mask)
            # ensuzre minimum size
            if x2 - x1 < 3 or y2 - y1 < 3:
                continue
            cropped_object = cropped_object[:, y1:y2, x1:x2]
            cropped_object_pil = F.to_pil_image(cropped_object)
            cropped_objects.append(cropped_object_pil)
            labels.append(label)
            scores.append(segmented_object["score"])

        segmentation_results.append(
            SegmentationResult(
                object_images=cropped_objects,
                labels=labels,
                scores=scores,
            )
        )
    return segmentation_results
