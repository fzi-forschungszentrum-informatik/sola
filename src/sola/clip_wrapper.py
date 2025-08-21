from functools import lru_cache

import numpy as np
import open_clip
import torch
from loguru import logger
from PIL import ImageOps
from PIL.Image import Image

# fix error which occurse when running with steramlit
torch.classes.__path__ = []


# caching should work with and without stramlit
# lru_cache is safe because models are always the same
@lru_cache(maxsize=1)
def load_models():
    """Return CLIP model with associated preprocessing and tokenizer."""
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32",
        pretrained="laion2b_s34b_b79k",
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")

    logger.info("Loaded CLIP  with associated preprocessing and tokenizer.")
    return model, preprocess, tokenizer


def pad_to_square(image: Image) -> Image:
    """Square image using the longer edge and pad with black."""
    width, height = image.size
    new_size = max(width, height)
    padding_width = (new_size - width) // 2
    padding_height = (new_size - height) // 2
    # support gray scale images
    padding_color = 0 if image.mode in ["L", "1"] else (0, 0, 0)
    padded_image = ImageOps.expand(
        image,
        border=(padding_width, padding_height),
        fill=padding_color,
    )
    return padded_image


def images2vec(images: list[Image]) -> np.array:
    """Return CLIP vector representations of a list of images."""
    model, preprocess, _ = load_models()
    logger.info(f"Calculate CLIP vector representation of {len(images)} images.")
    images = [preprocess(pad_to_square(image)) for image in images]
    with torch.no_grad():
        batch_images = torch.stack(images)
        image_features = model.encode_image(batch_images)
        image_features /= image_features.norm(dim=-1, keepdim=True)
        image_features = image_features.numpy()
    return image_features


def text2vec(text: str) -> np.array:
    """Return CLIP vector representations of a string."""
    model, _, tokenizer = load_models()

    text = tokenizer([text])
    with torch.no_grad():
        text_features = model.encode_text(text)
        text_features /= text_features.norm(dim=-1, keepdim=True)
    return text_features[0].numpy()
