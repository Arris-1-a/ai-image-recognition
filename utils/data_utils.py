"""Data augmentation and preprocessing utilities for image recognition."""

import torch
import torchvision.transforms as T
from PIL import Image
import numpy as np


class ImageAugmenter:
    """Real-time data augmentation pipeline."""

    TRANSFORMS = T.Compose([
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(degrees=15),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        T.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    @classmethod
    def augment(cls, image: Image.Image) -> torch.Tensor:
        return cls.TRANSFORMS(image)

    @classmethod
    def batch_augment(cls, images: list) -> torch.Tensor:
        augmented = [cls.augment(img) for img in images]
        return torch.stack(augmented)


class ImagePreprocessor:
    """Static preprocessing (no randomization)."""

    TRAIN_TRANSFORM = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    VAL_TRANSFORM = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    @classmethod
    def preprocess(cls, image: Image.Image, training: bool = False) -> torch.Tensor:
        transform = cls.TRAIN_TRANSFORM if training else cls.VAL_TRANSFORM
        return transform(image)

    @classmethod
    def resize_crop_center(cls, image: Image.Image, size: int = 640) -> Image.Image:
        w, h = image.size
        min_dim = min(w, h)
        left = (w - min_dim) // 2
        top = (h - min_dim) // 2
        return image.crop((left, top, left + min_dim, top + min_dim)).resize(
            (size, size), Image.Resampling.LANCZOS
        )


def load_image(path: str) -> Image.Image:
    """Safely load an image, converting to RGB."""
    img = Image.open(path).convert('RGB')
    if img.size[0] == 0 or img.size[1] == 0:
        raise ValueError(f"Invalid image dimensions: {path}")
    return img


def save_image(image: Image.Image, path: str) -> None:
    image.save(path)
    print(f"Image saved: {path}")


def images_to_tensor(images: list) -> torch.Tensor:
    """Convert list of PIL Images to a batched tensor."""
    tensors = [T.ToTensor()(img) for img in images]
    return torch.stack(tensors)
