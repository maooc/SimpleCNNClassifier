import os
from typing import Optional, Tuple

import torch
from torch.utils.data import DataLoader
import torchvision

from .transforms import get_train_transform, get_val_transform


def create_dataloaders(
    train_folder: str,
    val_folder: Optional[str] = None,
    batch_size: int = 32,
    num_workers: int = 0,
    image_size: int = 224,
    mean: tuple = (0.485, 0.456, 0.406),
    std: tuple = (0.229, 0.224, 0.225),
) -> Tuple[DataLoader, Optional[DataLoader]]:
    train_dataset = torchvision.datasets.ImageFolder(
        root=train_folder,
        transform=get_train_transform(image_size, mean, std),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    val_loader = None
    if val_folder and os.path.exists(val_folder):
        val_dataset = torchvision.datasets.ImageFolder(
            root=val_folder,
            transform=get_val_transform(image_size, mean, std),
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )

    return train_loader, val_loader


def get_classes(data_folder: str) -> Tuple[list, dict]:
    dataset = torchvision.datasets.ImageFolder(root=data_folder)
    return dataset.classes, dataset.class_to_idx
