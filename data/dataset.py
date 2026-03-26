import os
import torch
import torchvision
from torch.utils.data import DataLoader

from .transforms import get_train_transform, get_val_transform


def get_dataloaders(
    dataset_folder: str = "dataset_reduced",
    batch_size: int = 32,
    num_workers: int = 0,
    image_size: int = 224,
    mean: tuple = (0.485, 0.456, 0.406),
    std: tuple = (0.229, 0.224, 0.225),
):
    train_folder = os.path.join(dataset_folder, "train")
    val_folder = os.path.join(dataset_folder, "val")

    train_transform = get_train_transform(image_size, mean, std)
    val_transform = get_val_transform(image_size, mean, std)

    train_dataset = torchvision.datasets.ImageFolder(
        root=train_folder, transform=train_transform
    )
    val_dataset = torchvision.datasets.ImageFolder(
        root=val_folder, transform=val_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, train_dataset.classes


def get_classes(dataset_folder: str = "dataset_reduced"):
    train_folder = os.path.join(dataset_folder, "train")
    train_dataset = torchvision.datasets.ImageFolder(
        root=train_folder, transform=get_val_transform()
    )
    return train_dataset.classes, train_dataset.class_to_idx
