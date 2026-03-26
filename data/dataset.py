"""
Dataset and DataLoader utilities for SimpleCNNClassifier
"""

import os
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
from typing import Tuple, Optional


# Normalization parameters for ImageNet
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_transforms(
    image_size: int = 224,
    augment: bool = True,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD
) -> transforms.Compose:
    """
    Get transforms for training or validation/test
    
    Args:
        image_size: Target image size
        augment: Whether to apply data augmentation (for training)
        mean: Normalization mean
        std: Normalization std
    
    Returns:
        Composed transforms
    """
    transform_list = [
        transforms.Resize(256),
        transforms.CenterCrop(image_size),
    ]
    
    if augment:
        # Data augmentation for training
        transform_list.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation((-20, 20)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        ])
    
    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    
    return transforms.Compose(transform_list)


def get_dataloaders(
    train_dir: str,
    val_dir: Optional[str] = None,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224,
    augment: bool = True,
    pin_memory: bool = True
) -> Tuple[DataLoader, Optional[DataLoader], list]:
    """
    Create DataLoaders for training and validation
    
    Args:
        train_dir: Path to training dataset directory
        val_dir: Path to validation dataset directory (optional)
        batch_size: Batch size for training
        num_workers: Number of worker processes for data loading
        image_size: Target image size
        augment: Whether to apply data augmentation
        pin_memory: Whether to pin memory for faster GPU transfer
    
    Returns:
        Tuple of (train_dataloader, val_dataloader, classes)
        val_dataloader is None if val_dir is not provided
    """
    # Get transforms
    train_transform = get_transforms(image_size=image_size, augment=augment)
    val_transform = get_transforms(image_size=image_size, augment=False)
    
    # Create datasets
    train_dataset = torchvision.datasets.ImageFolder(
        root=train_dir,
        transform=train_transform
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        drop_last=True
    )
    
    val_loader = None
    if val_dir and os.path.exists(val_dir):
        val_dataset = torchvision.datasets.ImageFolder(
            root=val_dir,
            transform=val_transform
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory and torch.cuda.is_available(),
            drop_last=False
        )
    
    return train_loader, val_loader, train_dataset.classes


def get_test_dataloader(
    test_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224,
    pin_memory: bool = True
) -> Tuple[DataLoader, list]:
    """
    Create DataLoader for testing/inference
    
    Args:
        test_dir: Path to test dataset directory
        batch_size: Batch size
        num_workers: Number of worker processes
        image_size: Target image size
        pin_memory: Whether to pin memory
    
    Returns:
        Tuple of (test_dataloader, classes)
    """
    test_transform = get_transforms(image_size=image_size, augment=False)
    
    test_dataset = torchvision.datasets.ImageFolder(
        root=test_dir,
        transform=test_transform
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        drop_last=False
    )
    
    return test_loader, test_dataset.classes
