"""
Data augmentation and normalization transforms for EuroSAT dataset.
"""

import torch
from torchvision import transforms


def get_baseline_transforms(num_channels=3):
    """
    Get baseline transforms for Phase 1 (MLP and Simple CNN).
    
    Args:
        num_channels (int): Number of input channels (3 for RGB/CI/SWIR, 13 for ALL)
    
    Returns:
        tuple: (train_transform, val_transform)
    """
    # Normalization per channel (compute from training set ideally)
    # Using standard normalization for now
    mean = [0.5] * num_channels
    std = [0.5] * num_channels
    
    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    return train_transform, val_transform


def get_transfer_transforms(num_channels=3):
    """
    Get enhanced transforms for transfer learning (Phase 2).
    
    Includes: RandomHorizontalFlip, RandomVerticalFlip, RandomRotation,
              ColorJitter (RGB only), normalization
    
    Args:
        num_channels (int): Number of input channels
    
    Returns:
        tuple: (train_transform, val_transform)
    """
    # Compute normalization statistics
    mean = [0.5] * num_channels
    std = [0.5] * num_channels
    
    # Build transform list
    train_transform_list = [
        transforms.ToTensor(),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=90),
    ]
    
    # ColorJitter only works for RGB (3 channels)
    # Skip for multispectral data (13 channels)
    if num_channels == 3:
        train_transform_list.append(
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)
        )
    
    # Add normalization
    train_transform_list.append(transforms.Normalize(mean, std))
    
    train_transform = transforms.Compose(train_transform_list)
    
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    
    return train_transform, val_transform


def get_enhanced_transforms(num_channels=3):
    """
    Get enhanced transforms with more aggressive augmentation (Phase 3).
    
    Includes: RandomHorizontalFlip, RandomVerticalFlip, RandomRotation,
              ColorJitter (RGB only), RandomResizedCrop (RGB only), normalization
    
    Args:
        num_channels (int): Number of input channels
    
    Returns:
        tuple: (train_transform, val_transform)
    """
    # Compute normalization statistics
    mean = [0.5] * num_channels
    std = [0.5] * num_channels
    
    # Build transform list
    train_transform_list = [
        transforms.ToTensor(),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=90),
    ]
    
    # ColorJitter and RandomResizedCrop only work for RGB (3 channels)
    # Skip for multispectral data (13 channels)
    if num_channels == 3:
        train_transform_list.extend([
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.RandomResizedCrop(size=64, scale=(0.8, 1.0)),
        ])
    
    # Add normalization
    train_transform_list.append(transforms.Normalize(mean, std))
    
    train_transform = transforms.Compose(train_transform_list)
    
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    
    return train_transform, val_transform
