"""
EuroSAT dataset loader with balanced sampling for train/val sets.

Dataset location: /Users/biitu/Documents/Code/data/eurosat-dataset/EuroSATallBands
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import rasterio
from pathlib import Path
from collections import defaultdict


# Band configuration mappings
BAND_CONFIGURATIONS = {
    "RGB": [3, 2, 1],           # B04 (Red), B03 (Green), B02 (Blue)
    "ALL": list(range(13)),     # All 13 Sentinel-2 bands
    "CI": [7, 3, 2],            # B08 (NIR), B04 (Red), B03 (Green)
    "SWIR": [12, 11, 7],        # B12, B11, B08
}

# Class names
CLASS_NAMES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"
]


class EuroSATDataset(Dataset):
    """
    EuroSAT dataset with balanced sampling for train/val splits.
    
    Args:
        image_paths (list): List of image file paths
        band_config (str): Band configuration ("RGB", "ALL", "CI", "SWIR")
        transform: Optional transform to apply to images
    """
    
    def __init__(self, image_paths, band_config="RGB", transform=None):
        self.image_paths = image_paths
        self.band_config = band_config
        self.bands = BAND_CONFIGURATIONS[band_config]
        self.transform = transform
        
        # Extract labels from paths (assuming class name is in parent directory)
        self.labels = []
        for path in image_paths:
            class_name = Path(path).parent.name
            self.labels.append(CLASS_NAMES.index(class_name))
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load image with rasterio
        with rasterio.open(img_path) as src:
            # Read selected bands (1-indexed in rasterio, convert from 0-indexed)
            bands_to_read = [b + 1 for b in self.bands]
            img = src.read(bands_to_read)  # Shape: (C, H, W)
        
        # Convert to float32 and normalize to [0, 1]
        img = img.astype(np.float32)
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        
        # Transpose to (H, W, C) for torchvision transforms
        img = np.transpose(img, (1, 2, 0))  # (C, H, W) → (H, W, C)
        
        # Apply transforms if provided (transforms will handle ToTensor conversion)
        if self.transform:
            img = self.transform(img)
        else:
            # If no transform, convert to tensor manually and transpose back to (C, H, W)
            img = torch.from_numpy(img).permute(2, 0, 1)  # (H, W, C) → (C, H, W)
        
        return img, label


def create_balanced_splits(root_dir, seed=42):
    """
    Create balanced train/val splits and imbalanced test split.
    
    Strategy:
    - Find minimum class size (Pasture: 2000)
    - Sample 70% for train, 15% for val from each class (balanced)
    - Remaining goes to test (imbalanced)
    
    Args:
        root_dir (str): Root directory containing class folders
        seed (int): Random seed for reproducibility
    
    Returns:
        tuple: (train_paths, val_paths, test_paths)
    """
    root_path = Path(root_dir)
    np.random.seed(seed)
    
    # Collect all image paths per class
    class_images = defaultdict(list)
    for class_name in CLASS_NAMES:
        class_dir = root_path / class_name
        if class_dir.exists():
            images = list(class_dir.glob("*.tif"))
            class_images[class_name] = [str(p) for p in images]
    
    # Find minimum class size
    min_samples = min(len(paths) for paths in class_images.values())
    print(f"Minimum class size: {min_samples} (using for balanced sampling)")
    
    # Calculate split sizes
    train_size_per_class = int(min_samples * 0.70)  # 1400
    val_size_per_class = int(min_samples * 0.15)    # 300
    
    train_paths = []
    val_paths = []
    test_paths = []
    
    # Create balanced splits
    for class_name in CLASS_NAMES:
        images = class_images[class_name]
        np.random.shuffle(images)
        
        # Balanced sampling
        train_paths.extend(images[:train_size_per_class])
        val_paths.extend(images[train_size_per_class:train_size_per_class +  val_size_per_class])
        test_paths.extend(images[train_size_per_class + val_size_per_class:])
        
        print(f"{class_name}: {len(images)} total → "
              f"Train: {train_size_per_class}, Val: {val_size_per_class}, "
              f"Test: {len(images) - train_size_per_class - val_size_per_class}")
    
    # Shuffle splits
    np.random.shuffle(train_paths)
    np.random.shuffle(val_paths)
    np.random.shuffle(test_paths)
    
    print(f"\nTotal - Train: {len(train_paths)}, Val: {len(val_paths)}, Test: {len(test_paths)}")
    
    return train_paths, val_paths, test_paths

def get_dataloaders(
    root_dir,
    band_config="RGB",
    batch_size=64,
    num_workers=4,
    transform_type="baseline",
    seed=42
):
    """
    Get train, val, and test dataloaders with balanced train/val sets.
    
    Args:
        root_dir (str): Root directory of EuroSAT dataset
        band_config (str): Band configuration ("RGB", "ALL", "CI", "SWIR")
        batch_size (int): Batch size for dataloaders
        num_workers (int): Number of worker processes
        transform_type (str): Type of transforms ("baseline", "transfer", "enhanced")
        seed (int): Random seed for reproducibility
    
    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    # Import transforms
    from .transforms import get_baseline_transforms, get_transfer_transforms, get_enhanced_transforms
    
    # Create balanced splits
    train_paths, val_paths, test_paths = create_balanced_splits(root_dir, seed)
    
    # Get number of channels for normalization
    num_channels = len(BAND_CONFIGURATIONS[band_config])
    
    # Get transforms
    if transform_type == "baseline":
        train_transform, val_transform = get_baseline_transforms(num_channels)
    elif transform_type == "transfer":
        train_transform, val_transform = get_transfer_transforms(num_channels)
    elif transform_type == "enhanced":
        train_transform, val_transform = get_enhanced_transforms(num_channels)
    else:
        raise ValueError(f"Unknown transform_type: {transform_type}")
    
    # Create datasets
    train_dataset = EuroSATDataset(train_paths, band_config, train_transform)
    val_dataset = EuroSATDataset(val_paths, band_config, val_transform)
    test_dataset = EuroSATDataset(test_paths, band_config, val_transform)
    
    # Generator controls shuffle order
    g = torch.Generator()
    g.manual_seed(seed)

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=g,
        num_workers=num_workers,
        pin_memory=num_workers > 0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        generator=g,
        num_workers=num_workers,
        pin_memory=num_workers > 0
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        generator=g,
        num_workers=num_workers,
        pin_memory=num_workers > 0
    )
    
    print(f"\n✓ Dataloaders created:")
    print(f"  Band config: {band_config} ({num_channels} channels)")
    print(f"  Transform type: {transform_type}")
    print(f"  Batch size: {batch_size}")
    
    return train_loader, val_loader, test_loader
