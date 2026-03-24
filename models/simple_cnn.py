"""
Simple 3-layer CNN for EuroSAT classification.

Architecture (per proposal):
Conv1: C→32 filters, 3×3, ReLU, BatchNorm, MaxPool
Conv2: 32→64 filters, 3×3, ReLU, BatchNorm, MaxPool
Conv3: 64→128 filters, 3×3, ReLU, BatchNorm, MaxPool
Flatten → FC(256) → Dropout(0.5) → FC(10)
"""

import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    """
    Simple 3-layer Convolutional Neural Network baseline.
    
    Args:
        input_channels (int): Number of input channels (3 for RGB/CI/SWIR, 13 for ALL)
        num_classes (int): Number of output classes (default: 10)
    """
    
    def __init__(self, input_channels=3, num_classes=10):
        super(SimpleCNN, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(2, 2)  # 64→32
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(2, 2)  # 32→16
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),
            nn.MaxPool2d(2, 2)  # 16→8
        )
        
        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.fc(x)
        return x


if __name__ == "__main__":
    # Test model
    print("Testing SimpleCNN architecture...")
    
    # RGB test
    model_rgb = SimpleCNN(input_channels=3)
    x_rgb = torch.randn(4, 3, 64, 64)
    y_rgb = model_rgb(x_rgb)
    print(f"RGB Input: {x_rgb.shape} → Output: {y_rgb.shape}")
    
    # ALL bands test
    model_all = SimpleCNN(input_channels=13)
    x_all = torch.randn(4, 13, 64, 64)
    y_all = model_all(x_all)
    print(f"ALL Input: {x_all.shape} → Output: {y_all.shape}")
    
    # Parameter count
    total_params_rgb = sum(p.numel() for p in model_rgb.parameters())
    total_params_all = sum(p.numel() for p in model_all.parameters())
    print(f"\nParameters (RGB): {total_params_rgb:,}")
    print(f"Parameters (ALL): {total_params_all:,}")
