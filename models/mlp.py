"""
Multi-Layer Perceptron (MLP) for EuroSAT classification.

Architecture (per proposal):
Input (64×64×C flattened) → FC(256) → ReLU → Dropout(0.3)
→ FC(128) → ReLU → Dropout(0.3) → FC(10)
"""

import torch
import torch.nn as nn


class MLP(nn.Module):
    """
    Simple Multi-Layer Perceptron baseline model.
    
    Args:
        input_channels (int): Number of input channels (3 for RGB/CI/SWIR, 13 for ALL)
        num_classes (int): Number of output classes (default: 10)
        image_size (int): Input image size (default: 64)
    """
    
    def __init__(self, input_channels=3, num_classes=10, image_size=64):
        super(MLP, self).__init__()
        
        self.input_size = input_channels * image_size * image_size
        
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.input_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        return self.network(x)


if __name__ == "__main__":
    # Test model
    print("Testing MLP architecture...")
    
    # RGB test
    model_rgb = MLP(input_channels=3)
    x_rgb = torch.randn(4, 3, 64, 64)
    y_rgb = model_rgb(x_rgb)
    print(f"RGB Input: {x_rgb.shape} → Output: {y_rgb.shape}")
    
    # ALL bands test
    model_all = MLP(input_channels=13)
    x_all = torch.randn(4, 13, 64, 64)
    y_all = model_all(x_all)
    print(f"ALL Input: {x_all.shape} → Output: {y_all.shape}")
    
    # Parameter count
    total_params_rgb = sum(p.numel() for p in model_rgb.parameters())
    total_params_all = sum(p.numel() for p in model_all.parameters())
    print(f"\nParameters (RGB): {total_params_rgb:,}")
    print(f"Parameters (ALL): {total_params_all:,}")
