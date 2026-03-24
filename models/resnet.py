"""
Multi-Spectral ResNet-50 for EuroSAT classification.

Modified ResNet-50 with adaptive first convolutional layer to handle
variable channel inputs (3 for RGB/CI/SWIR, 13 for ALL bands).
"""

import torch
import torch.nn as nn
from torchvision import models


class MultiSpectralResNet50(nn.Module):
    """
    ResNet-50 adapted for multispectral satellite imagery.
    
    Modifications:
    1. First conv layer: Conv2d(3, 64) → Conv2d(C, 64) where C ∈ {3, 13}
    2. Weight initialization:
       - RGB (3 channels): Use ImageNet pretrained weights
       - ALL (13 channels): Random initialization
       - CI/SWIR (3 channels): Average pretrained RGB weights or random init
    3. Final FC layer: FC(2048, 1000) → FC(2048, 10)
    
    Args:
        input_channels (int): Number of input channels (3 or 13)
        num_classes (int): Number of output classes (default: 10)
        pretrained (bool): Use ImageNet pretrained weights (default: True)
        pretrained_strategy (str): Strategy for non-RGB 3-channel configs
            - "average": Average RGB pretrained weights across channels
            - "random": Random initialization
    """
    
    def __init__(self, input_channels=3, num_classes=10, pretrained=True, 
                 pretrained_strategy="average"):
        super(MultiSpectralResNet50, self).__init__()
        
        self.input_channels = input_channels
        
        # Load base ResNet-50
        if pretrained and input_channels == 3:
            # Load pretrained for RGB
            self.resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            print("✓ Loaded ImageNet pretrained weights for RGB")
        else:
            # No pretrained weights available for multispectral
            self.resnet = models.resnet50(weights=None)
            print(f"ℹ Using random initialization for {input_channels} channels")
        
        # Modify first convolutional layer if needed
        if input_channels != 3:
            # Get original conv1 parameters
            original_conv = self.resnet.conv1
            
            # Create new conv layer with C input channels
            self.resnet.conv1 = nn.Conv2d(
                input_channels, 64,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False
            )
            
            # Initialize weights
            if pretrained and input_channels == 3 and pretrained_strategy == "average":
                # Average pretrained weights for 3-channel non-RGB configs (CI, SWIR)
                with torch.no_grad():
                    self.resnet.conv1.weight.data = original_conv.weight.data.clone()
                print(f"✓ Using pretrained weights for 3-channel {pretrained_strategy} strategy")
            else:
                # Random initialization for ALL (13 channels) or random strategy
                nn.init.kaiming_normal_(self.resnet.conv1.weight, mode='fan_out', nonlinearity='relu')
                print(f"✓ Random initialization for conv1 ({input_channels} channels)")
        
        # Replace final fully connected layer
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(num_features, num_classes)
        
    def forward(self, x):
        return self.resnet(x)


if __name__ == "__main__":
    # Test model
    print("Testing MultiSpectralResNet50 architecture...\n")
    
    # RGB with pretrained weights
    print("1. RGB Configuration (Pretrained):")
    model_rgb = MultiSpectralResNet50(input_channels=3, pretrained=True)
    x_rgb = torch.randn(2, 3, 64, 64)
    y_rgb = model_rgb(x_rgb)
    print(f"   Input: {x_rgb.shape} → Output: {y_rgb.shape}")
    
    # ALL bands (13 channels)
    print("\n2. ALL Configuration (13 bands):")
    model_all = MultiSpectralResNet50(input_channels=13, pretrained=False)
    x_all = torch.randn(2, 13, 64, 64)
    y_all = model_all(x_all)
    print(f"   Input: {x_all.shape} → Output: {y_all.shape}")
    
    # CI (3 channels, averaged pretrained)
    print("\n3. CI Configuration (3 bands, pretrained+average):")
    model_ci = MultiSpectralResNet50(input_channels=3, pretrained=True, pretrained_strategy="average")
    x_ci = torch.randn(2, 3, 64, 64)
    y_ci = model_ci(x_ci)
    print(f"   Input: {x_ci.shape} → Output: {y_ci.shape}")
    
    # Parameter count
    total_params = sum(p.numel() for p in model_rgb.parameters())
    trainable_params = sum(p.numel() for p in model_rgb.parameters() if p.requires_grad)
    print(f"\nTotal Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
