"""
Multi-Spectral MaxViT for EuroSAT classification.

Hybrid CNN-Transformer architecture using timm library.
Note: MaxViT typically requires larger input sizes (224x224).
This implementation adapts it for 64x64 EuroSAT images.
"""

import torch
import torch.nn as nn

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False
    print("⚠ Warning: timm library not installed. MaxViT will not be available.")
    print("Install with: pip install timm")


class MultiSpectralMaxViT(nn.Module):
    """
    MaxViT adapted for multispectral satellite imagery.
    
    Uses timm's MaxViT implementation with modifications for:
    1. Multi-channel input (3 or 13 channels)
    2. Smaller input size (64x64 instead of 224x224)
    3. 10-class output for EuroSAT
    
    Args:
        input_channels (int): Number of input channels (3 or 13)
        num_classes (int): Number of output classes (default: 10)
        pretrained (bool): Use ImageNet pretrained weights (default: True)
        model_name (str): MaxViT variant to use (default: 'maxvit_tiny_tf_224')
    """
    
    def __init__(self, input_channels=3, num_classes=10, pretrained=True,
                 model_name='maxvit_tiny_tf_224'):
        super(MultiSpectralMaxViT, self).__init__()
        
        if not TIMM_AVAILABLE:
            raise ImportError("timm library is required for MaxViT. Install with: pip install timm")
        
        self.input_channels = input_channels
        
        # Load base MaxViT model
        if pretrained and input_channels == 3:
            self.model = timm.create_model(model_name, pretrained=True, num_classes=num_classes)
            print(f"✓ Loaded ImageNet pretrained {model_name}")
        else:
            self.model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
            print(f"ℹ Using random initialization for {model_name}")
        
        # Modify stem (first conv layer) for non-3-channel inputs
        if input_channels != 3:
            # Get the original stem conv layer
            original_stem = self.model.stem[0]  # Typically a Conv2d layer
            
            # Create new stem with adapted channels
            self.model.stem[0] = nn.Conv2d(
                input_channels,
                original_stem.out_channels,
                kernel_size=original_stem.kernel_size,
                stride=original_stem.stride,
                padding=original_stem.padding,
                bias=original_stem.bias is not None
            )
            
            # Initialize weights
            nn.init.kaiming_normal_(self.model.stem[0].weight, mode='fan_out', nonlinearity='relu')
            print(f"✓ Adapted stem for {input_channels} channels")
        
        # Note: MaxViT expects 224x224 input, but will work with 64x64
        # Performance may be suboptimal due to input size mismatch
        print(f"⚠ Note: MaxViT optimized for 224x224, using 64x64 may reduce performance")
    
    def forward(self, x):
        # Optional: Upsample to 224x224 if needed
        # x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        return self.model(x)


class SimplifiedMaxViT(nn.Module):
    """
    Simplified hybrid CNN-Transformer for 64x64 images.
    
    Alternative to full MaxViT for smaller input sizes.
    Combines:
    - CNN backbone for local features
    - Multi-head attention for global features
    - Smaller architecture optimized for 64x64
    
    Args:
        input_channels (int): Number of input channels
        num_classes (int): Number of output classes
    """
    
    def __init__(self, input_channels=3, num_classes=10):
        super(SimplifiedMaxViT, self).__init__()
        
        # CNN Backbone
        self.conv_blocks = nn.Sequential(
            # Block 1: 64 → 32
            nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            # Block 2: 32 → 16
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            # Block 3: 16 → 8
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        
        # Multi-head Self-Attention
        self.attention = nn.MultiheadAttention(
            embed_dim=256,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        # CNN features
        x = self.conv_blocks(x)  # (B, 256, 8, 8)
        
        # Reshape for attention: (B, 256, 8, 8) → (B, 64, 256)
        B, C, H, W = x.shape
        x = x.view(B, C, H * W).permute(0, 2, 1)  # (B, 64, 256)
        
        # Self-attention
        x_attn, _ = self.attention(x, x, x)
        
        # Reshape back: (B, 64, 256) → (B, 256, 8, 8)
        x = x_attn.permute(0, 2, 1).view(B, C, H, W)
        
        # Classify
        x = self.classifier(x)
        
        return x


if __name__ == "__main__":
    print("Testing MaxViT architectures...\n")
    
    # Test SimplifiedMaxViT (always available)
    print("1. SimplifiedMaxViT (Custom hybrid CNN-Transformer):")
    model_simple = SimplifiedMaxViT(input_channels=3, num_classes=10)
    x = torch.randn(2, 3, 64, 64)
    y = model_simple(x)
    print(f"   Input: {x.shape} → Output: {y.shape}")
    
    total_params = sum(p.numel() for p in model_simple.parameters())
    print(f"   Parameters: {total_params:,}")
    
    # Test full MaxViT if timm available
    if TIMM_AVAILABLE:
        print("\n2. MultiSpectralMaxViT (timm-based):")
        try:
            model_maxvit = MultiSpectralMaxViT(input_channels=3, pretrained=False)
            x = torch.randn(2, 3, 64, 64)
            y = model_maxvit(x)
            print(f"   Input: {x.shape} → Output: {y.shape}")
            
            total_params = sum(p.numel() for p in model_maxvit.parameters())
            print(f"   Parameters: {total_params:,}")
        except Exception as e:
            print(f"   ⚠ Error loading MaxViT: {e}")
            print(f"   → Use SimplifiedMaxViT instead")
    else:
        print("\n2. MultiSpectralMaxViT: Not available (timm not installed)")
        print("   → Use SimplifiedMaxViT instead")
