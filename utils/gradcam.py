"""
Grad-CAM (Gradient-weighted Class Activation Mapping) for model interpretation.

Visualizes which regions of an image the CNN focuses on for classification.
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import cv2


class GradCAM:
    """
    Grad-CAM implementation for CNNs.
    
    Args:
        model: PyTorch model
        target_layer: Layer to visualize (e.g., model.layer4 for ResNet)
    """
    
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        """Hook to save forward pass activations."""
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        """Hook to save backward pass gradients."""
        self.gradients = grad_output[0].detach()
    
    def forward(self, x):
        """Forward pass."""
        return self.model(x)
    
    def generate_cam(self, class_idx=None):
        """
        Generate Class Activation Map.
        
        Args:
            class_idx (int): Target class index (None for predicted class)
        
        Returns:
            numpy.ndarray: Heatmap (H, W)
        """
        # Get gradients and activations
        gradients = self.gradients  # (B, C, H, W)
        activations = self.activations  # (B, C, H, W)
        
        # Global average pooling on gradients
        weights = gradients.mean(dim=(2, 3), keepdim=True)  # (B, C, 1, 1)
        
        # Weighted combination of activation maps
        cam = (weights * activations).sum(dim=1, keepdim=True)  # (B, 1, H, W)
        
        # Apply ReLU (only positive influences)
        cam = F.relu(cam)
        
        # Normalize to [0, 1]
        cam = cam.squeeze()  # (H, W)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        return cam.cpu().numpy()


def generate_gradcam_heatmap(model, image, target_layer, class_idx=None, device='cpu'):
    """
    Generate Grad-CAM heatmap for a single image.
    
    Args:
        model: Trained model
        image (torch.Tensor): Input image (1, C, H, W) or (C, H, W)
        target_layer: Layer to visualize
        class_idx (int): Target class (None for predicted class)
        device: Device
    
    Returns:
        numpy.ndarray: Heatmap (H, W)
    """
    model.eval()
    
    # Ensure batch dimension
    if image.dim() == 3:
        image = image.unsqueeze(0)
    
    image = image.to(device)
    image.requires_grad = True
    
    # Initialize Grad-CAM
    grad_cam = GradCAM(model, target_layer)
    
    # Forward pass
    output = grad_cam.forward(image)
    
    # Use predicted class if not specified
    if class_idx is None:
        class_idx = output.argmax(dim=1).item()
    
    # Zero gradients
    model.zero_grad()
    
    # Backward pass for target class
    class_score = output[0, class_idx]
    class_score.backward()
    
    # Generate CAM
    heatmap = grad_cam.generate_cam(class_idx)
    
    return heatmap, class_idx


def overlay_heatmap_on_image(image, heatmap, alpha=0.5, colormap=cv2.COLORMAP_JET):
    """
    Overlay Grad-CAM heatmap on original image.
    
    Args:
        image (numpy.ndarray): Original image (H, W, 3) in [0, 1]
        heatmap (numpy.ndarray): Grad-CAM heatmap (H, W) in [0, 1]
        alpha (float): Transparency of heatmap
        colormap: OpenCV colormap
    
    Returns:
        numpy.ndarray: Overlaid image (H, W, 3)
    """
    # Resize heatmap to match image
    h, w = image.shape[:2]
    heatmap = cv2.resize(heatmap, (w, h))
    
    # Apply colormap
    heatmap_colored = cv2.applyColorMap(
        (heatmap * 255).astype(np.uint8), colormap
    )
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB) / 255.0
    
    # Overlay
    overlaid = alpha * heatmap_colored + (1 - alpha) * image
    overlaid = np.clip(overlaid, 0, 1)
    
    return overlaid


def visualize_gradcam(model, image, label, target_layer, class_names, device='cpu'):
    """
    Create Grad-CAM visualization with original image, heatmap, and overlay.
    
    Args:
        model: Trained model
        image (torch.Tensor): Input image (C, H, W)
        label (int): True label
        target_layer: Layer to visualize
        class_names (list): List of class names
        device: Device
    
    Returns:
        matplotlib.figure.Figure: Visualization figure
    """
    # Generate heatmap
    heatmap, pred_class = generate_gradcam_heatmap(
        model, image, target_layer, device=device
    )
    
    # Convert image to numpy for visualization
    image_np = image.permute(1, 2, 0).cpu().numpy()
    
    # Denormalize if needed (assuming [-1, 1] normalization)
    image_np = (image_np + 1) / 2  # [-1, 1] → [0, 1]
    image_np = np.clip(image_np, 0, 1)
    
    # Handle RGB extraction for multispectral
    if image_np.shape[2] > 3:
        # RGB channels (assuming bands 4,3,2 are RGB)
        image_np = image_np[:, :, [3, 2, 1]]
    
    # Overlay heatmap
    overlaid = overlay_heatmap_on_image(image_np, heatmap, alpha=0.4)
    
    # Create visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(image_np)
    axes[0].set_title(f'Original Image\nTrue: {class_names[label]}')
    axes[0].axis('off')
    
    # Heatmap
    axes[1].imshow(heatmap, cmap='jet')
    axes[1].set_title(f'Grad-CAM Heatmap\nPred: {class_names[pred_class]}')
    axes[1].axis('off')
    
    # Overlay
    axes[2].imshow(overlaid)
    axes[2].set_title('Grad-CAM Overlay\n(Where model looks)')
    axes[2].axis('off')
    
    plt.tight_layout()
    
    return fig


def batch_gradcam_visualization(model, dataloader, target_layer, class_names, 
                                 device='cpu', num_samples=10, save_path=None):
    """
    Generate Grad-CAM visualizations for multiple samples.
    
    Args:
        model: Trained model
        dataloader: Data loader
        target_layer: Layer to visualize
        class_names (list): List of class names
        device: Device
        num_samples (int): Number of samples to visualize
        save_path (str): Optional path to save figures
    
    Returns:
        list: List of figures
    """
    model.eval()
    
    figures = []
    samples_processed = 0
    
    for images, labels in dataloader:
        for i in range(images.size(0)):
            if samples_processed >= num_samples:
                break
            
            image = images[i]
            label = labels[i].item()
            
            fig = visualize_gradcam(
                model, image, label, target_layer, class_names, device
            )
            
            if save_path:
                fig.savefig(f"{save_path}/gradcam_sample_{samples_processed}.png", 
                           dpi=150, bbox_inches='tight')
            
            figures.append(fig)
            samples_processed += 1
        
        if samples_processed >= num_samples:
            break
    
    return figures


if __name__ == "__main__":
    print("Grad-CAM Visualization Utilities")
    print("=" * 60)
    print("\nFeatures:")
    print("  - GradCAM class for flexible visualization")
    print("  - generate_gradcam_heatmap(): Single image heatmap")
    print("  - visualize_gradcam(): Complete visualization")
    print("  - batch_gradcam_visualization(): Multiple samples")
    print("\nUsage:")
    print("  from utils.gradcam import visualize_gradcam")
    print("  fig = visualize_gradcam(model, image, label, model.layer4, class_names)")
