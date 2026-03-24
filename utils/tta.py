"""
Test-Time Augmentation (TTA) utilities for improving model predictions.

TTA applies multiple augmentations to test images and averages predictions
for more robust results. Expected improvement: 0.3-0.5% accuracy boost.
"""

import torch
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np


def predict_with_tta(model, dataloader, device, num_augmentations=5):
    """
    Predict with Test-Time Augmentation.
    
    Applies random augmentations to each test image and averages predictions.
    
    Args:
        model: Trained PyTorch model
        dataloader: Test data loader
        device: Device to run inference on
        num_augmentations (int): Number of augmented versions per image
    
    Returns:
        tuple: (predictions, labels, confidence_scores)
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_confidences = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="TTA Prediction"):
            batch_size = images.size(0)
            
            # Storage for accumulated predictions
            accumulated_probs = torch.zeros(batch_size, 10).to(device)
            
            # Original prediction
            images_device = images.to(device)
            probs = F.softmax(model(images_device), dim=1)
            accumulated_probs += probs
            
            # Augmented predictions
            for _ in range(num_augmentations - 1):
                # Apply random augmentations
                aug_images = apply_tta_augmentations(images)
                aug_probs = F.softmax(model(aug_images.to(device)), dim=1)
                accumulated_probs += aug_probs
            
            # Average probabilities
            avg_probs = accumulated_probs / num_augmentations
            
            # Get predictions and confidence
            confidences, predictions = torch.max(avg_probs, dim=1)
            
            all_preds.append(predictions.cpu())
            all_labels.append(labels)
            all_confidences.append(confidences.cpu())
    
    return (
        torch.cat(all_preds),
        torch.cat(all_labels),
        torch.cat(all_confidences)
    )


def apply_tta_augmentations(images):
    """
    Apply random augmentations for TTA.
    
    Augmentations:
    - Random horizontal flip (50%)
    - Random vertical flip (50%)
    - Random 90-degree rotation (0°, 90°, 180°, 270°)
    
    Args:
        images (torch.Tensor): Batch of images (B, C, H, W)
    
    Returns:
        torch.Tensor: Augmented images
    """
    batch_size = images.size(0)
    aug_images = images.clone()
    
    for i in range(batch_size):
        img = aug_images[i]
        
        # Random horizontal flip
        if torch.rand(1) > 0.5:
            img = torch.flip(img, dims=[2])  # Flip width dimension
        
        # Random vertical flip
        if torch.rand(1) > 0.5:
            img = torch.flip(img, dims=[1])  # Flip height dimension
        
        # Random 90-degree rotation
        k = torch.randint(0, 4, (1,)).item()  # 0, 1, 2, or 3
        if k > 0:
            img = torch.rot90(img, k=k, dims=[1, 2])
        
        aug_images[i] = img
    
    return aug_images


def evaluate_with_tta(model, dataloader, device, num_augmentations=5):
    """
    Evaluate model with TTA and return comprehensive metrics.
    
    Args:
        model: Trained model
        dataloader: Test dataloader
        device: Device
        num_augmentations (int): Number of augmentations
    
    Returns:
        dict: Metrics including accuracy, F1, per-class accuracy
    """
    from sklearn.metrics import accuracy_score, f1_score, classification_report
    
    predictions, labels, confidences = predict_with_tta(
        model, dataloader, device, num_augmentations
    )
    
    # Convert to numpy
    y_true = labels.numpy()
    y_pred = predictions.numpy()
    conf_scores = confidences.numpy()
    
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred) * 100
    f1 = f1_score(y_true, y_pred, average='weighted') * 100
    
    # Per-class accuracy
    class_names = [
        "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
        "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"
    ]
    
    class_report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True
    )
    
    return {
        'accuracy': accuracy,
        'f1_score': f1,
        'predictions': y_pred,
        'labels': y_true,
        'confidences': conf_scores,
        'class_report': class_report
    }


def compare_tta_vs_standard(model, dataloader, device, num_augmentations=5):
    """
    Compare TTA predictions vs. standard predictions.
    
    Args:
        model: Trained model
        dataloader: Test dataloader
        device: Device
        num_augmentations (int): Number of TTA augmentations
    
    Returns:
        dict: Comparison results
    """
    from sklearn.metrics import accuracy_score
    
    print("Evaluating with standard inference...")
    model.eval()
    standard_preds = []
    labels_list = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Standard Prediction"):
            outputs = model(images.to(device))
            preds = outputs.argmax(dim=1).cpu()
            standard_preds.append(preds)
            labels_list.append(labels)
    
    standard_preds = torch.cat(standard_preds).numpy()
    labels_np = torch.cat(labels_list).numpy()
    standard_acc = accuracy_score(labels_np, standard_preds) * 100
    
    print(f"\nStandard Accuracy: {standard_acc:.2f}%")
    
    print(f"\nEvaluating with TTA ({num_augmentations} augmentations)...")
    tta_results = evaluate_with_tta(model, dataloader, device, num_augmentations)
    
    print(f"TTA Accuracy: {tta_results['accuracy']:.2f}%")
    print(f"TTA F1-Score: {tta_results['f1_score']:.2f}%")
    
    improvement = tta_results['accuracy'] - standard_acc
    print(f"\n{'='*60}")
    print(f"TTA Improvement: +{improvement:.2f}%")
    print(f"{'='*60}")
    
    return {
        'standard_accuracy': standard_acc,
        'tta_accuracy': tta_results['accuracy'],
        'tta_f1': tta_results['f1_score'],
        'improvement': improvement,
        'tta_results': tta_results
    }


if __name__ == "__main__":
    print("Test-Time Augmentation (TTA) Utilities")
    print("=" * 60)
    print("\nFeatures:")
    print("  - predict_with_tta(): Apply TTA for predictions")
    print("  - evaluate_with_tta(): Get comprehensive TTA metrics")
    print("  - compare_tta_vs_standard(): Compare TTA vs. standard")
    print("\nExpected improvement: +0.3-0.5% accuracy")
    print("\nUsage:")
    print("  from utils.tta import compare_tta_vs_standard")
    print("  results = compare_tta_vs_standard(model, test_loader, device)")
