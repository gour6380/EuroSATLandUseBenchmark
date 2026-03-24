"""
Error analysis utilities for model evaluation.

Provides tools to identify misclassifications, analyze confusion patterns,
and visualize failure cases.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from collections import defaultdict
from tqdm import tqdm


def get_misclassified_samples(model, dataloader, device, max_samples=None):
    """
    Identify all misclassified samples.
    
    Args:
        model: Trained model
        dataloader: Data loader
        device: Device
        max_samples (int): Maximum number to collect (None for all)
    
    Returns:
        dict: Misclassified samples with metadata
    """
    model.eval()
    
    misclassified = {
        'images': [],
        'true_labels': [],
        'pred_labels': [],
        'confidences': [],
        'indices': []
    }
    
    sample_idx = 0
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Finding misclassifications"):
            outputs = model(images.to(device))
            probs = torch.softmax(outputs, dim=1)
            confidences, predictions = torch.max(probs, dim=1)
            
            # Find misclassified
            incorrect_mask = (predictions.cpu() != labels)
            
            if incorrect_mask.any():
                incorrect_indices = incorrect_mask.nonzero(as_tuple=True)[0]
                
                for idx in incorrect_indices:
                    if max_samples and len(misclassified['images']) >= max_samples:
                        return misclassified
                    
                    misclassified['images'].append(images[idx].cpu())
                    misclassified['true_labels'].append(labels[idx].item())
                    misclassified['pred_labels'].append(predictions[idx].cpu().item())
                    misclassified['confidences'].append(confidences[idx].cpu().item())
                    misclassified['indices'].append(sample_idx + idx.item())
            
            sample_idx += len(labels)
    
    return misclassified


def analyze_confusion_patterns(y_true, y_pred, class_names):
    """
    Analyze which classes are most confused with each other.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names (list): Class names
    
    Returns:
        dict: Confusion analysis
    """
    cm = confusion_matrix(y_true, y_pred)
    
    # Find top confusion pairs (excluding diagonal)
    num_classes = len(class_names)
    confusion_pairs = []
    
    for i in range(num_classes):
        for j in range(num_classes):
            if i != j and cm[i, j] > 0:
                confusion_pairs.append({
                    'true_class': class_names[i],
                    'pred_class': class_names[j],
                    'count': cm[i, j],
                    'true_idx': i,
                    'pred_idx': j
                })
    
    # Sort by count
    confusion_pairs.sort(key=lambda x: x['count'], reverse=True)
    
    return {
        'confusion_matrix': cm,
        'confusion_pairs': confusion_pairs,
        'top_10_pairs': confusion_pairs[:10]
    }


def visualize_confusion_matrix(cm, class_names, save_path=None):
    """
    Create enhanced confusion matrix visualization.
    
    Args:
        cm: Confusion matrix
        class_names (list): Class names
        save_path (str): Optional save path
    
    Returns:
        matplotlib.figure.Figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
    
    # Absolute counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                ax=ax1, cbar_kws={'label': 'Count'})
    ax1.set_title('Confusion Matrix (Counts)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('True Label', fontsize=12)
    ax1.set_xlabel('Predicted Label', fontsize=12)
    plt.setp(ax1.get_xticklabels(), rotation=45, ha='right')
    plt.setp(ax1.get_yticklabels(), rotation=0)
    
    # Normalized (percentages)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    sns.heatmap(cm_norm, annot=True, fmt='.1f', cmap='RdYlGn_r',
                xticklabels=class_names, yticklabels=class_names,
                ax=ax2, cbar_kws={'label': 'Percentage (%)'}, vmin=0, vmax=100)
    ax2.set_title('Confusion Matrix (Normalized %)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('True Label', fontsize=12)
    ax2.set_xlabel('Predicted Label', fontsize=12)
    plt.setp(ax2.get_xticklabels(), rotation=45, ha='right')
    plt.setp(ax2.get_yticklabels(), rotation=0)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def visualize_misclassified_samples(misclassified, class_names, num_samples=16, 
                                     save_path=None):
    """
    Visualize misclassified samples in a grid.
    
    Args:
        misclassified (dict): Misclassified samples from get_misclassified_samples()
        class_names (list): Class names
        num_samples (int): Number of samples to show
        save_path (str): Optional save path
    
    Returns:
        matplotlib.figure.Figure
    """
    num_samples = min(num_samples, len(misclassified['images']))
    rows = int(np.sqrt(num_samples))
    cols = int(np.ceil(num_samples / rows))
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = axes.flatten() if num_samples > 1 else [axes]
    
    for idx in range(num_samples):
        img = misclassified['images'][idx]
        true_label = misclassified['true_labels'][idx]
        pred_label = misclassified['pred_labels'][idx]
        confidence = misclassified['confidences'][idx]
        
        # Convert to displayable format
        img_np = img.permute(1, 2, 0).numpy()
        
        # Denormalize (assuming mean=0.5, std=0.5)
        img_np = (img_np + 1) / 2
        img_np = np.clip(img_np, 0, 1)
        
        # Extract RGB if multispectral
        if img_np.shape[2] > 3:
            img_np = img_np[:, :, [3, 2, 1]]  # Bands 4,3,2 = RGB
        
        axes[idx].imshow(img_np)
        axes[idx].set_title(
            f'True: {class_names[true_label]}\n'
            f'Pred: {class_names[pred_label]} ({confidence:.1%})',
            fontsize=9, color='red'
        )
        axes[idx].axis('off')
    
    # Hide unused subplots
    for idx in range(num_samples, len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('Misclassified Samples', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def generate_error_analysis_report(model, dataloader, device, class_names):
    """
    Generate comprehensive error analysis report.
    
    Args:
        model: Trained model
        dataloader: Data loader
        device: Device
        class_names (list): Class names
    
    Returns:
        dict: Complete error analysis
    """
    print("Generating error analysis report...")
    print("=" * 60)
    
    # Get predictions
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluating"):
            outputs = model(images.to(device))
            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)
            
            all_preds.append(preds.cpu())
            all_labels.append(labels)
            all_probs.append(probs.cpu())
    
    y_pred = torch.cat(all_preds).numpy()
    y_true = torch.cat(all_labels).numpy()
    probs = torch.cat(all_probs).numpy()
    
    # Overall metrics
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    
    accuracy = accuracy_score(y_true, y_pred) * 100
    f1 = f1_score(y_true, y_pred, average='weighted') * 100
    precision = precision_score(y_true, y_pred, average='weighted') * 100
    recall = recall_score(y_true, y_pred, average='weighted') * 100
    
    # Confusion analysis
    confusion_analysis = analyze_confusion_patterns(y_true, y_pred, class_names)
    
    # Per-class accuracy
    class_report = classification_report(y_true, y_pred, target_names=class_names, 
                                        output_dict=True)
    
    # Misclassified samples
    misclassified = get_misclassified_samples(model, dataloader, device, max_samples=100)
    
    print(f"\n{'='*60}")
    print(f"Overall Accuracy: {accuracy:.2f}%")
    print(f"Weighted F1-Score: {f1:.2f}%")
    print(f"Weighted Precision: {precision:.2f}%")
    print(f"Weighted Recall: {recall:.2f}%")
    print(f"\nTotal Misclassifications: {len(misclassified['images'])}")
    print(f"{'='*60}")
    
    print(f"\nTop 5 Confusion Pairs:")
    for i, pair in enumerate(confusion_analysis['top_10_pairs'][:5], 1):
        print(f"{i}. {pair['true_class']} → {pair['pred_class']}: {pair['count']} samples")
    
    return {
        'accuracy': accuracy,
        'f1_score': f1,
        'precision': precision,
        'recall': recall,
        'predictions': y_pred,
        'labels': y_true,
        'probabilities': probs,
        'confusion_analysis': confusion_analysis,
        'class_report': class_report,
        'misclassified': misclassified
    }


if __name__ == "__main__":
    print("Error Analysis Utilities")
    print("=" * 60)
    print("\nFeatures:")
    print("  - get_misclassified_samples(): Find all errors")
    print("  - analyze_confusion_patterns(): Top confusion pairs")
    print("  - visualize_confusion_matrix(): Enhanced CM viz")
    print("  - visualize_misclassified_samples(): Show errors")
    print("  - generate_error_analysis_report(): Full analysis")
    print("\nUsage:")
    print("  from utils.error_analysis import generate_error_analysis_report")
    print("  report = generate_error_analysis_report(model, test_loader, device, class_names)")
