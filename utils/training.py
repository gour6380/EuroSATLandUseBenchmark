"""
Training, validation, and testing loops with tqdm progress tracking.
"""

import torch
import torch.nn as nn
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import os


def train_epoch(model, train_loader, criterion, optimizer, device, epoch, total_epochs, desc="Training"):
    """
    Train for one epoch with tqdm progress bar.
    
    Args:
        model: PyTorch model
        train_loader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: torch.device
        epoch (int): Current epoch number
        total_epochs (int): Total number of epochs
        desc (str): Description for progress bar
    
    Returns:
        tuple: (avg_loss, accuracy)
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{total_epochs} [{desc}]", leave=False)
    
    for batch_idx, (inputs, labels) in enumerate(pbar):
        inputs, labels = inputs.to(device), labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Calculate accuracy
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        running_loss += loss.item()
        
        # Update progress bar
        avg_loss = running_loss / (batch_idx + 1)
        accuracy = 100.0 * correct / total
        pbar.set_postfix({
            'Loss': f'{avg_loss:.4f}',
            'Acc': f'{accuracy:.2f}%'
        })
    
    final_loss = running_loss / len(train_loader)
    final_accuracy = 100.0 * correct / total
    
    return final_loss, final_accuracy


def validate_epoch(model, val_loader, criterion, device, desc="Validation"):
    """
    Validate for one epoch with tqdm progress bar.
    
    Args:
        model: PyTorch model
        val_loader: Validation data loader
        criterion: Loss function
        device: torch.device
        desc (str): Description for progress bar
    
    Returns:
        tuple: (avg_loss, accuracy)
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(val_loader, desc=f"[{desc}]", leave=False)
    
    with torch.no_grad():
        for batch_idx, (inputs, labels) in enumerate(pbar):
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            running_loss += loss.item()
            
            # Update progress bar
            avg_loss = running_loss / (batch_idx + 1)
            accuracy = 100.0 * correct / total
            pbar.set_postfix({
                'Loss': f'{avg_loss:.4f}',
                'Acc': f'{accuracy:.2f}%'
            })
    
    final_loss = running_loss / len(val_loader)
    final_accuracy = 100.0 * correct / total
    
    return final_loss, final_accuracy


def test_model(model, test_loader, device, num_classes=10):
    """
    Comprehensive testing with metrics calculation.
    
    Args:
        model: PyTorch model
        test_loader: Test data loader
        device: torch.device
        num_classes (int): Number of classes
    
    Returns:
        dict: Dictionary containing accuracy, precision, recall, f1_score, confusion_matrix
    """
    model.eval()
    all_preds = []
    all_labels = []
    
    print("\nEvaluating on test set...")
    pbar = tqdm(test_loader, desc="Testing")
    
    with torch.no_grad():
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds) * 100
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='macro', zero_division=0
    )
    cm = confusion_matrix(all_labels, all_preds)
    
    # Per-class metrics
    precision_per_class, recall_per_class, f1_per_class, _ = precision_recall_fscore_support(
        all_labels, all_preds, average=None, zero_division=0
    )
    
    results = {
        'accuracy': accuracy,
        'precision': precision * 100,
        'recall': recall * 100,
        'f1_score': f1 * 100,
        'confusion_matrix': cm,
        'precision_per_class': precision_per_class * 100,
        'recall_per_class': recall_per_class * 100,
        'f1_per_class': f1_per_class * 100
    }
    
    return results


def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    device,
    epochs=1,
    checkpoint_dir="checkpoints",
    model_name="model",
    patience=10
):
    """
    Full training pipeline with early stopping and checkpointing.
    
    Args:
        model: PyTorch model
        train_loader: Training data loader
        val_loader: Validation data loader
        criterion: Loss function
        optimizer: Optimizer
        scheduler: Learning rate scheduler (optional)
        device: torch.device
        epochs (int): Maximum number of epochs
        checkpoint_dir (str): Directory to save checkpoints (relative to project root)
        model_name (str): Name for checkpoint files
        patience (int): Early stopping patience
    
    Returns:
        tuple: (best_model, history)
            - best_model: Model with best validation accuracy
            - history: Dict with training history
    """
    from .utils import save_checkpoint
    from pathlib import Path
    
    # Ensure checkpoint_dir is relative to project root, not cwd
    # If running from notebooks/, go up one level
    checkpoint_path = Path(checkpoint_dir)
    if not checkpoint_path.is_absolute():
        # If we're in notebooks/ directory, go to parent
        if Path.cwd().name == "notebooks":
            checkpoint_path = Path.cwd().parent / checkpoint_dir
        else:
            checkpoint_path = Path.cwd() / checkpoint_dir
    
    os.makedirs(checkpoint_path, exist_ok=True)
    
    best_val_acc = 0.0
    epochs_no_improve = 0
    best_model_state = None
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}\n")
    
    for epoch in range(1, epochs + 1):
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch, epochs
        )
        
        # Validate
        val_loss, val_acc = validate_epoch(
            model, val_loader, criterion, device
        )
        
        # Update learning rate
        if scheduler is not None:
            scheduler.step()
        
        # Store history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Print epoch summary
        print(f"Epoch {epoch}/{epochs} | "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Check for improvement
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
            epochs_no_improve = 0
            
            # Save checkpoint
            checkpoint_file = checkpoint_path / f"{model_name}_best.pth"
            save_checkpoint(model, optimizer, epoch, val_loss, val_acc, str(checkpoint_file))
        else:
            epochs_no_improve += 1
        
        # Early stopping
        if epochs_no_improve >= patience:
            print(f"\n✓ Early stopping triggered after {epoch} epochs")
            print(f"  Best validation accuracy: {best_val_acc:.2f}%")
            break
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"\n✓ Training complete! Best Val Acc: {best_val_acc:.2f}%")
    
    return model, history
