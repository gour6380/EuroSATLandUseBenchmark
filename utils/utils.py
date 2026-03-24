"""
Core utilities for reproducibility, device management, and checkpointing.
"""

import torch
import numpy as np
import random
import os


def set_seed(seed=42):
    """
    Set seed for reproducibility across numpy, torch, and cuda.
    
    Args:
        seed (int): Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Make CUDA operations deterministic (may impact performance)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    # For MPS (Apple Silicon)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device():
    """
    Detect and return the best available device (cuda/mps/cpu).
    
    Returns:
        torch.device: Best available device
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"✓ Using CUDA: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("✓ Using MPS (Apple Silicon)")
    else:
        device = torch.device("cpu")
        print("✓ Using CPU")
    
    return device


def save_checkpoint(model, optimizer, epoch, loss, accuracy, path):
    """
    Save model checkpoint with metadata.
    
    Args:
        model: PyTorch model
        optimizer: PyTorch optimizer
        epoch (int): Current epoch number
        loss (float): Current loss value
        accuracy (float): Current accuracy value
        path (str): Path to save checkpoint
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'accuracy': accuracy
    }
    
    torch.save(checkpoint, path)
    print(f"✓ Checkpoint saved: {path} (Epoch {epoch}, Acc: {accuracy:.2f}%)")


def load_checkpoint(path, model, optimizer=None):
    """
    Load model checkpoint.
    
    Args:
        path (str): Path to checkpoint file
        model: PyTorch model to load weights into
        optimizer: Optional PyTorch optimizer to load state
        
    Returns:
        dict: Checkpoint metadata (epoch, loss, accuracy)
    """
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    print(f"✓ Checkpoint loaded: {path}")
    print(f"  Epoch: {checkpoint['epoch']}, Loss: {checkpoint['loss']:.4f}, Acc: {checkpoint['accuracy']:.2f}%")
    
    return {
        'epoch': checkpoint['epoch'],
        'loss': checkpoint['loss'],
        'accuracy': checkpoint['accuracy']
    }
