"""
Visualization utilities for SimpleCNNClassifier
Optional module - requires matplotlib and seaborn
"""

import os
from typing import List, Optional, Dict
import numpy as np

# Optional imports
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

try:
    from sklearn.metrics import confusion_matrix
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None,
    show: bool = False
):
    """
    Plot training history
    
    Args:
        history: Dictionary containing 'train_loss', 'train_acc', 'val_loss', 'val_acc'
        save_path: Path to save the plot
        show: Whether to show the plot
    """
    if not HAS_MATPLOTLIB:
        print("Warning: matplotlib not available, skipping plot_training_history")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Plot loss
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    if 'val_loss' in history and history['val_loss']:
        axes[0].plot(epochs, history['val_loss'], 'r-', label='Val Loss')
    axes[0].set_title('Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot accuracy
    axes[1].plot(epochs, history['train_acc'], 'b-', label='Train Acc')
    if 'val_acc' in history and history['val_acc']:
        axes[1].plot(epochs, history['val_acc'], 'r-', label='Val Acc')
    axes[1].set_title('Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training history plot saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    normalize: bool = True,
    save_path: Optional[str] = None,
    show: bool = False
):
    """
    Plot confusion matrix
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        class_names: List of class names
        normalize: Whether to normalize the confusion matrix
        save_path: Path to save the plot
        show: Whether to show the plot
    """
    if not HAS_MATPLOTLIB or not HAS_SEABORN:
        print("Warning: matplotlib/seaborn not available, skipping plot_confusion_matrix")
        return
    
    # Compute confusion matrix
    if HAS_SKLEARN:
        cm = confusion_matrix(y_true, y_pred)
    else:
        # Simple confusion matrix without sklearn
        num_classes = len(class_names)
        cm = np.zeros((num_classes, num_classes), dtype=int)
        for t, p in zip(y_true, y_pred):
            cm[t, p] += 1
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2%'
        title = 'Normalized Confusion Matrix'
    else:
        fmt = 'd'
        title = 'Confusion Matrix'
    
    # Plot
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax
    )
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title(title)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Confusion matrix plot saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_predictions(
    images: np.ndarray,
    labels: np.ndarray,
    predictions: np.ndarray,
    class_names: List[str],
    num_samples: int = 16,
    save_path: Optional[str] = None,
    show: bool = False
):
    """
    Plot sample predictions
    
    Args:
        images: Image array (N, H, W, C)
        labels: True labels
        predictions: Predicted labels
        class_names: List of class names
        num_samples: Number of samples to plot
        save_path: Path to save the plot
        show: Whether to show the plot
    """
    if not HAS_MATPLOTLIB:
        print("Warning: matplotlib not available, skipping plot_predictions")
        return
    
    num_samples = min(num_samples, len(images))
    rows = int(np.sqrt(num_samples))
    cols = int(np.ceil(num_samples / rows))
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
    axes = axes.flatten() if num_samples > 1 else [axes]
    
    for i in range(num_samples):
        ax = axes[i]
        ax.imshow(images[i])
        
        true_label = class_names[labels[i]]
        pred_label = class_names[predictions[i]]
        is_correct = labels[i] == predictions[i]
        
        color = 'green' if is_correct else 'red'
        ax.set_title(f"True: {true_label}\nPred: {pred_label}", color=color, fontsize=8)
        ax.axis('off')
    
    # Hide unused subplots
    for i in range(num_samples, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Predictions plot saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def save_training_summary(
    history: Dict[str, List[float]],
    best_epoch: int,
    best_val_acc: float,
    save_dir: str
):
    """
    Save training summary to text file
    
    Args:
        history: Training history
        best_epoch: Best epoch number
        best_val_acc: Best validation accuracy
        save_dir: Directory to save summary
    """
    os.makedirs(save_dir, exist_ok=True)
    summary_path = os.path.join(save_dir, 'training_summary.txt')
    
    with open(summary_path, 'w') as f:
        f.write("Training Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Best Epoch: {best_epoch}\n")
        f.write(f"Best Validation Accuracy: {best_val_acc:.2f}%\n\n")
        
        f.write("Epoch-wise Results:\n")
        f.write("-" * 50 + "\n")
        f.write(f"{'Epoch':<8}{'Train Loss':<12}{'Train Acc':<12}{'Val Loss':<12}{'Val Acc':<12}\n")
        f.write("-" * 50 + "\n")
        
        for i in range(len(history['train_loss'])):
            epoch = i + 1
            train_loss = history['train_loss'][i]
            train_acc = history['train_acc'][i]
            val_loss = history['val_loss'][i] if history['val_loss'] else 0
            val_acc = history['val_acc'][i] if history['val_acc'] else 0
            
            f.write(f"{epoch:<8}{train_loss:<12.4f}{train_acc:<12.2f}{val_loss:<12.4f}{val_acc:<12.2f}\n")
    
    print(f"Training summary saved to {summary_path}")
