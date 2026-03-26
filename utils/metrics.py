"""
Metrics utilities for SimpleCNNClassifier
"""

import torch
import numpy as np
from typing import List, Dict, Tuple, Optional

# Optional sklearn import
try:
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        confusion_matrix, classification_report
    )
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


class AverageMeter:
    """Computes and stores the average and current value"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class Accuracy:
    """Calculate accuracy for classification tasks"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.correct = 0
        self.total = 0
    
    def update(self, predictions: torch.Tensor, targets: torch.Tensor):
        """
        Update accuracy
        
        Args:
            predictions: Predicted labels (N,) or logits (N, C)
            targets: Ground truth labels (N,)
        """
        if predictions.dim() > 1:
            predictions = predictions.argmax(dim=1)
        
        self.correct += (predictions == targets).sum().item()
        self.total += targets.size(0)
    
    def compute(self) -> float:
        """Compute accuracy"""
        if self.total == 0:
            return 0.0
        return 100.0 * self.correct / self.total


class ClassificationMetrics:
    """
    Comprehensive classification metrics
    """
    
    def __init__(self, num_classes: int, class_names: Optional[List[str]] = None):
        """
        Args:
            num_classes: Number of classes
            class_names: List of class names
        """
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]
        self.reset()
    
    def reset(self):
        """Reset all metrics"""
        self.all_preds = []
        self.all_targets = []
        self.all_probs = []
    
    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        probabilities: Optional[torch.Tensor] = None
    ):
        """
        Update metrics with batch predictions
        
        Args:
            predictions: Predicted labels or logits
            targets: Ground truth labels
            probabilities: Prediction probabilities (optional)
        """
        if predictions.dim() > 1:
            predictions = predictions.argmax(dim=1)
        
        self.all_preds.extend(predictions.cpu().numpy())
        self.all_targets.extend(targets.cpu().numpy())
        
        if probabilities is not None:
            self.all_probs.extend(probabilities.cpu().numpy())
    
    def compute(self) -> Dict[str, float]:
        """
        Compute all metrics
        
        Returns:
            Dictionary of metrics
        """
        if len(self.all_preds) == 0:
            return {}
        
        y_true = np.array(self.all_targets)
        y_pred = np.array(self.all_preds)
        
        # Basic metrics without sklearn
        accuracy = np.sum(y_true == y_pred) / len(y_true)
        
        metrics = {
            'accuracy': accuracy,
        }
        
        # Extended metrics with sklearn
        if HAS_SKLEARN:
            metrics.update({
                'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
                'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
                'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
                'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
                'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
                'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            })
        
        return metrics
    
    def get_confusion_matrix(self) -> np.ndarray:
        """Get confusion matrix"""
        if len(self.all_preds) == 0:
            return np.zeros((self.num_classes, self.num_classes))
        
        if HAS_SKLEARN:
            return confusion_matrix(
                self.all_targets,
                self.all_preds,
                labels=list(range(self.num_classes))
            )
        else:
            # Simple confusion matrix without sklearn
            cm = np.zeros((self.num_classes, self.num_classes), dtype=int)
            for t, p in zip(self.all_targets, self.all_preds):
                cm[t, p] += 1
            return cm
    
    def get_classification_report(self, output_dict: bool = True):
        """Get detailed classification report"""
        if len(self.all_preds) == 0:
            return "" if not output_dict else {}
        
        if HAS_SKLEARN:
            return classification_report(
                self.all_targets,
                self.all_preds,
                target_names=self.class_names,
                output_dict=output_dict,
                zero_division=0
            )
        else:
            # Simple report without sklearn
            cm = self.get_confusion_matrix()
            report = f"Classification Report (sklearn not available)\n"
            report += f"Accuracy: {self.compute().get('accuracy', 0):.4f}\n\n"
            report += "Confusion Matrix:\n"
            report += str(cm)
            return report if not output_dict else {'accuracy': self.compute().get('accuracy', 0)}
    
    def print_summary(self):
        """Print metrics summary"""
        metrics = self.compute()
        
        print("\n" + "=" * 50)
        print("Classification Metrics Summary")
        print("=" * 50)
        print(f"Accuracy:           {metrics['accuracy']:.4f}")
        
        if HAS_SKLEARN and 'f1_macro' in metrics:
            print(f"Precision (macro):  {metrics['precision_macro']:.4f}")
            print(f"Recall (macro):     {metrics['recall_macro']:.4f}")
            print(f"F1-Score (macro):   {metrics['f1_macro']:.4f}")
        
        print("=" * 50)


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    class_names: Optional[List[str]] = None
) -> Dict[str, float]:
    """
    Calculate classification metrics
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        num_classes: Number of classes
        class_names: List of class names
    
    Returns:
        Dictionary of metrics
    """
    metrics = ClassificationMetrics(num_classes, class_names)
    metrics.all_targets = y_true.tolist()
    metrics.all_preds = y_pred.tolist()
    
    return metrics.compute()


def top_k_accuracy(
    outputs: torch.Tensor,
    targets: torch.Tensor,
    k: int = 5
) -> float:
    """
    Calculate top-k accuracy
    
    Args:
        outputs: Model outputs (logits)
        targets: Ground truth labels
        k: Top-k value
    
    Returns:
        Top-k accuracy
    """
    with torch.no_grad():
        batch_size = targets.size(0)
        _, pred = outputs.topk(k, 1, True, True)
        pred = pred.t()
        correct = pred.eq(targets.view(1, -1).expand_as(pred))
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        return correct_k.mul_(100.0 / batch_size).item()
