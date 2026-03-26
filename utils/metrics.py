from typing import List, Tuple, Optional

import torch
import numpy as np

try:
    from sklearn.metrics import confusion_matrix, classification_report
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


def compute_accuracy(predictions: torch.Tensor, labels: torch.Tensor) -> float:
    _, predicted = predictions.max(1)
    correct = predicted.eq(labels).sum().item()
    total = labels.size(0)
    return correct / total


def compute_confusion_matrix(
    y_true: List[int],
    y_pred: List[int],
    class_names: Optional[List[str]] = None,
) -> Tuple[np.ndarray, str]:
    if not SKLEARN_AVAILABLE:
        y_true_arr = np.array(y_true)
        y_pred_arr = np.array(y_pred)
        num_classes = max(max(y_true_arr), max(y_pred_arr)) + 1
        cm = np.zeros((num_classes, num_classes), dtype=np.int64)
        for t, p in zip(y_true_arr, y_pred_arr):
            cm[t, p] += 1
        report = f"Confusion Matrix:\n{cm}\n(sklearn not available for detailed report)"
        return cm, report
    
    cm = confusion_matrix(y_true, y_pred)
    
    if class_names:
        report = classification_report(y_true, y_pred, target_names=class_names)
    else:
        report = classification_report(y_true, y_pred)
    
    return cm, report
