import numpy as np
from sklearn.metrics import (
    confusion_matrix as sk_confusion_matrix,
    classification_report as sk_classification_report,
)


def accuracy(outputs: np.ndarray, targets: np.ndarray) -> float:
    preds = np.argmax(outputs, axis=1)
    return np.sum(preds == targets) / len(targets)


def compute_metrics(y_true: list, y_pred: list, target_names: list = None):
    labels_idxs = list(range(len(target_names))) if target_names else None
    cf = sk_confusion_matrix(y_true, y_pred, labels=labels_idxs)
    cr = sk_classification_report(
        y_true, y_pred, target_names=target_names, output_dict=True
    )
    return cf, cr


def confusion_matrix(y_true: list, y_pred: list, labels: list = None):
    return sk_confusion_matrix(y_true, y_pred, labels=labels)


def classification_report(
    y_true: list, y_pred: list, target_names: list = None, output_dict: bool = False
):
    return sk_classification_report(
        y_true, y_pred, target_names=target_names, output_dict=output_dict
    )
