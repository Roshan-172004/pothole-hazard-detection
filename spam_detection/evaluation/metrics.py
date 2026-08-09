"""Evaluation metrics for model performance assessment."""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve
)
import logging
import json
from pathlib import Path

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Evaluates model performance using various metrics."""

    @staticmethod
    def calculate_metrics(y_true, y_pred, y_pred_proba=None):
        """
        Calculate comprehensive evaluation metrics.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities

        Returns:
            dict: Dictionary of metrics
        """
        metrics = {}

        # Basic metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
        metrics['f1'] = f1_score(y_true, y_pred, zero_division=0)

        # ROC-AUC
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba[:, 1])
        else:
            metrics['roc_auc'] = None

        # Confusion Matrix
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        metrics['true_negatives'] = int(tn)
        metrics['false_positives'] = int(fp)
        metrics['false_negatives'] = int(fn)
        metrics['true_positives'] = int(tp)

        # Additional metrics
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0

        return metrics

    @staticmethod
    def get_classification_report(y_true, y_pred):
        """
        Get detailed classification report.

        Args:
            y_true: True labels
            y_pred: Predicted labels

        Returns:
            str: Classification report
        """
        return classification_report(y_true, y_pred, target_names=['Non-Spam', 'Spam'])

    @staticmethod
    def get_roc_curve(y_true, y_pred_proba):
        """
        Calculate ROC curve points.

        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities

        Returns:
            tuple: (fpr, tpr, thresholds, auc)
        """
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba[:, 1])
        roc_auc = auc(fpr, tpr)
        return fpr, tpr, thresholds, roc_auc

    @staticmethod
    def get_precision_recall_curve(y_true, y_pred_proba):
        """
        Calculate precision-recall curve points.

        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities

        Returns:
            tuple: (precision, recall, thresholds, auc)
        """
        precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba[:, 1])
        pr_auc = auc(recall, precision)
        return precision, recall, thresholds, pr_auc

    @staticmethod
    def save_metrics(metrics, filepath):
        """
        Save metrics to JSON file.

        Args:
            metrics (dict): Metrics dictionary
            filepath (str): Path to save metrics
        """
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(metrics, f, indent=4)
        logger.info(f"Metrics saved to {filepath}")

    @staticmethod
    def load_metrics(filepath):
        """
        Load metrics from JSON file.

        Args:
            filepath (str): Path to load metrics from

        Returns:
            dict: Metrics dictionary
        """
        with open(filepath, 'r') as f:
            metrics = json.load(f)
        logger.info(f"Metrics loaded from {filepath}")
        return metrics
