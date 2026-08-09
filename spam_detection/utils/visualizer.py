"""Visualization utilities for model evaluation and comparison."""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import logging
from sklearn.metrics import confusion_matrix, roc_curve, auc
import json

import config

logger = logging.getLogger(__name__)
sns.set_style("whitegrid")


class Visualizer:
    """Create visualizations for model evaluation."""

    @staticmethod
    def plot_confusion_matrix(y_true, y_pred, model_name, save_path=None):
        """
        Plot confusion matrix.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name (str): Name of the model
            save_path (str): Path to save the figure
        """
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Non-Spam', 'Spam'],
                    yticklabels=['Non-Spam', 'Spam'])
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {save_path}")
        plt.show()

    @staticmethod
    def plot_roc_curve(y_true, y_pred_proba, model_name, save_path=None):
        """
        Plot ROC curve.

        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            model_name (str): Name of the model
            save_path (str): Path to save the figure
        """
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba[:, 1])
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend(loc="lower right")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"ROC curve saved to {save_path}")
        plt.show()

    @staticmethod
    def plot_model_comparison(metrics_dict, save_path=None):
        """
        Compare performance metrics across models.

        Args:
            metrics_dict (dict): Dictionary of model metrics
            save_path (str): Path to save the figure
        """
        models = list(metrics_dict.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1']

        x = np.arange(len(metrics))
        width = 0.2

        plt.figure(figsize=(12, 6))
        for i, model in enumerate(models):
            values = [metrics_dict[model][metric] for metric in metrics]
            plt.bar(x + i*width, values, width, label=model, alpha=0.8)

        plt.xlabel('Metrics')
        plt.ylabel('Score')
        plt.title('Model Performance Comparison')
        plt.xticks(x + width * 1.5, metrics)
        plt.legend()
        plt.ylim([0, 1])
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Comparison plot saved to {save_path}")
        plt.show()

    @staticmethod
    def plot_feature_importance(feature_importance, top_n=20, save_path=None):
        """
        Plot feature importance.

        Args:
            feature_importance (np.ndarray): Feature importance scores
            top_n (int): Number of top features to display
            save_path (str): Path to save the figure
        """
        indices = np.argsort(feature_importance)[-top_n:]
        importances = feature_importance[indices]

        plt.figure(figsize=(10, 8))
        plt.barh(range(len(indices)), importances, align='center')
        plt.yticks(range(len(indices)), indices)
        plt.xlabel('Feature Importance')
        plt.title(f'Top {top_n} Most Important Features')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Feature importance plot saved to {save_path}")
        plt.show()

    @staticmethod
    def plot_training_history(history_dict, save_path=None):
        """
        Plot training history (if available).

        Args:
            history_dict (dict): Training history dictionary
            save_path (str): Path to save the figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        metrics = ['accuracy', 'precision', 'recall', 'f1']
        for idx, metric in enumerate(metrics):
            ax = axes[idx // 2, idx % 2]
            if metric in history_dict:
                ax.plot(history_dict[metric], marker='o')
                ax.set_title(f'{metric.capitalize()} Over Time')
                ax.set_xlabel('Epoch')
                ax.set_ylabel(metric.capitalize())
                ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Training history plot saved to {save_path}")
        plt.show()
