"""Support Vector Machine model for spam detection."""

import logging
from sklearn.svm import SVC
import joblib
import config

logger = logging.getLogger(__name__)


class SVMModel:
    """Support Vector Machine classifier for spam detection."""

    def __init__(self):
        """
        Initialize SVM model.
        """
        self.model = SVC(**config.MODEL_PARAMS['svm'])
        self.is_trained = False

    def train(self, X_train, y_train):
        """
        Train the SVM model.

        Args:
            X_train: Training features
            y_train: Training labels
        """
        logger.info("Training SVM model...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        logger.info("SVM model trained successfully")

    def predict(self, X):
        """
        Predict labels for input features.

        Args:
            X: Input features

        Returns:
            Predictions
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        return self.model.predict(X)

    def predict_proba(self, X):
        """
        Predict probability for input features.

        Args:
            X: Input features

        Returns:
            Probability predictions
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        return self.model.decision_function(X)

    def save(self, filepath):
        """
        Save the trained model.

        Args:
            filepath (str): Path to save the model
        """
        joblib.dump(self.model, filepath)
        logger.info(f"Model saved to {filepath}")

    def load(self, filepath):
        """
        Load a trained model.

        Args:
            filepath (str): Path to load the model from
        """
        self.model = joblib.load(filepath)
        self.is_trained = True
        logger.info(f"Model loaded from {filepath}")
