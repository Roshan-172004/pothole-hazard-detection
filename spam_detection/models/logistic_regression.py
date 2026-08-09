"""Logistic Regression model for spam detection."""

import logging
from sklearn.linear_model import LogisticRegression
import joblib
import config

logger = logging.getLogger(__name__)


class LogisticRegressionModel:
    """Logistic Regression classifier for spam detection."""

    def __init__(self):
        """
        Initialize Logistic Regression model.
        """
        self.model = LogisticRegression(**config.MODEL_PARAMS['logistic_regression'])
        self.is_trained = False

    def train(self, X_train, y_train):
        """
        Train the Logistic Regression model.

        Args:
            X_train: Training features
            y_train: Training labels
        """
        logger.info("Training Logistic Regression model...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        logger.info("Logistic Regression model trained successfully")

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
        return self.model.predict_proba(X)

    def get_coefficients(self):
        """
        Get model coefficients.

        Returns:
            Coefficient array
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before getting coefficients")
        return self.model.coef_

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
