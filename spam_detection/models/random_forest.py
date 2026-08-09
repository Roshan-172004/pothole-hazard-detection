"""Random Forest model for spam detection."""

import logging
from sklearn.ensemble import RandomForestClassifier
import joblib
import config

logger = logging.getLogger(__name__)


class RandomForestModel:
    """Random Forest classifier for spam detection."""

    def __init__(self):
        """
        Initialize Random Forest model.
        """
        self.model = RandomForestClassifier(**config.MODEL_PARAMS['random_forest'])
        self.is_trained = False
        self.feature_importances_ = None

    def train(self, X_train, y_train):
        """
        Train the Random Forest model.

        Args:
            X_train: Training features
            y_train: Training labels
        """
        logger.info("Training Random Forest model...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        self.feature_importances_ = self.model.feature_importances_
        logger.info("Random Forest model trained successfully")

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

    def get_feature_importance(self):
        """
        Get feature importance scores.

        Returns:
            Feature importance array
        """
        if self.feature_importances_ is None:
            raise ValueError("Model must be trained before getting feature importance")
        return self.feature_importances_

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
        self.feature_importances_ = self.model.feature_importances_
        logger.info(f"Model loaded from {filepath}")
