"""Prediction script for spam email classification."""

import logging
import argparse
from pathlib import Path
import numpy as np
import joblib
import pandas as pd

import config
from preprocessing.text_cleaner import TextCleaner
from preprocessing.feature_extractor import FeatureExtractor

# Setup logging
logging.basicConfig(
    level=config.LOG_LEVEL,
    format=config.LOG_FORMAT,
    handlers=[
        logging.FileHandler(config.LOGS_DIR / 'predict.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class SpamDetector:
    """Easy-to-use interface for spam email detection."""

    def __init__(self, model_name='random_forest'):
        """
        Initialize the spam detector.

        Args:
            model_name (str): Name of the model to load
        """
        self.model_name = model_name
        self.model = None
        self.feature_extractor = None
        self.text_cleaner = TextCleaner()
        self.load_model()
        self.load_feature_extractor()

    def load_model(self):
        """
        Load a trained model from disk.
        """
        model_path = config.MODELS_DIR / f"{self.model_name}.pkl"
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found at {model_path}. Train a model first.")
        
        self.model = joblib.load(model_path)
        logger.info(f"Model '{self.model_name}' loaded from {model_path}")

    def load_feature_extractor(self):
        """
        Load the fitted feature extractor from disk.
        """
        fe_path = config.MODELS_DIR / "feature_extractor.pkl"
        if not fe_path.exists():
            raise FileNotFoundError(f"Feature extractor not found at {fe_path}. Train a model first.")
        
        self.feature_extractor = joblib.load(fe_path)
        logger.info(f"Feature extractor loaded from {fe_path}")

    def preprocess_email(self, email_text):
        """
        Preprocess email text.

        Args:
            email_text (str): Raw email text

        Returns:
            str: Preprocessed text
        """
        return self.text_cleaner.process(email_text)

    def extract_features(self, email_text):
        """
        Extract features from email text.

        Args:
            email_text (str): Raw email text

        Returns:
            np.ndarray: Feature vector
        """
        processed_text = self.preprocess_email(email_text)
        features = self.feature_extractor.extract_all_features([processed_text])
        return features

    def predict(self, email_text):
        """
        Predict if an email is spam or not.

        Args:
            email_text (str): Raw email text

        Returns:
            dict: Prediction result with label and confidence
        """
        # Extract features
        features = self.extract_features(email_text)

        # Make prediction
        prediction = self.model.predict(features)[0]
        probabilities = self.model.predict_proba(features)[0]

        # Get confidence
        confidence = max(probabilities)
        spam_probability = probabilities[1]

        result = {
            'is_spam': prediction == 1,
            'prediction': int(prediction),
            'confidence': float(confidence),
            'spam_probability': float(spam_probability),
            'non_spam_probability': float(probabilities[0]),
            'label': 'SPAM' if prediction == 1 else 'NON-SPAM',
            'model': self.model_name
        }

        return result

    def predict_batch(self, emails):
        """
        Predict labels for multiple emails.

        Args:
            emails (list): List of email texts

        Returns:
            list: List of prediction results
        """
        results = []
        for email in emails:
            result = self.predict(email)
            results.append(result)
        return results

    def predict_from_file(self, filepath):
        """
        Predict labels from a CSV file.

        Args:
            filepath (str): Path to CSV file with 'text' column

        Returns:
            pd.DataFrame: DataFrame with predictions
        """
        df = pd.read_csv(filepath)
        predictions = []

        for idx, row in df.iterrows():
            result = self.predict(row['text'])
            predictions.append(result)

        results_df = pd.DataFrame(predictions)
        return results_df


def main(args):
    """
    Main prediction function.

    Args:
        args: Command line arguments
    """
    logger.info(f"Starting spam detection with model: {args.model}")

    # Initialize detector
    detector = SpamDetector(model_name=args.model)

    if args.email:
        # Single email prediction
        logger.info(f"Classifying email: {args.email[:50]}...")
        result = detector.predict(args.email)

        print("\n" + "="*60)
        print("SPAM DETECTION RESULT")
        print("="*60)
        print(f"Label:           {result['label']}")
        print(f"Confidence:      {result['confidence']:.2%}")
        print(f"Spam Probability: {result['spam_probability']:.2%}")
        print(f"Model:           {result['model']}")
        print("="*60 + "\n")

    elif args.file:
        # Batch prediction from file
        logger.info(f"Classifying emails from {args.file}")
        results_df = detector.predict_from_file(args.file)

        # Display results
        print("\n" + "="*80)
        print("BATCH PREDICTION RESULTS")
        print("="*80)
        print(results_df.to_string())
        print("="*80)

        # Save results
        output_path = Path(args.file).stem + "_predictions.csv"
        results_df.to_csv(output_path, index=False)
        logger.info(f"Results saved to {output_path}")
        print(f"\nResults saved to {output_path}\n")

    else:
        # Interactive mode
        print("\nEntering Interactive Mode...")
        print("Type 'quit' to exit\n")

        while True:
            user_input = input("Enter email text: ").strip()
            if user_input.lower() == 'quit':
                print("Exiting...")
                break

            result = detector.predict(user_input)
            print(f"\nPrediction: {result['label']}")
            print(f"Confidence: {result['confidence']:.2%}")
            print(f"Spam Probability: {result['spam_probability']:.2%}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predict spam emails')
    parser.add_argument('--email', type=str, default=None,
                        help='Single email text to classify')
    parser.add_argument('--file', type=str, default=None,
                        help='CSV file with emails to classify (must have "text" column)')
    parser.add_argument('--model', type=str, default=config.DEFAULT_MODEL,
                        choices=['naive_bayes', 'svm', 'random_forest', 'logistic_regression'],
                        help='Model to use for prediction')

    args = parser.parse_args()
    main(args)
