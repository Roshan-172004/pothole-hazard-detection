"""Training script for spam detection models."""

import logging
import argparse
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
import pandas as pd

import config
from preprocessing.text_cleaner import TextCleaner
from preprocessing.feature_extractor import FeatureExtractor
from models.naive_bayes import NaiveBayesModel
from models.svm_model import SVMModel
from models.random_forest import RandomForestModel
from models.logistic_regression import LogisticRegressionModel
from evaluation.metrics import ModelEvaluator

# Setup logging
logging.basicConfig(
    level=config.LOG_LEVEL,
    format=config.LOG_FORMAT,
    handlers=[
        logging.FileHandler(config.LOGS_DIR / 'train.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def load_data(filepath):
    """
    Load dataset from CSV file.

    Args:
        filepath (str): Path to CSV file

    Returns:
        tuple: (texts, labels)
    """
    logger.info(f"Loading data from {filepath}")
    df = pd.read_csv(filepath)
    texts = df['text'].tolist()
    labels = df['label'].tolist()
    logger.info(f"Loaded {len(texts)} samples")
    return texts, labels


def train_model(model, X_train, y_train, X_test, y_test):
    """
    Train and evaluate a single model.

    Args:
        model: Model instance
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels

    Returns:
        dict: Evaluation metrics
    """
    # Train
    model.train(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)

    # Evaluate
    metrics = ModelEvaluator.calculate_metrics(y_test, y_pred, y_pred_proba)

    logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
    logger.info(f"Precision: {metrics['precision']:.4f}")
    logger.info(f"Recall: {metrics['recall']:.4f}")
    logger.info(f"F1-Score: {metrics['f1']:.4f}")

    return metrics


def main(args):
    """
    Main training function.

    Args:
        args: Command line arguments
    """
    logger.info("Starting spam detection model training...")

    # Load data
    texts, labels = load_data(args.data_path)

    # Preprocess text
    logger.info("Preprocessing text...")
    cleaner = TextCleaner()
    processed_texts = [cleaner.process(text) for text in texts]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        processed_texts, labels,
        test_size=args.test_size,
        random_state=config.RANDOM_STATE
    )
    logger.info(f"Train set: {len(X_train)}, Test set: {len(X_test)}")

    # Extract features
    logger.info("Extracting features...")
    feature_extractor = FeatureExtractor()
    feature_extractor.fit(X_train)
    X_train_features = feature_extractor.extract_all_features(X_train)
    X_test_features = feature_extractor.extract_all_features(X_test)

    # Train models
    models = {
        'naive_bayes': NaiveBayesModel(),
        'svm': SVMModel(),
        'random_forest': RandomForestModel(),
        'logistic_regression': LogisticRegressionModel(),
    }

    results = {}
    for model_name, model in models.items():
        if args.model == 'all' or args.model == model_name:
            logger.info(f"\n{'='*50}")
            logger.info(f"Training {model_name}...")
            logger.info(f"{'='*50}")

            metrics = train_model(model, X_train_features, y_train, X_test_features, y_test)
            results[model_name] = metrics

            # Save model
            if config.SAVE_MODELS:
                model_path = config.MODELS_DIR / f"{model_name}.pkl"
                model.save(model_path)

    # Save results
    results_path = config.RESULTS_DIR / 'model_metrics.json'
    ModelEvaluator.save_metrics(results, results_path)

    # Print summary
    logger.info(f"\n{'='*50}")
    logger.info("Training Summary")
    logger.info(f"{'='*50}")
    for model_name, metrics in results.items():
        logger.info(f"\n{model_name}:")
        logger.info(f"  Accuracy:  {metrics['accuracy']:.4f}")
        logger.info(f"  Precision: {metrics['precision']:.4f}")
        logger.info(f"  Recall:    {metrics['recall']:.4f}")
        logger.info(f"  F1-Score:  {metrics['f1']:.4f}")

    logger.info("\nTraining completed successfully!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train spam detection models')
    parser.add_argument('--data_path', type=str, default=str(config.RAW_DATA_DIR / 'emails.csv'),
                        help='Path to training data')
    parser.add_argument('--model', type=str, default='all',
                        choices=['naive_bayes', 'svm', 'random_forest', 'logistic_regression', 'all'],
                        help='Model to train')
    parser.add_argument('--test_size', type=float, default=config.TEST_SIZE,
                        help='Test set size')
    parser.add_argument('--epochs', type=int, default=config.EPOCHS,
                        help='Number of epochs')

    args = parser.parse_args()
    main(args)
