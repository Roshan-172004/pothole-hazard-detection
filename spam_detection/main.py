"""Main entry point for the spam detection system."""

import logging
import argparse
from pathlib import Path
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
from utils.visualizer import Visualizer
from predict import SpamDetector
import joblib

# Setup logging
logging.basicConfig(
    level=config.LOG_LEVEL,
    format=config.LOG_FORMAT,
    handlers=[
        logging.FileHandler(config.LOGS_DIR / 'main.log'),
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


def train_pipeline(data_path, test_size, visualize):
    """
    Complete training pipeline.

    Args:
        data_path (str): Path to training data
        test_size (float): Test set size
        visualize (bool): Whether to create visualizations
    """
    logger.info("Starting complete spam detection pipeline...\n")

    # ==================== LOAD DATA ====================
    logger.info("[1/5] Loading Data")
    logger.info("="*60)
    texts, labels = load_data(data_path)
    logger.info(f"Total samples: {len(texts)}")
    logger.info(f"Spam samples: {sum(labels)}")
    logger.info(f"Non-spam samples: {len(labels) - sum(labels)}\n")

    # ==================== PREPROCESS ====================
    logger.info("[2/5] Preprocessing Text")
    logger.info("="*60)
    cleaner = TextCleaner()
    processed_texts = [cleaner.process(text) for text in texts]
    logger.info(f"Text preprocessing completed\n")

    # ==================== SPLIT DATA ====================
    logger.info("[3/5] Splitting Data")
    logger.info("="*60)
    X_train, X_test, y_train, y_test = train_test_split(
        processed_texts, labels,
        test_size=test_size,
        random_state=config.RANDOM_STATE
    )
    logger.info(f"Training set: {len(X_train)} samples")
    logger.info(f"Test set: {len(X_test)} samples\n")

    # ==================== EXTRACT FEATURES ====================
    logger.info("[4/5] Extracting Features")
    logger.info("="*60)
    feature_extractor = FeatureExtractor()
    feature_extractor.fit(X_train)
    X_train_features = feature_extractor.extract_all_features(X_train)
    X_test_features = feature_extractor.extract_all_features(X_test)
    logger.info(f"Feature extraction completed\n")

    # Save feature extractor
    fe_path = config.MODELS_DIR / "feature_extractor.pkl"
    joblib.dump(feature_extractor, fe_path)
    logger.info(f"Feature extractor saved to {fe_path}\n")

    # ==================== TRAIN MODELS ====================
    logger.info("[5/5] Training Models")
    logger.info("="*60)

    models_dict = {
        'naive_bayes': NaiveBayesModel(),
        'svm': SVMModel(),
        'random_forest': RandomForestModel(),
        'logistic_regression': LogisticRegressionModel(),
    }

    results = {}
    all_predictions = {}

    for model_name, model in models_dict.items():
        logger.info(f"\nTraining {model_name}...")
        model.train(X_train_features, y_train)

        # Predict
        y_pred = model.predict(X_test_features)
        y_pred_proba = model.predict_proba(X_test_features)
        all_predictions[model_name] = (y_pred, y_pred_proba)

        # Evaluate
        metrics = ModelEvaluator.calculate_metrics(y_test, y_pred, y_pred_proba)
        results[model_name] = metrics

        logger.info(f"  Accuracy:  {metrics['accuracy']:.4f}")
        logger.info(f"  Precision: {metrics['precision']:.4f}")
        logger.info(f"  Recall:    {metrics['recall']:.4f}")
        logger.info(f"  F1-Score:  {metrics['f1']:.4f}")
        logger.info(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")

        # Save model
        if config.SAVE_MODELS:
            model_path = config.MODELS_DIR / f"{model_name}.pkl"
            model.save(model_path)

    # ==================== SAVE RESULTS ====================
    results_path = config.RESULTS_DIR / 'model_metrics.json'
    ModelEvaluator.save_metrics(results, results_path)

    # ==================== VISUALIZATIONS ====================
    if visualize:
        logger.info("\n\nGenerating Visualizations...")
        logger.info("="*60)

        # Model comparison
        comparison_path = config.RESULTS_DIR / 'model_comparison.png'
        Visualizer.plot_model_comparison(results, save_path=str(comparison_path))

        # Confusion matrices
        for model_name, (y_pred, y_pred_proba) in all_predictions.items():
            cm_path = config.RESULTS_DIR / f'confusion_matrix_{model_name}.png'
            Visualizer.plot_confusion_matrix(y_test, y_pred, model_name, save_path=str(cm_path))

        # ROC curves
        for model_name, (y_pred, y_pred_proba) in all_predictions.items():
            roc_path = config.RESULTS_DIR / f'roc_curve_{model_name}.png'
            Visualizer.plot_roc_curve(y_test, y_pred_proba, model_name, save_path=str(roc_path))

        logger.info("Visualizations saved to results/")

    # ==================== SUMMARY ====================
    logger.info("\n\n" + "="*60)
    logger.info("TRAINING SUMMARY")
    logger.info("="*60)
    for model_name, metrics in results.items():
        logger.info(f"\n{model_name.upper()}:")
        logger.info(f"  Accuracy:    {metrics['accuracy']:.4f}")
        logger.info(f"  Precision:   {metrics['precision']:.4f}")
        logger.info(f"  Recall:      {metrics['recall']:.4f}")
        logger.info(f"  F1-Score:    {metrics['f1']:.4f}")
        logger.info(f"  ROC-AUC:     {metrics['roc_auc']:.4f}")
        logger.info(f"  Sensitivity: {metrics['sensitivity']:.4f}")
        logger.info(f"  Specificity: {metrics['specificity']:.4f}")

    # Best model
    best_model = max(results, key=lambda x: results[x]['f1'])
    logger.info(f"\n🏆 Best Model: {best_model} (F1-Score: {results[best_model]['f1']:.4f})")
    logger.info("\n✅ Training completed successfully!")
    logger.info(f"📊 Models saved to: {config.MODELS_DIR}")
    logger.info(f"📈 Results saved to: {config.RESULTS_DIR}")


def predict_email(email_text, model_name):
    """
    Predict if a single email is spam.

    Args:
        email_text (str): Email text
        model_name (str): Model to use
    """
    logger.info(f"\nPredicting with model: {model_name}")
    detector = SpamDetector(model_name=model_name)
    result = detector.predict(email_text)

    print("\n" + "="*60)
    print("SPAM DETECTION RESULT")
    print("="*60)
    print(f"Label:                {result['label']}")
    print(f"Confidence:           {result['confidence']:.2%}")
    print(f"Spam Probability:     {result['spam_probability']:.2%}")
    print(f"Non-Spam Probability: {result['non_spam_probability']:.2%}")
    print(f"Model:                {result['model']}")
    print("="*60 + "\n")


def main():
    """
    Main entry point.
    """
    parser = argparse.ArgumentParser(
        description='Spam Email Detection System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train all models
  python main.py --train --data data/raw/emails.csv

  # Train with visualizations
  python main.py --train --data data/raw/emails.csv --visualize

  # Predict single email
  python main.py --predict "Check out this offer!" --model random_forest

  # Predict batch from file
  python main.py --predict_file data/raw/test_emails.csv --model svm
        """
    )

    # Training arguments
    parser.add_argument('--train', action='store_true',
                        help='Train models')
    parser.add_argument('--data', type=str, default=str(config.RAW_DATA_DIR / 'emails.csv'),
                        help='Path to training data')
    parser.add_argument('--test_size', type=float, default=config.TEST_SIZE,
                        help='Test set size')
    parser.add_argument('--visualize', action='store_true',
                        help='Create visualizations')

    # Prediction arguments
    parser.add_argument('--predict', type=str, default=None,
                        help='Predict single email text')
    parser.add_argument('--predict_file', type=str, default=None,
                        help='Predict from CSV file')
    parser.add_argument('--model', type=str, default=config.DEFAULT_MODEL,
                        choices=['naive_bayes', 'svm', 'random_forest', 'logistic_regression'],
                        help='Model to use')

    args = parser.parse_args()

    if args.train:
        train_pipeline(args.data, args.test_size, args.visualize)
    elif args.predict:
        predict_email(args.predict, args.model)
    elif args.predict_file:
        from predict import SpamDetector
        detector = SpamDetector(model_name=args.model)
        results_df = detector.predict_from_file(args.predict_file)
        print(results_df.to_string())
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
