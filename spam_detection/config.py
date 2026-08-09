"""Configuration settings for spam detection system."""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.absolute()
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models" / "trained"
RESULTS_DIR = PROJECT_ROOT / "results"
LOGS_DIR = PROJECT_ROOT / "logs"

# Create directories if they don't exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, RESULTS_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Data settings
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.1
RANDOM_STATE = 42
CV_FOLDS = 5

# Text preprocessing
MIN_WORD_LENGTH = 2
MAX_DF = 0.95  # Ignore terms that appear in more than 95% of documents
MIN_DF = 2     # Ignore terms that appear in less than 2 documents
MAX_FEATURES = 5000  # Maximum number of features for TF-IDF
NGRAM_RANGE = (1, 2)  # Unigrams and bigrams

# Feature extraction
EXTRACT_STATISTICAL_FEATURES = True
EXTRACT_SENTIMENT_FEATURES = True
USE_WORD_EMBEDDINGS = False  # Set to True for Word2Vec/GloVe embeddings
EMBEDDING_DIM = 300

# Model hyperparameters
MODEL_PARAMS = {
    'naive_bayes': {
        'alpha': 1.0,
    },
    'svm': {
        'kernel': 'rbf',
        'C': 1.0,
        'gamma': 'scale',
        'probability': True,
    },
    'random_forest': {
        'n_estimators': 100,
        'max_depth': 20,
        'min_samples_split': 5,
        'min_samples_leaf': 2,
        'random_state': RANDOM_STATE,
    },
    'logistic_regression': {
        'max_iter': 1000,
        'random_state': RANDOM_STATE,
        'solver': 'lbfgs',
    },
    'gradient_boosting': {
        'n_estimators': 100,
        'learning_rate': 0.1,
        'max_depth': 5,
        'random_state': RANDOM_STATE,
    },
}

# Training settings
BATCH_SIZE = 32
EPOCHS = 100
EARLY_STOPPING_PATIENCE = 10

# Evaluation metrics
METRICS = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

# Logging
LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

# Model selection
DEFAULT_MODEL = 'random_forest'
SAVE_MODELS = True
LOAD_PRETRAINED = True

# Prediction threshold
SPAM_THRESHOLD = 0.5  # Probability threshold above which email is classified as spam

# Email spam indicators (keyword-based features)
SPAM_KEYWORDS = [
    'click here', 'limited time', 'act now', 'urgent', 'verify account',
    'confirm identity', 'update payment', 'suspended', 'restricted',
    'free money', 'won', 'congratulations', 'winner', 'claim', 'unsubscribe'
]

# Performance thresholds for acceptable models
MIN_ACCURACY = 0.85
MIN_PRECISION = 0.85
MIN_RECALL = 0.80
