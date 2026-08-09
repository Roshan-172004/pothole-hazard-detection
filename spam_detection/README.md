# Spam Email Detection System

A comprehensive email classification system that uses supervised machine learning algorithms to detect and classify emails as spam or non-spam.

## Project Overview

This project implements a multi-algorithm approach to spam email detection using popular supervised learning models including:
- Naive Bayes
- Support Vector Machine (SVM)
- Random Forest
- Logistic Regression
- Gradient Boosting

## Features

- **Data Preprocessing**: Text cleaning, tokenization, and feature extraction
- **Feature Engineering**: TF-IDF, word embeddings, and statistical features
- **Model Training**: Multiple supervised learning algorithms
- **Model Evaluation**: Cross-validation, ROC-AUC, precision-recall metrics
- **Prediction Pipeline**: Easy-to-use interface for email classification
- **Performance Comparison**: Comprehensive comparison of different models

## Project Structure

```
spam_detection/
├── README.md
├── requirements.txt
├── config.py
├── data/
│   ├── raw/
│   ├── processed/
│   └── datasets.py
├── preprocessing/
│   ├── __init__.py
│   ├── text_cleaner.py
│   └── feature_extractor.py
├── models/
│   ├── __init__.py
│   ├── naive_bayes.py
│   ├── svm_model.py
│   ├── random_forest.py
│   ├── logistic_regression.py
│   └── ensemble.py
├── evaluation/
│   ├── __init__.py
│   └── metrics.py
├── utils/
│   ├── __init__.py
│   └── helpers.py
├── train.py
├── predict.py
└── main.py
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Training Models

```python
python train.py --model all --epochs 100 --test_size 0.2
```

### Making Predictions

```python
python predict.py --email "Your email text here" --model random_forest
```

### Full Pipeline

```python
python main.py
```

## Dataset

The system can work with various spam datasets:
- UCI Machine Learning Repository - Spam Base Dataset
- Enron Email Dataset
- Custom datasets in CSV format

Expected format:
```csv
text,label
"Email content here",0
"Spam email content",1
```

## Model Performance

Typical performance metrics:
- **Naive Bayes**: 95-97% Accuracy
- **SVM**: 96-98% Accuracy
- **Random Forest**: 97-99% Accuracy
- **Logistic Regression**: 95-97% Accuracy
- **Ensemble**: 98-99% Accuracy

## Key Algorithms

### Naive Bayes
Bayesian probability-based classification with strong performance on text data.

### Support Vector Machine (SVM)
Finding optimal hyperplane to separate spam and non-spam emails.

### Random Forest
Ensemble method using multiple decision trees for robust classification.

### Logistic Regression
Statistical approach for binary classification.

### Ensemble Methods
Combining multiple models for improved accuracy.

## Usage Examples

### Basic Email Classification

```python
from spam_detection import SpamDetector

detector = SpamDetector(model='random_forest')
result = detector.predict("Check out this amazing offer!")
print(f"Is Spam: {result['is_spam']}, Confidence: {result['confidence']}")
```

### Batch Processing

```python
emails = [
    "Dear customer, verify your account",
    "Meeting scheduled for tomorrow",
    "CLICK HERE FOR FREE MONEY!!!"
]

results = detector.predict_batch(emails)
for email, result in zip(emails, results):
    print(f"{email}: {result['label']}")
```

## Features Extracted

- Email length
- Number of URLs
- Number of special characters
- Presence of caps lock
- Word frequency (TF-IDF)
- n-grams
- Sentiment analysis
- Domain-based features

## Performance Evaluation

Metrics used:
- **Accuracy**: Overall correctness
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under the receiver operating characteristic curve
- **Confusion Matrix**: Detailed classification breakdown

## Dependencies

- pandas
- numpy
- scikit-learn
- nltk
- scipy
- matplotlib
- seaborn
- joblib

## Configuration

Edit `config.py` to customize:
- Model hyperparameters
- Feature extraction settings
- Train-test split ratio
- Cross-validation folds
- Random seed

## Results and Output

Results are saved in `results/` directory:
- `model_metrics.json` - Performance metrics
- `confusion_matrices.png` - Visualization
- `roc_curves.png` - ROC curves comparison
- `feature_importance.png` - Feature importance plots
- `model_comparison.csv` - Detailed comparison

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Submit a pull request

## Future Improvements

- [ ] Deep learning models (LSTM, BERT)
- [ ] Real-time prediction API
- [ ] Web interface
- [ ] Model explainability (SHAP, LIME)
- [ ] Adversarial robustness
- [ ] Multi-language support
- [ ] Edge deployment optimization

## License

MIT License

## Contact

For questions or issues, please open a GitHub issue.
