# Spam Email Detection - Performance Comparison Notebook

## Setup

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
import joblib

import config
from preprocessing.text_cleaner import TextCleaner
from preprocessing.feature_extractor import FeatureExtractor
from models.naive_bayes import NaiveBayesModel
from models.svm_model import SVMModel
from models.random_forest import RandomForestModel
from models.logistic_regression import LogisticRegressionModel
from evaluation.metrics import ModelEvaluator
from utils.visualizer import Visualizer
```

## Load Trained Models

```python
# Load feature extractor
fe = joblib.load(config.MODELS_DIR / 'feature_extractor.pkl')

# Load models
models = {
    'naive_bayes': joblib.load(config.MODELS_DIR / 'naive_bayes.pkl'),
    'svm': joblib.load(config.MODELS_DIR / 'svm.pkl'),
    'random_forest': joblib.load(config.MODELS_DIR / 'random_forest.pkl'),
    'logistic_regression': joblib.load(config.MODELS_DIR / 'logistic_regression.pkl'),
}

print("Models loaded successfully!")
```

## Model Comparison

```python
# Load test data
df = pd.read_csv(config.RAW_DATA_DIR / 'emails.csv')
X = df['text']
y = df['label']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Preprocess
cleaner = TextCleaner()
X_train_processed = [cleaner.process(text) for text in X_train]
X_test_processed = [cleaner.process(text) for text in X_test]

# Extract features
X_test_features = fe.extract_all_features(X_test_processed)

# Make predictions
results = {}
for name, model in models.items():
    y_pred = model.predict(X_test_features)
    y_pred_proba = model.predict_proba(X_test_features)
    results[name] = ModelEvaluator.calculate_metrics(y_test, y_pred, y_pred_proba)

# Display results
for name, metrics in results.items():
    print(f"\n{name}:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1-Score:  {metrics['f1']:.4f}")
    print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
```

## Visualization

```python
# Model Comparison Plot
Visualizer.plot_model_comparison(results, 
    save_path=str(config.RESULTS_DIR / 'comparison.png'))

# ROC Curves
for name, model in models.items():
    y_pred_proba = model.predict_proba(X_test_features)
    Visualizer.plot_roc_curve(y_test, y_pred_proba, name,
        save_path=str(config.RESULTS_DIR / f'roc_{name}.png'))

# Confusion Matrices
for name, model in models.items():
    y_pred = model.predict(X_test_features)
    Visualizer.plot_confusion_matrix(y_test, y_pred, name,
        save_path=str(config.RESULTS_DIR / f'cm_{name}.png'))
```

## Feature Importance Analysis

```python
# Random Forest feature importance
rf_model = models['random_forest']
importances = rf_model.feature_importances_

# Plot top features
Visualizer.plot_feature_importance(importances, top_n=20,
    save_path=str(config.RESULTS_DIR / 'feature_importance.png'))

# Top 10 features
top_indices = np.argsort(importances)[-10:]
print("Top 10 Most Important Features:")
for idx in top_indices[::-1]:
    print(f"  Feature {idx}: {importances[idx]:.4f}")
```

## Cross-Validation Analysis

```python
from sklearn.model_selection import cross_val_score

print("Cross-Validation Scores (5-fold):")
for name, model in models.items():
    scores = cross_val_score(model, X_test_features, y_test, cv=5)
    print(f"\n{name}:")
    print(f"  Scores: {[f'{s:.4f}' for s in scores]}")
    print(f"  Mean:   {scores.mean():.4f}")
    print(f"  Std:    {scores.std():.4f}")
```

## Hyperparameter Tuning

```python
from sklearn.model_selection import GridSearchCV

# Example: Tune Random Forest
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [10, 20, 30],
    'min_samples_split': [5, 10, 15]
}

grid_search = GridSearchCV(RandomForestClassifier(), param_grid, cv=5)
grid_search.fit(X_train_features, y_train)

print(f"Best params: {grid_search.best_params_}")
print(f"Best score:  {grid_search.best_score_:.4f}")
```

## Performance by Email Length

```python
# Analyze performance by email length
lengths = [len(text) for text in X_test_processed]
df_analysis = pd.DataFrame({
    'length': lengths,
    'actual': y_test
})

# Add predictions
for name, model in models.items():
    y_pred = model.predict(X_test_features)
    df_analysis[f'{name}_pred'] = y_pred
    df_analysis[f'{name}_correct'] = (y_pred == y_test).astype(int)

# Analyze by length bins
length_bins = [0, 50, 100, 200, 500, 10000]
df_analysis['length_bin'] = pd.cut(df_analysis['length'], bins=length_bins)

print("Accuracy by Email Length:")
for bin_range, group in df_analysis.groupby('length_bin'):
    print(f"\n{bin_range}:")
    for name in models.keys():
        acc = group[f'{name}_correct'].mean()
        print(f"  {name}: {acc:.4f}")
```

## Prediction Time Analysis

```python
import time

print("Prediction Speed Analysis:")
for name, model in models.items():
    start = time.time()
    _ = model.predict(X_test_features)
    elapsed = time.time() - start
    avg_time = elapsed / len(X_test_features) * 1000  # ms per email
    print(f"  {name}: {avg_time:.4f} ms/email")
```

## Error Analysis

```python
# Analyze false positives and false negatives
for name, model in models.items():
    y_pred = model.predict(X_test_features)
    
    fp_mask = (y_pred == 1) & (y_test == 0)
    fn_mask = (y_pred == 0) & (y_test == 1)
    
    print(f"\n{name}:")
    print(f"  False Positives: {fp_mask.sum()}")
    print(f"  False Negatives: {fn_mask.sum()}")
    
    # Analyze FP emails
    print(f"\n  Example False Positives:")
    fp_indices = np.where(fp_mask)[0][:3]
    for idx in fp_indices:
        print(f"    {X_test.iloc[idx][:60]}...")
    
    # Analyze FN emails
    print(f"\n  Example False Negatives:")
    fn_indices = np.where(fn_mask)[0][:3]
    for idx in fn_indices:
        print(f"    {X_test.iloc[idx][:60]}...")
```

## ROC-AUC Analysis

```python
from sklearn.metrics import roc_curve, auc

plt.figure(figsize=(10, 8))

for name, model in models.items():
    y_pred_proba = model.predict_proba(X_test_features)
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba[:, 1])
    roc_auc = auc(fpr, tpr)
    
    plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {roc_auc:.3f})')

plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves - Model Comparison')
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(config.RESULTS_DIR / 'roc_comparison.png', dpi=300)
plt.show()
```

## Ensemble Methods

```python
from sklearn.ensemble import VotingClassifier

# Create ensemble
ensemble = VotingClassifier(
    estimators=[('rf', models['random_forest']),
                ('svm', models['svm']),
                ('lr', models['logistic_regression'])],
    voting='soft'
)

# Evaluate ensemble
y_pred_ensemble = ensemble.predict(X_test_features)
metrics_ensemble = ModelEvaluator.calculate_metrics(y_test, y_pred_ensemble)

print("Ensemble Performance:")
print(f"  Accuracy:  {metrics_ensemble['accuracy']:.4f}")
print(f"  Precision: {metrics_ensemble['precision']:.4f}")
print(f"  Recall:    {metrics_ensemble['recall']:.4f}")
print(f"  F1-Score:  {metrics_ensemble['f1']:.4f}")
```

## Export Results

```python
# Save comparison to CSV
comparison_df = pd.DataFrame(results).T
comparison_df.to_csv(config.RESULTS_DIR / 'model_comparison.csv')

print("Results exported to CSV")
```
