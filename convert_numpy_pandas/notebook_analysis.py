"""
Notebook-style analysis script for quick interactive exploration.
Run: python notebook_analysis.py --data-dir data/train --model-out models/rf_model.joblib
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn import metrics
from feature_extraction import batch_extract_from_dir
from sklearn.ensemble import RandomForestClassifier

def main(args):
    # Load data
    X_p, y_p, files_p = batch_extract_from_dir(os.path.join(args.data_dir, "pothole"), 1)
    X_n, y_n, files_n = batch_extract_from_dir(os.path.join(args.data_dir, "no_pothole"), 0)
    X = np.vstack(X_p + X_n)
    y = np.array(y_p + y_n)

    print("Loaded", X.shape[0], "samples; feature dim:", X.shape[1])
    print("Class distribution:", np.bincount(y))

    # Simple feature importance demo: train/test split and RF
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y))>1 else None)
    clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = metrics.accuracy_score(y_test, y_pred)
    print("Test accuracy:", acc)
    print(metrics.classification_report(y_test, y_pred))
    # Confusion
    cm = metrics.confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(4,3))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar()
    plt.title("Confusion matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks([0,1], ["no_pothole","pothole"])
    plt.yticks([0,1], ["no_pothole","pothole"])
    for (i, j), val in np.ndenumerate(cm):
        plt.text(j, i, int(val), ha='center', va='center', color='black')
    plt.tight_layout()
    plt.show()

    # Feature importance (top features)
    importances = clf.feature_importances_
    idx_sorted = np.argsort(importances)[::-1][:20]
    plt.figure(figsize=(8,4))
    plt.bar(range(len(idx_sorted)), importances[idx_sorted])
    plt.title("Top 20 feature importances")
    plt.xlabel("Feature index (sorted)")
    plt.show()

    # Save model
    os.makedirs(os.path.dirname(args.model_out) or ".", exist_ok=True)
    joblib.dump(clf, args.model_out)
    print("Saved model to", args.model_out)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--model-out", default="models/rf_model.joblib")
    args = parser.parse_args()
    main(args)
