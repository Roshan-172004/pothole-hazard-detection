import argparse
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn import metrics
import joblib

from feature_extraction import batch_extract_from_dir, extract_features

def load_dataset_from_dirs(data_dir):
    """
    Original behavior: Expects data_dir/pothole and data_dir/no_pothole subdirectories.
    Returns X (2D numpy), y (1D numpy), files (list)
    """
    pothole_dir = os.path.join(data_dir, "pothole")
    no_pothole_dir = os.path.join(data_dir, "no_pothole")
    X_p, y_p, files_p = batch_extract_from_dir(pothole_dir, 1)
    X_n, y_n, files_n = batch_extract_from_dir(no_pothole_dir, 0)

    X = X_p + X_n
    y = y_p + y_n
    files = files_p + files_n
    if len(X) == 0:
        raise RuntimeError("No images found. Check dataset layout and extensions.")
    X = np.stack(X, axis=0)
    y = np.array(y, dtype=np.int64)
    return X, y, files

def load_dataset_from_csv(labels_csv, images_root=""):
    """
    Loads dataset from a CSV containing columns: image,label
    - image: path relative to images_root (or absolute path)
    - label: either numeric (0/1) or string ('pothole','no_pothole', etc.)
    Returns X (2D numpy), y (1D numpy), files (list)
    """
    df = pd.read_csv(labels_csv)
    if 'image' not in df.columns or 'label' not in df.columns:
        raise RuntimeError("CSV must contain columns 'image' and 'label'")

    images = df['image'].astype(str).tolist()
    labels = df['label'].tolist()

    # Map string labels to integers if needed
    if not np.issubdtype(df['label'].dtype, np.number):
        uniq = list(dict.fromkeys(labels))  # preserve order
        label_map = {lab: i for i, lab in enumerate(uniq)}
        print("Label mapping (string -> int):", label_map)
        labels = [label_map[l] for l in labels]
    else:
        # ensure ints
        labels = [int(l) for l in labels]

    X = []
    y = []
    files = []
    for img_rel, lab in zip(images, labels):
        if images_root:
            img_path = os.path.join(images_root, img_rel)
        else:
            img_path = img_rel
        if not os.path.isfile(img_path):
            print(f"Warning: image not found, skipping: {img_path}")
            continue
        try:
            feat = extract_features(img_path)
            X.append(feat)
            y.append(int(lab))
            files.append(img_path)
        except Exception as e:
            print(f"Warning: failed to extract {img_path}: {e}")
    if len(X) == 0:
        raise RuntimeError("No valid images found from CSV. Check paths and files.")
    X = np.stack(X, axis=0)
    y = np.array(y, dtype=np.int64)
    return X, y, files

def main(args):
    if args.labels_csv:
        print(f"Loading dataset from CSV: {args.labels_csv} (images_root={args.images_root})")
        X, y, files = load_dataset_from_csv(args.labels_csv, args.images_root)
    else:
        print(f"Loading dataset from directory layout: {args.data_dir}")
        X, y, files = load_dataset_from_dirs(args.data_dir)

    X_train, X_test, y_train, y_test, files_train, files_test = train_test_split(
        X, y, files, test_size=args.test_size, random_state=args.random_state,
        stratify=y if len(np.unique(y))>1 else None
    )

    clf = RandomForestClassifier(n_estimators=args.n_estimators, random_state=args.random_state, n_jobs=-1)
    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_test)
    acc = metrics.accuracy_score(y_test, y_pred)
    report = metrics.classification_report(y_test, y_pred, output_dict=True)
    cm = metrics.confusion_matrix(y_test, y_pred)

    print("Accuracy:", acc)
    print("Classification report:")
    print(metrics.classification_report(y_test, y_pred))
    print("Confusion matrix:\n", cm)

    os.makedirs(os.path.dirname(args.model_out) or ".", exist_ok=True)
    joblib.dump(clf, args.model_out)
    print(f"Model saved to {args.model_out}")

    # Save metrics to CSV
    metrics_df = pd.DataFrame(report).transpose()
    metrics_df.to_csv(args.metrics_out, index=True)
    print(f"Metrics saved to {args.metrics_out}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a RandomForest to detect potholes from images.")
    parser.add_argument("--data-dir", type=str, default="data/train", help="Path to training data directory (contains pothole/ and no_pothole/ subdirs).")
    parser.add_argument("--labels-csv", type=str, default=None, help="Optional CSV file with columns 'image,label' to load dataset instead of directory layout.")
    parser.add_argument("--images-root", type=str, default="", help="Prefix to prepend to image paths listed in the CSV (optional).")
    parser.add_argument("--model-out", type=str, default="models/rf_model.joblib", help="Output path for trained model.")
    parser.add_argument("--metrics-out", type=str, default="models/train_metrics.csv", help="CSV file for metrics.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=200)
    args = parser.parse_args()
    main(args)
