import argparse
import os
import json
import numpy as np
import pandas as pd
import joblib
from feature_extraction import extract_features
from sklearn import metrics

def predict_single(model, image_path):
    feat = extract_features(image_path)
    pred = model.predict(feat.reshape(1, -1))[0]
    prob = None
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(feat.reshape(1, -1))[0]
    return pred, prob

def predict_batch_from_list(model, image_paths):
    X = []
    valid_paths = []
    for path in image_paths:
        try:
            feat = extract_features(path)
            X.append(feat)
            valid_paths.append(path)
        except Exception as e:
            print(f"Warning: failed to extract features for {path}: {e}")
    if len(X) == 0:
        return np.array([]), None, []
    X = np.stack(X, axis=0)
    preds = model.predict(X)
    probs = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
    return preds, probs, valid_paths

def try_map_string_labels(orig_labels, model_classes):
    """
    Best-effort mapping from string labels to model class values.
    - If orig_labels are numeric strings, convert to int.
    - Else, if number of unique string labels equals number of model classes,
      map by order of first appearance -> model_classes (warn user).
    - Else, return None to indicate mapping failed.
    """
    # attempt numeric conversion
    try:
        numeric = pd.to_numeric(pd.Series(orig_labels), errors='coerce')
        if numeric.notna().all():
            return numeric.astype(int).tolist()
    except Exception:
        pass

    uniq = list(pd.Series(orig_labels).dropna().unique())
    classes = list(model_classes)
    if len(uniq) == len(classes):
        mapping = {s: int(c) for s, c in zip(uniq, classes)}
        print("Warning: mapping string labels -> model classes by order of appearance:", mapping)
        return [mapping.get(x, None) for x in orig_labels]
    # try mapping by stringified classes (if classes are strings)
    str_classes = [str(c) for c in classes]
    if set(uniq) == set(str_classes):
        mapping = {s: int(classes[str_classes.index(s)]) for s in uniq}
        return [mapping.get(x, None) for x in orig_labels]

    return None

def map_labels_with_json(orig_labels, mapping):
    """
    Map original label values (strings or numbers) using provided mapping dict.
    Returns a list of ints or None for unmapped values.
    Tries direct match, then case-insensitive match.
    """
    mapped = []
    # normalize mapping keys for case-insensitive fallback
    lower_map = {str(k).lower(): v for k, v in mapping.items()}
    for v in orig_labels:
        key = v
        if isinstance(key, float) and np.isnan(key):
            mapped.append(None)
            continue
        key_str = str(key)
        if key_str in mapping:
            try:
                mapped.append(int(mapping[key_str]))
            except Exception:
                mapped.append(int(mapping[key_str]))
        elif key_str.lower() in lower_map:
            try:
                mapped.append(int(lower_map[key_str.lower()]))
            except Exception:
                mapped.append(int(lower_map[key_str.lower()]))
        else:
            mapped.append(None)
    return mapped

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to saved model (joblib).")
    parser.add_argument("--input", required=False, help="Image file or folder to run inference on (optional when using --labels-csv).")
    parser.add_argument("--labels-csv", required=False, help="Optional CSV with columns 'image,label' to run predictions and join with labels.")
    parser.add_argument("--images-root", default="", help="Prefix to prepend to image paths listed in the CSV (optional).")
    parser.add_argument("--out-csv", default="predictions.csv", help="Output CSV for predictions.")
    parser.add_argument("--metrics-out", default="metrics_eval.csv", help="Output CSV file for evaluation metrics (when labels provided).")
    parser.add_argument("--label-map", default=None, help="Optional JSON file mapping string labels to integer class values, e.g. {\"pothole\":1, \"no_pothole\":0}. Required if CSV labels are non-numeric and you want evaluation.")
    args = parser.parse_args()

    model = joblib.load(args.model)

    # Case A: labels CSV provided -> batch predict all listed images and join results
    if args.labels_csv:
        df = pd.read_csv(args.labels_csv)
        if 'image' not in df.columns:
            raise RuntimeError("CSV must contain column 'image'")
        image_paths = []
        original_labels = []
        for _, row in df.iterrows():
            img_rel = str(row['image'])
            img_path = os.path.join(args.images_root, img_rel) if args.images_root else img_rel
            image_paths.append(img_path)
            original_labels.append(row['label'] if 'label' in df.columns else None)

        preds, probs, valid_paths = predict_batch_from_list(model, image_paths)
        if len(preds) == 0:
            raise RuntimeError("No valid images found to predict. Check CSV paths and images_root.")

        # Build output rows aligned to valid_paths
        out_rows = []
        classes = list(model.classes_) if hasattr(model, "classes_") else None

        # Align original labels to valid_paths
        valid_idx = [image_paths.index(p) for p in valid_paths]
        filtered_orig_labels = [original_labels[i] for i in valid_idx] if original_labels else [None]*len(valid_paths)

        # Determine whether original labels are numeric
        if any(filtered_orig_labels):
            numeric_try = pd.to_numeric(pd.Series(filtered_orig_labels), errors='coerce')
            if numeric_try.notna().all():
                mapped_orig = numeric_try.astype(int).tolist()
            else:
                # labels contain non-numeric entries: require --label-map
                if not args.label_map:
                    raise RuntimeError("CSV labels appear to be non-numeric strings. For evaluation you must provide --label-map pointing to a JSON file mapping label strings to integer class values (e.g. {\"pothole\": 1, \"no_pothole\": 0}).")
                if not os.path.isfile(args.label_map):
                    raise RuntimeError(f"Label map file not found: {args.label_map}")
                with open(args.label_map, "r", encoding="utf-8") as f:
                    mapping = json.load(f)
                mapped_orig = map_labels_with_json(filtered_orig_labels, mapping)
                unmapped = sum(1 for x in mapped_orig if x is None)
                if unmapped > 0:
                    print(f"Warning: {unmapped} label(s) in CSV could not be mapped using {args.label_map}; those rows will be excluded from evaluation.")
        else:
            mapped_orig = None

        # Build output CSV rows
        for i, path in enumerate(valid_paths):
            row = {"image": path}
            row["original_label"] = filtered_orig_labels[i] if filtered_orig_labels else None
            pred_val = preds[i]
            if isinstance(pred_val, (np.generic,)):
                pred_val = pred_val.item()
            row["pred"] = int(pred_val) if isinstance(pred_val, (int, np.integer)) else str(pred_val)
            # add per-class probabilities if available
            if probs is not None and classes is not None:
                for j, cls in enumerate(classes):
                    col = f"prob_class_{str(cls)}"
                    row[col] = float(probs[i, j])
            else:
                row["prob"] = None
            out_rows.append(row)

        out_df = pd.DataFrame(out_rows)
        out_df.to_csv(args.out_csv, index=False)
        print(f"Wrote predictions to {args.out_csv} (from CSV input)")

        # Evaluation: compute metrics if original labels available and mapped
        if mapped_orig is None:
            print("Original labels not provided or empty in CSV; skipping evaluation.")
        else:
            # filter out unmapped entries
            eval_idx = [i for i, v in enumerate(mapped_orig) if v is not None]
            if len(eval_idx) == 0:
                print("No evaluable samples after mapping; skipping evaluation.")
            else:
                y_true = np.array([mapped_orig[i] for i in eval_idx])
                y_pred = np.array([int(preds[i]) if not isinstance(preds[i], str) else int(preds[i]) for i in eval_idx])
                acc = metrics.accuracy_score(y_true, y_pred)
                report = metrics.classification_report(y_true, y_pred, output_dict=True)
                cm = metrics.confusion_matrix(y_true, y_pred)
                print("Evaluation results:")
                print("Accuracy:", acc)
                print(metrics.classification_report(y_true, y_pred))
                print("Confusion matrix:\n", cm)
                # save metrics (classification report) to CSV
                metrics_df = pd.DataFrame(report).transpose()
                metrics_df.to_csv(args.metrics_out, index=True)
                print(f"Saved evaluation metrics to {args.metrics_out}")

    else:
        # legacy behavior: input file or folder
        if not args.input:
            raise RuntimeError("Either --input or --labels-csv must be provided.")
        if os.path.isdir(args.input):
            results = predict_batch_folder(model, args.input)
            df = pd.DataFrame(results)
            df.to_csv(args.out_csv, index=False)
            print(f"Wrote predictions to {args.out_csv}")
        elif os.path.isfile(args.input):
            p, prob = predict_single(model, args.input)
            prob_pothole = None
            if prob is not None:
                classes = list(model.classes_)
                if 1 in classes:
                    idx = classes.index(1)
                    prob_pothole = float(prob[idx])
                else:
                    prob_pothole = float(prob.max())
            row = {"image": args.input, "pred": int(p) if isinstance(p, (np.integer, int)) else str(p), "prob_pothole": prob_pothole}
            df = pd.DataFrame([row])
            df.to_csv(args.out_csv, index=False)
            print(f"Wrote predictions to {args.out_csv}")
        else:
            raise RuntimeError("Input path not found: " + args.input)
