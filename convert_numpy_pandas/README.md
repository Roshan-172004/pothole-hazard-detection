# Numpy/Pandas conversion package for pothole-hazard-detection

This folder provides a lightweight, scikit-learn based baseline for pothole detection using hand-crafted image features.

Included files:
- feature_extraction.py: extract numeric features from images (color histograms, basic stats, downsampled grayscale).
- train.py: load labeled images (directory layout or CSV), train a RandomForest, evaluate, and save the model.
- infer.py: load a saved model and predict on images or CSV of images+labels (supports evaluation with label map JSON).
- notebook_analysis.py: simple EDA + feature importance demo.
- generate_demo_dataset.py: small synthetic dataset generator.
- requirements.txt: minimal dependencies for this baseline.

Usage (quick):
1. Install dependencies: pip install -r requirements.txt
2. Generate demo data (optional): python generate_demo_dataset.py --out data --n-per-class 30
3. Train: python train.py --data-dir data/train --model-out models/rf_model.joblib
4. Inference: python infer.py --model models/rf_model.joblib --labels-csv annotations/labels.csv --images-root ./data/images --label-map label_map.json --out-csv predictions.csv --metrics-out metrics_eval.csv
