import numpy as np
from PIL import Image
import os

def _safe_open(path):
    try:
        return Image.open(path)
    except Exception as e:
        raise IOError(f"Cannot open image {path}: {e}")

def extract_features(image_path, resize=(64, 64), hist_bins=16, downsample_size=(16,16)):
    """
    Extract a simple, interpretable feature vector from an image.
    Features:
    - Per-channel color histograms (hist_bins per channel), normalized
    - Per-channel mean and std
    - Downsampled grayscale pixel intensities (downsample_size, flattened)
    Returns: numpy array (1D)
    """
    img = _safe_open(image_path).convert("RGB")
    img = img.resize(resize, Image.BILINEAR)
    arr = np.asarray(img).astype(np.float32)  # H x W x 3

    # Color histograms
    feats = []
    for ch in range(3):
        channel = arr[..., ch].ravel()
        hist, _ = np.histogram(channel, bins=hist_bins, range=(0, 255))
        hist = hist.astype(np.float32)
        if hist.sum() > 0:
            hist /= hist.sum()
        feats.append(hist)

    # Channel means and stds
    for ch in range(3):
        channel = arr[..., ch]
        feats.append(np.array([channel.mean(), channel.std()], dtype=np.float32))

    # Downsampled grayscale (contrast/structure)
    gray = (0.2989 * arr[..., 0] + 0.5870 * arr[..., 1] + 0.1140 * arr[..., 2])
    gray_img = Image.fromarray(gray.astype(np.uint8))
    gray_small = np.asarray(gray_img.resize(downsample_size, Image.BILINEAR)).astype(np.float32).ravel()
    # normalize grayscale values
    gray_small = gray_small / 255.0

    feature_vector = np.concatenate([np.concatenate(feats).ravel(), gray_small.ravel()]).astype(np.float32)
    return feature_vector

def batch_extract_from_dir(directory, label, extensions=(".jpg", ".jpeg", ".png")):
    """
    Walk directory and extract features for all files with given extensions.
    Returns: list of feature vectors, list of labels, list of file paths
    """
    X = []
    y = []
    files = []
    for root, _, filenames in os.walk(directory):
        for fname in filenames:
            if fname.lower().endswith(extensions):
                path = os.path.join(root, fname)
                try:
                    feat = extract_features(path)
                    X.append(feat)
                    y.append(label)
                    files.append(path)
                except Exception as e:
                    print(f"Warning: failed to extract {path}: {e}")
    return X, y, files
