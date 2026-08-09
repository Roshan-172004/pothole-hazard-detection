"""Helper utilities for spam detection system."""

import os
from pathlib import Path
import json
import logging

logger = logging.getLogger(__name__)


def create_directories():
    """
    Create all required directories.
    """
    import config
    
    directories = [
        config.DATA_DIR,
        config.RAW_DATA_DIR,
        config.PROCESSED_DATA_DIR,
        config.MODELS_DIR,
        config.RESULTS_DIR,
        config.LOGS_DIR,
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Created {len(directories)} directories")


def save_config(filepath):
    """
    Save current configuration to JSON file.

    Args:
        filepath (str): Path to save config
    """
    import config
    
    config_dict = {
        'test_size': config.TEST_SIZE,
        'validation_size': config.VALIDATION_SIZE,
        'random_state': config.RANDOM_STATE,
        'cv_folds': config.CV_FOLDS,
        'min_df': config.MIN_DF,
        'max_df': config.MAX_DF,
        'max_features': config.MAX_FEATURES,
        'ngram_range': config.NGRAM_RANGE,
        'model_params': config.MODEL_PARAMS,
    }
    
    with open(filepath, 'w') as f:
        json.dump(config_dict, f, indent=4)
    
    logger.info(f"Configuration saved to {filepath}")


def format_metrics(metrics):
    """
    Format metrics dictionary for display.

    Args:
        metrics (dict): Metrics dictionary

    Returns:
        str: Formatted metrics string
    """
    lines = []
    for key, value in metrics.items():
        if isinstance(value, float):
            lines.append(f"{key:.<25} {value:.4f}")
        else:
            lines.append(f"{key:.<25} {value}")
    return "\n".join(lines)


def get_system_info():
    """
    Get system information.

    Returns:
        dict: System information
    """
    import sys
    import platform
    import sklearn
    import numpy
    import pandas
    
    return {
        'python_version': sys.version,
        'platform': platform.platform(),
        'scikit_learn_version': sklearn.__version__,
        'numpy_version': numpy.__version__,
        'pandas_version': pandas.__version__,
    }


def print_header(text, width=60):
    """
    Print formatted header.

    Args:
        text (str): Header text
        width (int): Header width
    """
    print("\n" + "="*width)
    print(text.center(width))
    print("="*width + "\n")
