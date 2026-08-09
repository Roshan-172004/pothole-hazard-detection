"""Deployment utilities and Docker support."""

import os
from pathlib import Path
import json
import logging

logger = logging.getLogger(__name__)


def verify_deployment():
    """
    Verify that all necessary files exist for deployment.
    """
    import config
    
    required_files = [
        config.MODELS_DIR / 'random_forest.pkl',
        config.MODELS_DIR / 'feature_extractor.pkl',
    ]
    
    missing_files = []
    for file_path in required_files:
        if not file_path.exists():
            missing_files.append(str(file_path))
    
    if missing_files:
        logger.warning(f"Missing files: {missing_files}")
        return False
    
    logger.info("All required files present")
    return True


def get_deployment_config():
    """
    Get deployment configuration.
    """
    config = {
        'api_host': os.getenv('API_HOST', '0.0.0.0'),
        'api_port': int(os.getenv('API_PORT', 5000)),
        'debug': os.getenv('DEBUG', 'False').lower() == 'true',
        'workers': int(os.getenv('WORKERS', 4)),
        'timeout': int(os.getenv('TIMEOUT', 60)),
        'max_email_length': 10000,
        'max_batch_size': 100,
    }
    return config


def save_deployment_info():
    """
    Save deployment information.
    """
    import config
    
    deployment_info = {
        'version': '1.0.0',
        'api_version': 'v1',
        'models': ['naive_bayes', 'svm', 'random_forest', 'logistic_regression'],
        'default_model': config.DEFAULT_MODEL,
        'endpoints': [
            '/api/v1/health',
            '/api/v1/predict',
            '/api/v1/predict-batch',
            '/api/v1/models',
            '/api/v1/system-info',
            '/api/v1/config',
            '/api/v1/stats',
        ],
        'deployment_config': get_deployment_config(),
    }
    
    deployment_file = config.RESULTS_DIR / 'deployment_info.json'
    with open(deployment_file, 'w') as f:
        json.dump(deployment_info, f, indent=4)
    
    logger.info(f"Deployment info saved to {deployment_file}")
    return deployment_info
