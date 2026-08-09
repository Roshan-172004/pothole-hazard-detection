"""Flask API for spam email detection."""

from flask import Flask, request, jsonify
from flask_cors import CORS
import logging
from datetime import datetime
from pathlib import Path

import config
from predict import SpamDetector
from utils.helpers import get_system_info, print_header

# Setup logging
logging.basicConfig(
    level=config.LOG_LEVEL,
    format=config.LOG_FORMAT,
    handlers=[
        logging.FileHandler(config.LOGS_DIR / 'api.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Global detector instance
detector = None


def init_detector():
    """Initialize spam detector."""
    global detector
    try:
        detector = SpamDetector(model_name=config.DEFAULT_MODEL)
        logger.info(f"Detector initialized with model: {config.DEFAULT_MODEL}")
    except Exception as e:
        logger.error(f"Failed to initialize detector: {e}")
        raise


@app.before_request
def before_request():
    """Initialize detector on first request."""
    global detector
    if detector is None:
        init_detector()


@app.route('/api/v1/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'model': config.DEFAULT_MODEL,
        'version': '1.0.0'
    }), 200


@app.route('/api/v1/predict', methods=['POST'])
def predict():
    """
    Predict if email is spam.
    
    Request body:
    {
        "email": "Email text to classify",
        "model": "random_forest" (optional, defaults to config.DEFAULT_MODEL)
    }
    
    Response:
    {
        "is_spam": true/false,
        "label": "SPAM" or "NON-SPAM",
        "confidence": 0.95,
        "spam_probability": 0.95,
        "non_spam_probability": 0.05,
        "model": "random_forest",
        "timestamp": "2026-08-09T..."
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'email' not in data:
            return jsonify({
                'error': 'Missing required field: email',
                'status': 'error'
            }), 400
        
        email_text = data.get('email', '').strip()
        model_name = data.get('model', config.DEFAULT_MODEL)
        
        if not email_text:
            return jsonify({
                'error': 'Email text cannot be empty',
                'status': 'error'
            }), 400
        
        if len(email_text) > 10000:
            return jsonify({
                'error': 'Email text too long (max 10000 characters)',
                'status': 'error'
            }), 400
        
        # Initialize detector with specified model if different
        global detector
        if detector.model_name != model_name:
            detector = SpamDetector(model_name=model_name)
        
        # Make prediction
        result = detector.predict(email_text)
        result['timestamp'] = datetime.now().isoformat()
        result['status'] = 'success'
        
        logger.info(f"Prediction made - Label: {result['label']}, Confidence: {result['confidence']:.2%}")
        
        return jsonify(result), 200
    
    except FileNotFoundError as e:
        logger.error(f"Model not found: {e}")
        return jsonify({
            'error': f'Model not found: {e}',
            'status': 'error'
        }), 404
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({
            'error': str(e),
            'status': 'error'
        }), 500


@app.route('/api/v1/predict-batch', methods=['POST'])
def predict_batch():
    """
    Predict multiple emails.
    
    Request body:
    {
        "emails": [
            "Email 1 text",
            "Email 2 text",
            ...
        ],
        "model": "random_forest" (optional)
    }
    
    Response:
    {
        "predictions": [
            {...},
            {...}
        ],
        "count": 2,
        "timestamp": "...",
        "status": "success"
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'emails' not in data:
            return jsonify({
                'error': 'Missing required field: emails',
                'status': 'error'
            }), 400
        
        emails = data.get('emails', [])
        model_name = data.get('model', config.DEFAULT_MODEL)
        
        if not isinstance(emails, list):
            return jsonify({
                'error': 'Emails must be a list',
                'status': 'error'
            }), 400
        
        if len(emails) > 100:
            return jsonify({
                'error': 'Too many emails (max 100)',
                'status': 'error'
            }), 400
        
        if not emails:
            return jsonify({
                'error': 'Emails list cannot be empty',
                'status': 'error'
            }), 400
        
        # Initialize detector with specified model if different
        global detector
        if detector.model_name != model_name:
            detector = SpamDetector(model_name=model_name)
        
        # Make predictions
        results = detector.predict_batch(emails)
        
        response = {
            'predictions': results,
            'count': len(results),
            'timestamp': datetime.now().isoformat(),
            'status': 'success'
        }
        
        logger.info(f"Batch prediction completed - {len(results)} emails processed")
        
        return jsonify(response), 200
    
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        return jsonify({
            'error': str(e),
            'status': 'error'
        }), 500


@app.route('/api/v1/models', methods=['GET'])
def get_models():
    """
    Get available models.
    """
    models = ['naive_bayes', 'svm', 'random_forest', 'logistic_regression']
    return jsonify({
        'models': models,
        'default': config.DEFAULT_MODEL,
        'count': len(models),
        'status': 'success'
    }), 200


@app.route('/api/v1/system-info', methods=['GET'])
def system_info():
    """
    Get system information.
    """
    try:
        info = get_system_info()
        info['status'] = 'success'
        return jsonify(info), 200
    except Exception as e:
        logger.error(f"Error getting system info: {e}")
        return jsonify({
            'error': str(e),
            'status': 'error'
        }), 500


@app.route('/api/v1/config', methods=['GET'])
def get_config():
    """
    Get current configuration.
    """
    config_info = {
        'test_size': config.TEST_SIZE,
        'max_features': config.MAX_FEATURES,
        'min_df': config.MIN_DF,
        'max_df': config.MAX_DF,
        'spam_threshold': config.SPAM_THRESHOLD,
        'default_model': config.DEFAULT_MODEL,
        'status': 'success'
    }
    return jsonify(config_info), 200


@app.route('/api/v1/stats', methods=['GET'])
def get_stats():
    """
    Get system statistics.
    """
    stats = {
        'models_available': 4,
        'max_email_length': 10000,
        'max_batch_size': 100,
        'default_model': config.DEFAULT_MODEL,
        'api_version': '1.0.0',
        'timestamp': datetime.now().isoformat(),
        'status': 'success'
    }
    return jsonify(stats), 200


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({
        'error': 'Endpoint not found',
        'status': 'error'
    }), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    logger.error(f"Internal server error: {error}")
    return jsonify({
        'error': 'Internal server error',
        'status': 'error'
    }), 500


if __name__ == '__main__':
    print_header("Spam Email Detection API")
    print("Starting Flask API server...")
    print(f"Debug mode: {app.debug}")
    print(f"Models directory: {config.MODELS_DIR}")
    print(f"Default model: {config.DEFAULT_MODEL}")
    print("\nAPI Endpoints:")
    print("  GET  /api/v1/health - Health check")
    print("  POST /api/v1/predict - Predict single email")
    print("  POST /api/v1/predict-batch - Predict multiple emails")
    print("  GET  /api/v1/models - List available models")
    print("  GET  /api/v1/system-info - System information")
    print("  GET  /api/v1/config - Configuration")
    print("  GET  /api/v1/stats - Statistics")
    print("\nServer running at http://localhost:5000")
    print("Swagger UI: http://localhost:5000/api/docs\n")
    
    app.run(host='0.0.0.0', port=5000, debug=False)
