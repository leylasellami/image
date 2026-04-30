"""
ML Routes Blueprint for Flask.
"""
import os
import uuid
import logging
from flask import Blueprint, request, jsonify, render_template, send_from_directory, current_app
from werkzeug.utils import secure_filename
from engine.ml.inference import predict_image, init_model_loader


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ml = Blueprint('ml', __name__)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff', 'webp'}

_models_initialized = False


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def _initialize_models():
    global _models_initialized
    if not _models_initialized:
        models_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'engine', 'ml', 'models'
        )
        if os.path.exists(os.path.join(models_dir, 'model.pkl')):
            init_model_loader(models_dir)
            _models_initialized = True
            logger.info("ML models initialized successfully")
        else:
            logger.warning("ML model files not found. Train first.")


@ml.route('/ml_analyze')
def ml_analyze_page():
    return render_template('ml_analyze.html')


@ml.route('/api/ml/analyze', methods=['POST'])
def analyze_image():
    _initialize_models()
    
    if 'file' not in request.files:
        return jsonify({'status': 'error', 'message': 'No file provided'}), 400
    
    file = request.files['file']
    if not file.filename or file.filename == '':
        return jsonify({'status': 'error', 'message': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'status': 'error', 'message': 'File type not allowed'}), 400
    
    try:
        config = current_app.config
        ext = file.filename.rsplit('.', 1)[1].lower()
        unique_filename = f"{uuid.uuid4().hex}.{ext}"
        filepath = os.path.join(config['UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)
        
        result = predict_image(filepath)
        
        os.remove(filepath)
        
        return jsonify({
            'status': 'success',
            'prediction': result['prediction'],
            'confidence': round(result['confidence'], 2)
        })
    
    except FileNotFoundError as e:
        return jsonify({'status': 'error', 'message': 'Model not trained. Please train first.'}), 400
    except Exception as e:
        logger.error(f"Error during ML analysis: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


@ml.route('/api/ml/health')
def ml_health_check():
    models_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'engine', 'ml', 'models'
    )
    model_exists = os.path.exists(os.path.join(models_dir, 'model.pkl'))
    scaler_exists = os.path.exists(os.path.join(models_dir, 'scaler.pkl'))
    
    return jsonify({
        'status': 'ok',
        'model_trained': model_exists and scaler_exists,
        'message': 'ML service is running'
    })