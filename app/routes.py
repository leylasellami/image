import os
import uuid
import logging
from datetime import datetime
from functools import wraps
from flask import Blueprint, request, jsonify, render_template, send_from_directory, current_app
from werkzeug.utils import secure_filename
from app.models import init_db, get_all_analyses, get_analysis_by_id, create_analysis
from engine.metadata import analyze_image, format_metadata_report
from engine.noise import analyze_noise, format_noise_report
from engine.jpeg_compression import analyze_jpeg_compression, format_jpeg_report
from engine.ela import analyze_ela, format_ela_report
from engine.lighting import analyze_lighting, format_lighting_report
from engine.splicing import analyze_splicing, format_report as format_splicing_report
from engine.copy_move import analyze_copy_move, format_copy_move_report
from engine.steganography import analyze_steganography, format_stego_report
from engine.quality import analyze_quality, format_quality_report
from engine.camera_id import analyze_camera_id, format_camera_report

main = Blueprint('main', __name__)

# Setup logger
logger = logging.getLogger(__name__)


def handle_upload(analysis_type):
    """
    Decorator to handle file upload and validation.
    Adds 'filepath' to the decorated function's kwargs.
    """
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            config = current_app.config
            
            if 'file' not in request.files:
                return jsonify({'error': 'No file provided'}), 400

            file = request.files['file']
            if not file.filename or file.filename == '':
                return jsonify({'error': 'No file selected'}), 400

            if not allowed_file(file.filename, config):
                return jsonify({'error': 'File type not allowed'}), 400

            ext = file.filename.rsplit('.', 1)[1].lower()
            unique_filename = f"{uuid.uuid4().hex}.{ext}"
            filepath = os.path.join(config['UPLOAD_FOLDER'], unique_filename)
            file.save(filepath)
            
            kwargs['filepath'] = filepath
            kwargs['unique_filename'] = unique_filename
            kwargs['config'] = config
            
            return f(*args, **kwargs)
        return decorated_function
    return decorator


def create_heatmap_path(analysis_type, config):
    """Generate heatmap path."""
    prefix_map = {
        'noise': 'noise',
        'jpeg-compression': 'jpeg',
        'ela': 'ela',
        'lighting': 'lighting',
        'splicing': 'splicing',
        'copy-move': 'copymove',
        'hidden-messages': 'stego',
        'quality': 'quality',
        'camera-id': 'camera'
    }
    prefix = prefix_map.get(analysis_type, analysis_type)
    heatmap_filename = f"{prefix}_{uuid.uuid4().hex}.png"
    heatmap_path = os.path.join(config['HEATMAP_FOLDER'], heatmap_filename)
    return heatmap_path, heatmap_filename


def allowed_file(filename, config):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in config['ALLOWED_EXTENSIONS']


@main.route('/')
def index():
    return render_template('index.html')


@main.route('/analyze')
@main.route('/analyze/<analysis_type>')
def analyze(analysis_type=None):
    return render_template('analyze.html', analysis_type=analysis_type)


@main.route('/api/health')
def health_check():
    return jsonify({'status': 'ok', 'message': 'Image Forensics Platform is running'})


@main.route('/api/upload', methods=['POST'])
def upload_file():
    config = current_app.config
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']
    if not file.filename or file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not allowed_file(file.filename, config):
        return jsonify({'error': 'File type not allowed'}), 400

    ext = file.filename.rsplit('.', 1)[1].lower()
    unique_filename = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(config['UPLOAD_FOLDER'], unique_filename)
    file.save(filepath)

    analysis_type = request.form.get('analysis_type', 'general')

    original_name = secure_filename(file.filename) if file.filename else unique_filename

    analysis_id = create_analysis(
        config,
        unique_filename,
        original_name,
        analysis_type
    )

    return jsonify({
        'message': 'File uploaded successfully',
        'analysis_id': analysis_id,
        'filename': unique_filename
    })


@main.route('/api/analyses')
def list_analyses():
    config = current_app.config
    analyses = get_all_analyses(config)
    return jsonify([dict(a) for a in analyses])


@main.route('/api/analyses/<int:analysis_id>')
def get_analysis(analysis_id):
    config = current_app.config
    analysis = get_analysis_by_id(config, analysis_id)
    if analysis is None:
        return jsonify({'error': 'Analysis not found'}), 404
    return jsonify(dict(analysis))


@main.route('/api/analyze/metadata', methods=['POST'])
@handle_upload('metadata')
def analyze_metadata(filepath, unique_filename, config, **kwargs):
    metadata = analyze_image(filepath)
    report = format_metadata_report(metadata)

    return jsonify({
        'status': 'complete',
        'analysis_type': 'metadata',
        'metadata': metadata,
        'report': report
    })


@main.route('/api/analyze/noise', methods=['POST'])
@handle_upload('noise')
def analyze_noise_route(filepath, unique_filename, config, **kwargs):
    heatmap_path, heatmap_filename = create_heatmap_path('noise', config)
    result = analyze_noise(filepath, heatmap_output_path=heatmap_path)
    report = format_noise_report(result)
    heatmap_url = f'/heatmaps/{heatmap_filename}' if os.path.exists(heatmap_path) else None

    return jsonify({
        'status': 'complete',
        'analysis_type': 'noise',
        'result': result,
        'report': report,
        'heatmap_url': heatmap_url
    })


@main.route('/api/analyze/jpeg-compression', methods=['POST'])
@handle_upload('jpeg-compression')
def analyze_jpeg_compression_route(filepath, unique_filename, config, **kwargs):
    heatmap_path, heatmap_filename = create_heatmap_path('jpeg-compression', config)
    result = analyze_jpeg_compression(filepath, heatmap_output_path=heatmap_path)
    report = format_jpeg_report(result)
    heatmap_url = f'/heatmaps/{heatmap_filename}' if os.path.exists(heatmap_path) else None

    return jsonify({
        'status': 'complete',
        'analysis_type': 'jpeg-compression',
        'result': result,
        'report': report,
        'heatmap_url': heatmap_url
    })


@main.route('/api/analyze/ela', methods=['POST'])
@handle_upload('ela')
def analyze_ela_route(filepath, unique_filename, config, **kwargs):
    heatmap_path, heatmap_filename = create_heatmap_path('ela', config)
    result = analyze_ela(filepath, quality=95, heatmap_output_path=heatmap_path)
    report = format_ela_report(result)
    heatmap_url = f'/heatmaps/{heatmap_filename}' if os.path.exists(heatmap_path) else None

    return jsonify({
        'status': 'complete',
        'analysis_type': 'ela',
        'result': result,
        'report': report,
        'heatmap_url': heatmap_url
    })


@main.route('/api/analyze/lighting', methods=['POST'])
@handle_upload('lighting')
def analyze_lighting_route(filepath, unique_filename, config, **kwargs):
    heatmap_path, heatmap_filename = create_heatmap_path('lighting', config)
    result = analyze_lighting(filepath, heatmap_output_path=heatmap_path)
    report = format_lighting_report(result)
    heatmap_url = f'/heatmaps/{heatmap_filename}' if os.path.exists(heatmap_path) else None

    return jsonify({
        'status': 'complete',
        'analysis_type': 'lighting',
        'result': result,
        'report': report,
        'heatmap_url': heatmap_url
    })


@main.route('/api/analyze/splicing', methods=['POST'])
@handle_upload('splicing')
def analyze_splicing_route(filepath, unique_filename, config, **kwargs):
    heatmap_path, heatmap_filename = create_heatmap_path('splicing', config)
    result = analyze_splicing(filepath, heatmap_output_path=heatmap_path)
    report = format_splicing_report(result)
    heatmap_url = f'/heatmaps/{heatmap_filename}' if os.path.exists(heatmap_path) else None

    return jsonify({
        'status': 'complete',
        'analysis_type': 'splicing',
        'result': result,
        'report': report,
        'heatmap_url': heatmap_url
    })


@main.route('/api/analyze/copy-move', methods=['POST'])
@handle_upload('copy-move')
def analyze_copy_move_route(filepath, unique_filename, config, **kwargs):
    heatmap_path, heatmap_filename = create_heatmap_path('copy-move', config)
    result = analyze_copy_move(filepath, heatmap_output_path=heatmap_path)
    report = format_copy_move_report(result)
    heatmap_url = f'/heatmaps/{heatmap_filename}' if os.path.exists(heatmap_path) else None

    return jsonify({
        'status': 'complete',
        'analysis_type': 'copy-move',
        'result': result,
        'report': report,
        'heatmap_url': heatmap_url
    })


@main.route('/api/analyze/hidden-messages', methods=['POST'])
@handle_upload('hidden-messages')
def analyze_steganography_route(filepath, unique_filename, config, **kwargs):
    heatmap_path, heatmap_filename = create_heatmap_path('hidden-messages', config)
    result = analyze_steganography(filepath, heatmap_output_path=heatmap_path)
    report = format_stego_report(result)
    heatmap_url = f'/heatmaps/{heatmap_filename}' if os.path.exists(heatmap_path) else None

    return jsonify({
        'status': 'complete',
        'analysis_type': 'hidden-messages',
        'result': result,
        'report': report,
        'heatmap_url': heatmap_url
    })


@main.route('/api/analyze/quality', methods=['POST'])
@handle_upload('quality')
def analyze_quality_route(filepath, unique_filename, config, **kwargs):
    heatmap_path, heatmap_filename = create_heatmap_path('quality', config)
    result = analyze_quality(filepath, heatmap_output_path=heatmap_path)
    report = format_quality_report(result)
    heatmap_url = f'/heatmaps/{heatmap_filename}' if os.path.exists(heatmap_path) else None

    return jsonify({
        'status': 'complete',
        'analysis_type': 'quality',
        'result': result,
        'report': report,
        'heatmap_url': heatmap_url
    })


@main.route('/api/analyze/camera-id', methods=['POST'])
@handle_upload('camera-id')
def analyze_camera_id_route(filepath, unique_filename, config, **kwargs):
    heatmap_path, heatmap_filename = create_heatmap_path('camera-id', config)
    result = analyze_camera_id(filepath, heatmap_output_path=heatmap_path)
    report = format_camera_report(result)
    heatmap_url = f'/heatmaps/{heatmap_filename}' if os.path.exists(heatmap_path) else None

    return jsonify({
        'status': 'complete',
        'analysis_type': 'camera-id',
        'result': result,
        'report': report,
        'heatmap_url': heatmap_url
    })


@main.route('/ai-analyze')
def ai_analyze_page():
    return render_template('ai_analyze.html')


# ============================================================
# AI ANALYSIS ROUTES (CNN)
# ============================================================

@main.route('/api/ai/analyze', methods=['POST'])
@handle_upload('ai')
def analyze_ai_route(filepath, unique_filename, config, **kwargs):
    """
    AI-based tampering detection using CNN
    Returns: JSON with prediction, confidence, patch heatmap
    """
    try:
        from backend.engine.ml.cnn.predict import CNNPredictor
        from backend.engine.ml.cnn.patch_extractor import extract_patches
        from backend.engine.ml.cnn.preprocessing import load_and_preprocess_image
        import cv2
        import numpy as np
        from pathlib import Path

        # Load predictor (uses improved model with threshold)
        predictor = CNNPredictor()

        # Get full prediction + patch details
        image_prob, patch_probs, label = predictor.get_patch_predictions(filepath)

        # Prepare patch heatmap data (16 patches)
        patch_heatmap = []
        for i, p in enumerate(patch_probs):
            patch_heatmap.append({
                'index': i,
                'probability': float(p),
                'suspicious': bool(p >= 0.7)
            })

        # Determine method used
        from backend.engine.ml.cnn.config import PATCH_AGGREGATION, USE_FORENSIC_FEATURES
        method = f"CNN+{PATCH_AGGREGATION}" + ("+Forensic" if USE_FORENSIC_FEATURES else "")

        # Cleanup uploaded file
        try:
            os.remove(filepath)
        except:
            pass

        return jsonify({
            'status': 'complete',
            'analysis_type': 'ai_cnn',
            'prediction': label,
            'confidence': round(image_prob, 4),
            'threshold': predictor.threshold,
            'method': method,
            'patchHeatmap': patch_heatmap,
            'message': 'AI analysis completed successfully'
        })

    except FileNotFoundError as e:
        return jsonify({'error': 'CNN model not trained. Please train the model first using: python -m backend.engine.ml.cnn.train'}), 400
    except Exception as e:
        logger.error(f"AI analysis error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@main.route('/api/ai/health')
def ai_health_check():
    """Check if CNN model is available"""
    from pathlib import Path
    model_path = Path(__file__).parent.parent.parent / 'models' / 'cnn_model_best.pth'
    threshold_path = Path(__file__).parent.parent.parent / 'models' / 'optimal_threshold.txt'

    model_exists = model_path.exists()
    threshold_exists = threshold_path.exists()

    threshold_val = None
    if threshold_exists:
        with open(threshold_path, 'r') as f:
            threshold_val = float(f.read().strip())

    return jsonify({
        'status': 'ok',
        'cnn_model_loaded': model_exists,
        'threshold_optimized': threshold_exists,
        'threshold': threshold_val,
        'message': 'AI service is ready' if model_exists else 'AI model not trained yet'
    })

def uploaded_file(filename):
    return send_from_directory(current_app.config['UPLOAD_FOLDER'], filename)


@main.route('/heatmaps/<filename>')
def serve_heatmap(filename):
    """Serve generated heatmap images"""
    return send_from_directory(current_app.config['HEATMAP_FOLDER'], filename)
