import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY', 'image-forensics-secret-key-2024')
    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
    HEATMAP_FOLDER = os.path.join(BASE_DIR, 'static', 'heatmaps')
    REPORTS_FOLDER = os.path.join(BASE_DIR, 'reports')
    LOGS_FOLDER = os.path.join(BASE_DIR, 'logs')
    DATABASE = os.path.join(BASE_DIR, 'forensics.db')
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB max upload
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff', 'webp'}
