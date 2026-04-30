import os
from flask import Flask
from config import Config
from app.models import init_db
from app.routes import main
from app.ml_routes import ml


def create_app():
    app = Flask(
        __name__,
        template_folder=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'frontend'),
        static_folder=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'static'),
        static_url_path=''
    )
    app.config.from_object(Config)

    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['HEATMAP_FOLDER'], exist_ok=True)
    os.makedirs(app.config['REPORTS_FOLDER'], exist_ok=True)
    os.makedirs(app.config['LOGS_FOLDER'], exist_ok=True)

    with app.app_context():
        init_db(app.config)

    app.register_blueprint(main)
    app.register_blueprint(ml)

    return app
