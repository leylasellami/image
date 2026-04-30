"""
Model loader module with lazy loading pattern.
"""
import os
import logging
import joblib


logger = logging.getLogger(__name__)


class ModelLoader:
    """
    Lazy loading pattern for ML model and scaler.
    Loads model only once when first accessed.
    """
    
    _instance = None
    _model = None
    _scaler = None
    _models_dir = None
    _loaded = False
    
    def __new__(cls, models_dir=None):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        cls._models_dir = models_dir
        return cls._instance
    
    def load(self):
        """
        Load model and scaler from disk using lazy loading.
        
        Returns:
            tuple: (model, scaler)
        """
        if self._loaded:
            return self._model, self._scaler
        
        if self._models_dir is None:
            raise ValueError("Models directory not specified")
        
        model_path = os.path.join(self._models_dir, 'model.pkl')
        scaler_path = os.path.join(self._models_dir, 'scaler.pkl')
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler file not found: {scaler_path}")
        
        logger.info(f"Loading model from {model_path}")
        self._model = joblib.load(model_path)
        
        logger.info(f"Loading scaler from {scaler_path}")
        self._scaler = joblib.load(scaler_path)
        
        self._loaded = True
        logger.info("Model and scaler loaded successfully")
        
        return self._model, self._scaler
    
    def get_model(self):
        """
        Get the loaded model.
        
        Returns:
            RandomForestClassifier: Loaded model.
        """
        if not self._loaded:
            self.load()
        return self._model
    
    def get_scaler(self):
        """
        Get the loaded scaler.
        
        Returns:
            StandardScaler: Loaded scaler.
        """
        if not self._loaded:
            self.load()
        return self._scaler
    
    @classmethod
    def reset(cls):
        """
        Reset the singleton instance (for testing or reloading).
        """
        cls._instance = None
        cls._model = None
        cls._scaler = None
        cls._loaded = False