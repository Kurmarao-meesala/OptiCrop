"""
OptiCrop: Smart Agricultural Production Optimization Engine
Configuration Module
------------------------------------------------------------
Defines the application configurations for development and production.
"""

import os
from pathlib import Path

class Config:
    """Base Configuration Class."""
    BASE_DIR = Path(__file__).resolve().parent
    SECRET_KEY = os.environ.get('SECRET_KEY', 'opti-crop-dev-secret-key-12345')
    
    # Model configuration
    MODEL_PATH = BASE_DIR / "models" / "crop_model.joblib"
    METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"
    
    # Logging configuration
    LOG_DIR = BASE_DIR / "logs"
    LOG_FILE = LOG_DIR / "app.log"

class DevelopmentConfig(Config):
    """Development Environment Configurations."""
    DEBUG = True

class ProductionConfig(Config):
    """Production Environment Configurations."""
    DEBUG = False
    # In production, SECRET_KEY should be loaded from env variable strictly

# Map configurations
config_map = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'default': DevelopmentConfig
}
