"""
OptiCrop: Smart Agricultural Production Optimization Engine
Prediction and Inference Module
------------------------------------------------------------
Provides functions to safely load the trained Random Forest model from disk,
run two-tier validation checks on environmental input parameter bounds,
and perform crop recommendation predictions using a Pandas DataFrame wrapper
to eliminate Scikit-learn feature-name warnings.
"""

import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

# Cache the model instance globally in this module to avoid reloading on every request
_MODEL = None

# Define explicit technical validation ranges for inputs
VALIDATION_RANGES = {
    'N': {'min': 0, 'max': 150, 'name': 'Nitrogen (N)'},
    'P': {'min': 5, 'max': 150, 'name': 'Phosphorus (P)'},
    'K': {'min': 5, 'max': 250, 'name': 'Potassium (K)'},
    'temperature': {'min': 0.0, 'max': 50.0, 'name': 'Temperature (°C)'},
    'humidity': {'min': 0.0, 'max': 100.0, 'name': 'Relative Humidity (%)'},
    'ph': {'min': 0.0, 'max': 14.0, 'name': 'Soil pH Level'},
    'rainfall': {'min': 0.0, 'max': 500.0, 'name': 'Rainfall (mm)'}
}

# The exact feature ordering required by the trained Random Forest model
FEATURE_COLUMNS = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']

def get_model_path():
    """Resolves the default project-relative model file path."""
    base_dir = Path(__file__).resolve().parent.parent
    return base_dir / "models" / "crop_model.joblib"

def load_model(filepath=None, force_reload=False):
    """
    Safely deserializes the Joblib model file from disk.
    
    Parameters:
        filepath (str or Path, optional): Custom path to the model artifact.
        force_reload (bool): If True, reloads the model even if cached.
        
    Returns:
        RandomForestClassifier: The loaded model instance.
    """
    global _MODEL
    
    if _MODEL is not None and not force_reload:
        return _MODEL
        
    if filepath is None:
        filepath = get_model_path()
    else:
        filepath = Path(filepath)
        
    if not filepath.exists():
        raise FileNotFoundError(f"Model file not found at: '{filepath}'")
        
    try:
        loaded_obj = joblib.load(filepath)
        
        # Verify the structure of the loaded object
        from sklearn.ensemble import RandomForestClassifier
        # If wrapped inside a Pipeline, we extract the classifier
        from sklearn.pipeline import Pipeline
        
        model_to_verify = loaded_obj
        if isinstance(loaded_obj, Pipeline):
            model_to_verify = loaded_obj.named_steps["classifier"]
            
        if not isinstance(model_to_verify, RandomForestClassifier):
            raise TypeError("Loaded object is not a RandomForestClassifier or a Pipeline containing one.")
            
        _MODEL = loaded_obj
        return _MODEL
    except Exception as e:
        raise IOError(f"Failed to load or parse model file at '{filepath}'. It may be corrupted. Details: {e}")

def validate_input(N, P, K, temperature, humidity, ph, rainfall):
    """
    Performs verification checks on the user input values:
    - Verifies all inputs are present and not None
    - Verifies all inputs are numeric (int/float)
    - Verifies all inputs are finite (no NaN or inf)
    - Verifies all inputs fall within the biological and technical validation bounds
    
    Returns:
        tuple: (is_valid, error_message)
    """
    inputs = {
        'N': N, 'P': P, 'K': K,
        'temperature': temperature, 'humidity': humidity,
        'ph': ph, 'rainfall': rainfall
    }
    
    # 1. Check for missing values / None
    for key, value in inputs.items():
        if value is None:
            return False, f"Missing required input parameter: '{VALIDATION_RANGES[key]['name']}'"
            
    # 2. Check for numeric and finite types
    for key, value in inputs.items():
        try:
            # Try to convert to float to check numeric capability
            val_float = float(value)
            inputs[key] = val_float
        except (ValueError, TypeError):
            return False, f"Invalid value '{value}' for '{VALIDATION_RANGES[key]['name']}'. Value must be numeric."
            
        if not np.isfinite(val_float) or np.isnan(val_float):
            return False, f"Invalid numeric value '{value}' for '{VALIDATION_RANGES[key]['name']}'. Value must be a finite number."

    # 3. Check technical/biological ranges (do not silently clip or modify)
    for key, val_float in inputs.items():
        bounds = VALIDATION_RANGES[key]
        if val_float < bounds['min'] or val_float > bounds['max']:
            return False, (
                f"Value {val_float} for '{bounds['name']}' is outside sensible technical bounds. "
                f"Must be between {bounds['min']} and {bounds['max']}."
            )
            
    return True, None

def predict_crop(N, P, K, temperature, humidity, ph, rainfall, model_path=None):
    """
    Validates inputs and makes a crop recommendation using the serialized production model.
    
    Parameters:
        N, P, K, temperature, humidity, ph, rainfall (numeric): Agronomic parameters.
        model_path (str or Path, optional): Custom model filepath.
        
    Returns:
        str: Recommended crop label.
    """
    # 1. Validation checks
    is_valid, error_msg = validate_input(N, P, K, temperature, humidity, ph, rainfall)
    if not is_valid:
        raise ValueError(f"Input validation failed: {error_msg}")
        
    # 2. Safely load the model
    try:
        model = load_model(filepath=model_path)
    except Exception as e:
        raise RuntimeError(f"Model initialization failure: {e}")
        
    # 3. Form input as DataFrame to preserve feature order and name mapping
    # This prevents Scikit-learn from throwing warnings about feature names.
    input_data = pd.DataFrame([{
        'N': float(N),
        'P': float(P),
        'K': float(K),
        'temperature': float(temperature),
        'humidity': float(humidity),
        'ph': float(ph),
        'rainfall': float(rainfall)
    }], columns=FEATURE_COLUMNS)
    
    # 4. Predict
    try:
        prediction = model.predict(input_data)
        return str(prediction[0])
    except Exception as e:
        raise RuntimeError(f"Prediction execution failed: {e}")

if __name__ == '__main__':
    # Running direct manual tests if executed as script
    print("=" * 60)
    print("OPTICROP: INFERENCE MODULE DIAGNOSTIC")
    print("=" * 60)
    
    # Test example 1: Expected rice
    print("\nRunning Verification Test 1 (Expected: rice)...")
    try:
        crop = predict_crop(N=90, P=42, K=43, temperature=20.87, humidity=82.00, ph=6.50, rainfall=202.93)
        print("  - Input: N=90, P=42, K=43, Temp=20.87, Hum=82.00, pH=6.50, Rain=202.93")
        print(f"  - Prediction result: '{crop}'")
        print("  - Completed successfully: True")
    except Exception as ex:
        print(f"  - Test 1 Failed: {ex}", file=sys.stderr)
        
    # Test example 2: Random validation check
    print("\nRunning Verification Test 2...")
    try:
        crop = predict_crop(N=20, P=30, K=20, temperature=30.0, humidity=80.0, ph=6.5, rainfall=100.0)
        print("  - Input: N=20, P=30, K=20, Temp=30.0, Hum=80.0, pH=6.5, Rain=100.0")
        print(f"  - Prediction result: '{crop}'")
        print("  - Completed successfully: True")
    except Exception as ex:
        print(f"  - Test 2 Failed: {ex}", file=sys.stderr)
        
    # Test validation error
    print("\nRunning Range Validation Failure Test (N=999)...")
    try:
        crop = predict_crop(N=999, P=42, K=43, temperature=20.87, humidity=82.00, ph=6.50, rainfall=202.93)
        print(f"  - Result: {crop}")
    except ValueError as val_err:
        print(f"  - Validation correctly caught exception: '{val_err}'")
        
    print("=" * 60)
