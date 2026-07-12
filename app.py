"""
OptiCrop: Smart Agricultural Production Optimization Engine
Flask Application Backend
------------------------------------------------------------
Implements routing, validation, error handling, logging,
and REST API endpoints for crop predictions.
"""

import os
import json
import logging
from pathlib import Path
from flask import Flask, request, render_template, jsonify, abort

# Import configurations
from config import config_map

# Import prediction helpers
from src.prediction import load_model, validate_input, predict_crop

# 1. Setup Logging
BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler(LOG_DIR / "app.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("OptiCropApp")
logger.info("Starting OptiCrop Web Engine initialization...")

# 2. Flask Application Factory
def create_app(config_name='development'):
    app = Flask(__name__)
    
    # Load configuration
    config_obj = config_map.get(config_name, config_map['default'])
    app.config.from_object(config_obj)
    
    # 3. Model Pre-loading Strategy
    # We load the model once at startup to verify integrity and cache it.
    try:
        model_path = app.config['MODEL_PATH']
        logger.info(f"Pre-loading serialized model artifact from '{model_path}'...")
        load_model(filepath=model_path, force_reload=True)
        logger.info("Model pre-loaded successfully. System is healthy.")
        app.config['MODEL_LOADED'] = True
    except Exception as e:
        logger.critical(f"FATAL ERROR: Failed to load model during startup. Details: {e}")
        app.config['MODEL_LOADED'] = False

    # Helper function to check if request expects JSON
    def wants_json():
        return request.path.startswith('/api/') or request.accept_mimetypes.accept_json and not request.accept_mimetypes.accept_html

    # =========================================================================
    # BROWSER ROUTE: GET /
    # =========================================================================
    @app.route('/', methods=['GET'])
    def index():
        logger.info("Received GET request for index page.")
        return render_template('index.html')

    # =========================================================================
    # BROWSER ROUTE: GET /about
    # =========================================================================
    @app.route('/about', methods=['GET'])
    def about():
        logger.info("Received GET request for about page.")
        return render_template('about.html')

    # =========================================================================
    # BROWSER ROUTE: POST /predict (Form Submissions)
    # =========================================================================
    @app.route('/predict', methods=['POST'])
    def predict_form():
        logger.info("Received POST request for /predict (Form).")
        
        # Verify model availability
        if not app.config.get('MODEL_LOADED', False):
            logger.error("Prediction attempted, but model is not loaded.")
            return render_template('error.html', error_message="Predictive engine is currently unavailable (model loading failed)."), 503

        # Read form parameters
        form_data = {}
        for field in ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']:
            value = request.form.get(field)
            form_data[field] = value

        # Validate input bounds
        is_valid, error_msg = validate_input(
            N=form_data['N'],
            P=form_data['P'],
            K=form_data['K'],
            temperature=form_data['temperature'],
            humidity=form_data['humidity'],
            ph=form_data['ph'],
            rainfall=form_data['rainfall']
        )
        
        if not is_valid:
            logger.warning(f"Form validation failed: {error_msg}")
            return render_template('error.html', error_message=f"Invalid Input Parameters: {error_msg}"), 400

        # Execute prediction
        try:
            prediction = predict_crop(
                N=float(form_data['N']),
                P=float(form_data['P']),
                K=float(form_data['K']),
                temperature=float(form_data['temperature']),
                humidity=float(form_data['humidity']),
                ph=float(form_data['ph']),
                rainfall=float(form_data['rainfall']),
                model_path=app.config['MODEL_PATH']
            )
            logger.info(f"Successful prediction completed: '{prediction}'")
            return render_template('result.html', prediction=prediction, inputs=form_data)
        except Exception as e:
            logger.error(f"Internal prediction execution error: {e}")
            return render_template('error.html', error_message="An unexpected system error occurred during prediction execution."), 500

    # =========================================================================
    # API ROUTE: POST /api/predict (JSON Predictions)
    # =========================================================================
    @app.route('/api/predict', methods=['POST'])
    def predict_api():
        logger.info("Received POST request for /api/predict (JSON API).")
        
        # Verify model availability
        if not app.config.get('MODEL_LOADED', False):
            logger.error("API Prediction attempted, but model is not loaded.")
            return jsonify({"success": False, "error": "Predictive model is currently unavailable."}), 503

        # Check content type
        if not request.is_json:
            logger.warning("API Prediction attempted with non-JSON Content-Type.")
            return jsonify({"success": False, "error": "Invalid Content-Type. Request body must be JSON."}), 400

        # Parse request body
        try:
            data = request.get_json()
        except Exception:
            logger.warning("API Prediction request has malformed JSON payload.")
            return jsonify({"success": False, "error": "Malformed JSON payload in request."}), 400

        if data is None:
            logger.warning("API Prediction request has empty JSON body.")
            return jsonify({"success": False, "error": "Request body cannot be empty."}), 400

        if not isinstance(data, dict):
            logger.warning("API Prediction request payload is not a JSON object.")
            return jsonify({"success": False, "error": "Request payload must be a JSON object (key-value dictionary)."}), 400

        # Extract features and validate keys
        required_keys = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
        missing_keys = [k for k in required_keys if k not in data]
        if missing_keys:
            logger.warning(f"API Prediction request missing keys: {missing_keys}")
            return jsonify({"success": False, "error": f"Missing required parameters: {missing_keys}"}), 400

        # Validate input bounds
        is_valid, error_msg = validate_input(
            N=data['N'],
            P=data['P'],
            K=data['K'],
            temperature=data['temperature'],
            humidity=data['humidity'],
            ph=data['ph'],
            rainfall=data['rainfall']
        )
        
        if not is_valid:
            logger.warning(f"API validation failed: {error_msg}")
            return jsonify({"success": False, "error": error_msg}), 400

        # Execute prediction
        try:
            prediction = predict_crop(
                N=float(data['N']),
                P=float(data['P']),
                K=float(data['K']),
                temperature=float(data['temperature']),
                humidity=float(data['humidity']),
                ph=float(data['ph']),
                rainfall=float(data['rainfall']),
                model_path=app.config['MODEL_PATH']
            )
            logger.info(f"Successful API prediction completed: '{prediction}'")
            return jsonify({
                "success": True,
                "prediction": prediction,
                "inputs": {
                    "N": float(data['N']),
                    "P": float(data['P']),
                    "K": float(data['K']),
                    "temperature": float(data['temperature']),
                    "humidity": float(data['humidity']),
                    "ph": float(data['ph']),
                    "rainfall": float(data['rainfall'])
                }
            }), 200
        except Exception as e:
            logger.error(f"Internal API prediction execution error: {e}")
            return jsonify({"success": False, "error": "Internal server execution failure during prediction."}), 500

    # =========================================================================
    # MONITORING ROUTE: GET /health
    # =========================================================================
    @app.route('/health', methods=['GET'])
    def health():
        logger.info("Received GET request for /health.")
        model_status = app.config.get('MODEL_LOADED', False)
        if model_status:
            return jsonify({
                "status": "healthy",
                "model_loaded": True
            }), 200
        else:
            return jsonify({
                "status": "unhealthy",
                "model_loaded": False,
                "error": "Model initialization failed. Check logs."
            }), 503

    # =========================================================================
    # API ROUTE: GET /api/model-info
    # =========================================================================
    @app.route('/api/model-info', methods=['GET'])
    def model_info():
        logger.info("Received GET request for /api/model-info.")
        metadata_path = app.config['METADATA_PATH']
        
        if not metadata_path.exists():
            logger.error(f"Metadata file not found at '{metadata_path}'.")
            return jsonify({"success": False, "error": "Model metadata is unavailable."}), 500
            
        try:
            with open(metadata_path, 'r') as f:
                full_metadata = json.load(f)
                
            # Filter and export only safe, appropriate values (no system paths)
            safe_keys = [
                'project_name', 'model_type', 'number_of_features',
                'feature_names', 'number_of_crop_classes', 'crop_classes',
                'official_test_accuracy_from_phase_6',
                'official_cv_mean_accuracy_from_phase_6',
                'official_macro_f1_from_phase_6'
            ]
            safe_metadata = {k: full_metadata[k] for k in safe_keys if k in full_metadata}
            return jsonify(safe_metadata), 200
        except Exception as e:
            logger.error(f"Failed to read metadata file: {e}")
            return jsonify({"success": False, "error": "Failed to read model metadata information."}), 500

    # =========================================================================
    # CUSTOM ERROR HANDLERS
    # =========================================================================
    @app.errorhandler(400)
    def bad_request_handler(e):
        logger.warning(f"400 Bad Request encountered: {e}")
        if wants_json():
            return jsonify({"success": False, "error": "Bad Request. Invalid parameters or syntax."}), 400
        return render_template('error.html', error_message="Bad Request. Please check your form values."), 400

    @app.errorhandler(404)
    def not_found_handler(e):
        logger.warning(f"404 Route Not Found encountered: {e}")
        if wants_json():
            return jsonify({"success": False, "error": "Resource or endpoint not found."}), 404
        return render_template('error.html', error_message="The page you requested could not be found."), 404

    @app.errorhandler(405)
    def method_not_allowed_handler(e):
        logger.warning(f"405 Method Not Allowed: {e}")
        if wants_json():
            return jsonify({"success": False, "error": "HTTP method not allowed for this route."}), 405
        return render_template('error.html', error_message="HTTP Method not allowed for this URL."), 405

    @app.errorhandler(500)
    def internal_server_error_handler(e):
        logger.error(f"500 Internal Server Error encountered: {e}")
        if wants_json():
            return jsonify({"success": False, "error": "Internal server execution error."}), 500
        return render_template('error.html', error_message="An unexpected server error occurred. Please try again later."), 500

    return app

# Instantiate development app for local CLI execution
app = create_app('development')

if __name__ == '__main__':
    # Local development server launch
    logger.info("Launching local Flask development server...")
    app.run(debug=True)
