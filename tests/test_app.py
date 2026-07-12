"""
OptiCrop: Smart Agricultural Production Optimization Engine
Flask Backend Unit Tests
------------------------------------------------------------
Uses unittest and Flask's built-in test client to verify routes,
JSON APIs, HTML forms, input validations, error handlers, and status codes.
"""

import json
import unittest
import sys
from pathlib import Path

# Add project root directory to sys.path to enable imports
sys.path.append(str(Path(__file__).resolve().parent.parent))

from app import create_app

class OptiCropAppTestCase(unittest.TestCase):
    
    def setUp(self):
        """Initializes the Flask app in development mode for test client access."""
        self.app = create_app('development')
        self.client = self.app.test_client()
        self.app.testing = True

    def test_homepage_route(self):
        """1. GET / returns 200 and renders functional home content."""
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"OptiCrop", response.data)
        self.assertIn(b"Crop Recommendation Form", response.data)

    def test_about_route(self):
        """2. GET /about returns 200 and renders project configurations."""
        response = self.client.get('/about')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"About OptiCrop", response.data)
        self.assertIn(b"Random Forest Classifier", response.data)

    def test_health_check_route(self):
        """3. GET /health returns expected monitoring JSON."""
        response = self.client.get('/health')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertEqual(data.get('status'), 'healthy')
        self.assertTrue(data.get('model_loaded'))

    def test_model_info_api_route(self):
        """4. GET /api/model-info returns expected metadata metrics."""
        response = self.client.get('/api/model-info')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertIn('project_name', data)
        self.assertIn('model_type', data)
        self.assertEqual(data.get('model_type'), 'Random Forest Classifier')
        self.assertIn('official_test_accuracy_from_phase_6', data)
        self.assertNotIn('model_path', data)  # Verify internal paths are not exposed

    def test_valid_api_prediction(self):
        """5. Valid POST /api/predict returns 200 and a crop prediction."""
        payload = {
            "N": 50,
            "P": 50,
            "K": 50,
            "temperature": 25.0,
            "humidity": 70.0,
            "ph": 6.5,
            "rainfall": 120.0
        }
        response = self.client.post(
            '/api/predict',
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertTrue(data.get('success'))
        self.assertIn('prediction', data)
        self.assertIsInstance(data['prediction'], str)

    def test_valid_rice_api_prediction(self):
        """6. Valid rice example parameters return successful 'rice' prediction."""
        payload = {
            "N": 90,
            "P": 42,
            "K": 43,
            "temperature": 20.87,
            "humidity": 82.00,
            "ph": 6.50,
            "rainfall": 202.93
        }
        response = self.client.post(
            '/api/predict',
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertTrue(data.get('success'))
        self.assertEqual(data.get('prediction'), 'rice')

    def test_missing_json_body_api(self):
        """7. Missing JSON body returns 400 Bad Request."""
        response = self.client.post(
            '/api/predict',
            data="",
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertFalse(data.get('success'))
        self.assertIn("error", data)

    def test_missing_required_field_api(self):
        """8. Missing required parameters returns 400."""
        payload = {
            "N": 90,
            "P": 42,
            "K": 43,
            "temperature": 20.87,
            "humidity": 82.00,
            "ph": 6.50
            # 'rainfall' is missing
        }
        response = self.client.post(
            '/api/predict',
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertFalse(data.get('success'))
        self.assertIn("Missing required parameters", data.get('error'))

    def test_non_numeric_input_api(self):
        """9. Non-numeric parameter input returns 400."""
        payload = {
            "N": "high",  # Non-numeric
            "P": 42,
            "K": 43,
            "temperature": 20.87,
            "humidity": 82.00,
            "ph": 6.50,
            "rainfall": 202.93
        }
        response = self.client.post(
            '/api/predict',
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertFalse(data.get('success'))
        self.assertIn("must be numeric", data.get('error'))

    def test_nan_input_api(self):
        """10. NaN input parameter is rejected with 400."""
        payload = {
            "N": float('nan'),
            "P": 42,
            "K": 43,
            "temperature": 20.87,
            "humidity": 82.00,
            "ph": 6.50,
            "rainfall": 202.93
        }
        # Note: json.dumps serializes NaN as 'NaN', which is valid JSON extensions
        # but represents invalid numbers. We will pass NaN values.
        response = self.client.post(
            '/api/predict',
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertFalse(data.get('success'))
        self.assertIn("must be a finite number", data.get('error'))

    def test_infinite_input_api(self):
        """11. Infinite input parameter is rejected with 400."""
        payload = {
            "N": 90,
            "P": 42,
            "K": float('inf'),
            "temperature": 20.87,
            "humidity": 82.00,
            "ph": 6.50,
            "rainfall": 202.93
        }
        response = self.client.post(
            '/api/predict',
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertFalse(data.get('success'))
        self.assertIn("must be a finite number", data.get('error'))

    def test_out_of_range_input_api(self):
        """12. Out-of-bounds parameters (e.g. N=999) return 400."""
        payload = {
            "N": 999,  # Bound check: max 150
            "P": 42,
            "K": 43,
            "temperature": 20.87,
            "humidity": 82.00,
            "ph": 6.50,
            "rainfall": 202.93
        }
        response = self.client.post(
            '/api/predict',
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertFalse(data.get('success'))
        self.assertIn("outside sensible technical bounds", data.get('error'))

    def test_unsupported_method_api(self):
        """13. GET request to POST-only /api/predict is rejected with 405."""
        response = self.client.get('/api/predict')
        self.assertEqual(response.status_code, 405)
        # Verify JSON is returned for API route error handlers
        data = json.loads(response.data)
        self.assertFalse(data.get('success'))
        self.assertEqual(data.get('error'), 'HTTP method not allowed for this route.')

    def test_unknown_route(self):
        """14. Unknown route returns 404."""
        response = self.client.get('/api/non-existent-endpoint')
        self.assertEqual(response.status_code, 404)
        data = json.loads(response.data)
        self.assertFalse(data.get('success'))
        
        # Test browser route returning HTML for 404
        response_html = self.client.get('/non-existent-html-page')
        self.assertEqual(response_html.status_code, 404)
        self.assertIn(b"OptiCrop Application Error", response_html.data)
        self.assertIn(b"page you requested could not be found", response_html.data)

    def test_valid_html_form_post(self):
        """15. Valid HTML form POST /predict returns 200 and renders result.html."""
        payload = {
            "N": "90",
            "P": "42",
            "K": "43",
            "temperature": "20.87",
            "humidity": "82.00",
            "ph": "6.50",
            "rainfall": "202.93"
        }
        response = self.client.post('/predict', data=payload)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"OptiCrop", response.data)
        self.assertIn(b"Recommended Crop", response.data)
        self.assertIn(b"rice", response.data)

    def test_invalid_html_form_post(self):
        """16. Invalid HTML form POST /predict returns 400 and renders error.html."""
        payload = {
            "N": "999",  # Out of bounds
            "P": "42",
            "K": "43",
            "temperature": "20.87",
            "humidity": "82.00",
            "ph": "6.50",
            "rainfall": "202.93"
        }
        response = self.client.post('/predict', data=payload)
        self.assertEqual(response.status_code, 400)
        self.assertIn(b"OptiCrop Application Error", response.data)
        self.assertIn(b"Invalid Input Parameters:", response.data)
        self.assertIn(b"outside sensible technical bounds", response.data)

    def test_result_page_displays_inputs(self):
        """17. Result page HTML displays all seven submitted parameter values."""
        payload = {
            "N": "85",
            "P": "45",
            "K": "45",
            "temperature": "22.5",
            "humidity": "75.0",
            "ph": "6.2",
            "rainfall": "150.0"
        }
        response = self.client.post('/predict', data=payload)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"85", response.data)
        self.assertIn(b"45", response.data)
        self.assertIn(b"22.5", response.data)
        self.assertIn(b"75.0", response.data)
        self.assertIn(b"6.2", response.data)
        self.assertIn(b"150.0", response.data)

    def test_health_endpoint_unhealthy_state(self):
        """18. Health endpoint returns 503 and model_loaded=False when model is unavailable."""
        self.app.config['MODEL_LOADED'] = False
        response = self.client.get('/health')
        self.assertEqual(response.status_code, 503)
        data = json.loads(response.data)
        self.assertEqual(data.get('status'), 'unhealthy')
        self.assertFalse(data.get('model_loaded'))
        self.app.config['MODEL_LOADED'] = True

    def test_empty_html_form_submission(self):
        """19. Empty HTML form POST returns 400 Bad Request."""
        payload = {}
        response = self.client.post('/predict', data=payload)
        self.assertEqual(response.status_code, 400)
        self.assertIn(b"Invalid Input Parameters:", response.data)

    def test_boundary_inputs_api(self):
        """20. Boundary inputs (e.g. maximum N=150, pH=14, K=250) are accepted."""
        payload = {
            "N": 150,
            "P": 150,
            "K": 250,
            "temperature": 50.0,
            "humidity": 100.0,
            "ph": 14.0,
            "rainfall": 500.0
        }
        response = self.client.post(
            '/api/predict',
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertTrue(data.get('success'))

    def test_api_malformed_json(self):
        """21. Sending malformed JSON structure returns 400."""
        malformed_json_str = "{ 'N': 90, 'P': 42, "
        response = self.client.post(
            '/api/predict',
            data=malformed_json_str,
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertFalse(data.get('success'))
        self.assertIn("Malformed JSON payload", data.get('error'))

    def test_api_json_array_rejected(self):
        """22. Sending a JSON array instead of JSON object returns 400."""
        payload = [{"N": 90, "P": 42, "K": 43, "temperature": 20.87, "humidity": 82.00, "ph": 6.50, "rainfall": 202.93}]
        response = self.client.post(
            '/api/predict',
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertFalse(data.get('success'))
        self.assertIn("Request payload must be a JSON object", data.get('error'))

if __name__ == '__main__':
    unittest.main()
