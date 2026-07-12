# OptiCrop Web API Specification

This document provides technical documentation for the Flask backend routing and REST API endpoints of the OptiCrop system.

---

## 1. Summary of Routes

| HTTP Method | Endpoint | Return Content-Type | Auth Required | Description |
| :--- | :--- | :--- | :--- | :--- |
| **GET** | `/` | `text/html` | No | Renders the main user input optimizer form. |
| **POST** | `/predict` | `text/html` | No | Processes HTML form submissions and renders results. |
| **GET** | `/about` | `text/html` | No | Renders the project details and stack descriptions. |
| **POST** | `/api/predict` | `application/json` | No | Endpoint for REST API JSON crop recommendations. |
| **GET** | `/health` | `application/json` | No | Service status and model pre-load integrity check. |
| **GET** | `/api/model-info`| `application/json` | No | Returns metadata metrics (excludes system file paths). |

---

## 2. Browser Routes (HTML Templates)

### GET /
*   **Purpose**: Display the OptiCrop homepage.
*   **Response Code**: `200 OK`
*   **Template Rendered**: `templates/index.html`

### GET /about
*   **Purpose**: Display academic description, algorithms trained, and tech stacks.
*   **Response Code**: `200 OK`
*   **Template Rendered**: `templates/about.html`

### POST /predict
*   **Purpose**: Processes standard HTML form submissions.
*   **Request Body (x-www-form-urlencoded)**:
    *   `N` (integer): Nitrogen (0 to 150)
    *   `P` (integer): Phosphorus (5 to 150)
    *   `K` (integer): Potassium (5 to 250)
    *   `temperature` (float): Temperature in °C (0.0 to 50.0)
    *   `humidity` (float): Humidity in % (0.0 to 100.0)
    *   `ph` (float): Soil pH (0.0 to 14.0)
    *   `rainfall` (float): Rainfall in mm (0.0 to 500.0)
*   **Responses**:
    *   **200 OK**: Renders `templates/result.html` displaying the recommended crop.
    *   **400 Bad Request**: Renders `templates/error.html` if form inputs fail validation checks (e.g. out-of-range value).
    *   **503 Service Unavailable**: Renders `templates/error.html` if the predictive model failed to load at startup.

---

## 3. JSON API Endpoints

### POST /api/predict
*   **Purpose**: Provides JSON-based crop recommendation services.
*   **Headers**: `Content-Type: application/json`
*   **Request Format (JSON Object)**:
    ```json
    {
        "N": 90,
        "P": 42,
        "K": 43,
        "temperature": 20.87,
        "humidity": 82.0,
        "ph": 6.5,
        "rainfall": 202.93
    }
    ```
*   **Success Response (200 OK)**:
    ```json
    {
        "success": true,
        "prediction": "rice",
        "inputs": {
            "N": 90.0,
            "P": 42.0,
            "K": 43.0,
            "temperature": 20.87,
            "humidity": 82.0,
            "ph": 6.5,
            "rainfall": 202.93
        }
    }
    ```
*   **Malformed JSON / Array Response (400 Bad Request)**:
    ```json
    {
        "success": false,
        "error": "Request payload must be a JSON object (key-value dictionary)."
    }
    ```
*   **Out-of-Range Parameter Response (400 Bad Request)**:
    ```json
    {
        "success": false,
        "error": "Value 999.0 for 'Nitrogen (N)' is outside sensible technical bounds. Must be between 0 and 150."
    }
    ```
*   **Missing Parameter Response (400 Bad Request)**:
    ```json
    {
        "success": false,
        "error": "Missing required parameters: ['rainfall']"
    }
    ```
*   **Internal Model Error (503 Service Unavailable)**:
    ```json
    {
        "success": false,
        "error": "Predictive model is currently unavailable."
    }
    ```

---

### GET /health
*   **Purpose**: Check service health and ensure the model loaded successfully.
*   **Success Response (200 OK)**:
    ```json
    {
        "status": "healthy",
        "model_loaded": true
    }
    ```
*   **Error Response (503 Service Unavailable)**:
    ```json
    {
        "status": "unhealthy",
        "model_loaded": false,
        "error": "Model initialization failed. Check logs."
    }
    ```

---

### GET /api/model-info
*   **Purpose**: Expose information and training performance from `model_metadata.json` safely (system files and absolute directories are hidden).
*   **Success Response (200 OK)**:
    ```json
    {
        "project_name": "OptiCrop: Smart Agricultural Production Optimization Engine",
        "model_type": "Random Forest Classifier",
        "number_of_features": 7,
        "feature_names": ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"],
        "number_of_crop_classes": 22,
        "crop_classes": ["apple", "banana", "blackgram", "chickpea", "coconut", "coffee", "cotton", "grapes", "jute", "kidneybeans", "lentil", "maize", "mango", "mothbeans", "mungbean", "muskmelon", "orange", "papaya", "pigeonpeas", "pomegranate", "rice", "watermelon"],
        "official_test_accuracy_from_phase_6": 0.9954545454545456,
        "official_cv_mean_accuracy_from_phase_6": 0.99375,
        "official_macro_f1_from_phase_6": 0.9954517027687758
    }
    ```
