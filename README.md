# OptiCrop: Smart Agricultural Production Optimization Engine

OptiCrop is a machine-learning-based agricultural crop recommendation web engine designed to support data-driven crop selection and agricultural planning. The application evaluates soil nutrients (Nitrogen, Phosphorus, Potassium) and local weather metrics (temperature, humidity, pH, rainfall) to predict the most suitable crop to plant.

---

## 1. Project Overview & Objective
Traditional agricultural decisions are often guided by generational habit or guess-work, which fails to account for soil nutrient variations and climate volatility. OptiCrop resolves this by offering a data-backed precision farming optimizer. 

The objective is to train multiple supervised classification algorithms, evaluate their accuracy and stability on an agronomic dataset, select the best model, build a robust Flask backend API, and expose this functionality through a premium responsive web interface suitable for college reviews and developer portfolios.

---

## 2. Key Features
*   **7-Parameter Optimization**: Evaluates 3 primary soil macronutrients and 4 essential climatic variables.
*   **Production-Ready Random Forest Model**: Instant predictions backed by an ensemble ML model with ~99.55% test accuracy.
*   **Dual-Tier Validation**: Client-side forms validation and backend verification to reject NaNs, infinite values, or out-of-bounds metrics.
*   **RESTful JSON API**: Independent JSON prediction, health diagnostic, and metadata info endpoints.
*   **Modern Responsive UI**: Built with Bootstrap 5 and custom CSS for mobile, tablet, and desktop display.
*   **Comprehensive Logging**: Keeps file-based logs of transactions, client errors, and exceptions.

---

## 3. Dataset Information
*   **Dimensions**: 2,200 total samples across 8 columns.
*   **Class Balance**: The dataset is perfectly balanced with exactly 100 samples per crop class.
*   **Target Classes (22 Crops)**: `apple`, `banana`, `blackgram`, `chickpea`, `coconut`, `coffee`, `cotton`, `grapes`, `jute`, `kidneybeans`, `lentil`, `maize`, `mango`, `mothbeans`, `mungbean`, `muskmelon`, `orange`, `papaya`, `pigeonpeas`, `pomegranate`, `rice`, `watermelon`.
*   **Dataset Provenance**: Originally hosted on [Kaggle's Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) compiled for precision agriculture research, and mirrored for project stability in our repository.

---

## 4. Input Features Table

| Code Parameter | Full Feature Name | Optimal Range | Technical Bounds | Unit |
| :--- | :--- | :--- | :--- | :--- |
| **`N`** | Nitrogen content ratio in soil | 0 - 150 | 0 to 150 | mg/kg |
| **`P`** | Phosphorus content ratio in soil | 5 - 150 | 5 to 150 | mg/kg |
| **`K`** | Potassium content ratio in soil | 5 - 250 | 5 to 250 | mg/kg |
| **`temperature`** | Ambient environmental temperature | 0.0 - 50.0 | 0.0 to 50.0 | °C |
| **`humidity`** | Relative humidity level | 0.0 - 100.0 | 0.0 to 100.0 | % |
| **`ph`** | Soil pH acidity/alkalinity level | 0.0 - 14.0 | 0.0 to 14.0 | pH |
| **`rainfall`** | Average rainfall volumes | 0.0 - 500.0 | 0.0 to 500.0 | mm |

---

## 5. Machine Learning Workflow
1.  **Data Loading & Validation**: Inspects columns, checks for missing data, and confirms numerical feature integrity.
2.  **Exploratory Data Analysis (EDA)**: Visualizes statistical distributions, outlier ranges, and correlation parameters.
3.  **Pipeline Construction**: Combines scaling transformers and estimators to avoid data leakage.
4.  **Baseline Training & Cross-Validation**: Compares multiple models using 5-fold Stratified Cross-Validation on the training split.
5.  **Final Selection**: Selects Random Forest, retrains the model on the full validated dataset, and serializes it using Joblib.

---

## 6. Model Comparison & Evaluation Results (Project Dataset)

| Machine Learning Model | 5-Fold CV Accuracy | Test Set Accuracy | Macro F1-Score |
| :--- | :--- | :--- | :--- |
| **Random Forest (Selected)** | **0.9938** | **0.9955** | **0.9955** |
| **Decision Tree** | 0.9852 | 0.9795 | 0.9794 |
| **K-Nearest Neighbors** | 0.9653 | 0.9795 | 0.9793 |
| **Logistic Regression** | 0.9682 | 0.9727 | 0.9725 |

*Note: Results were evaluated using a Stratified 80/20 train-test split ($N_{train}=1760$, $N_{test}=440$).*

---

## 7. Project Directory Structure
```text
OptiCrop/
├── app.py                      # Main Flask application backend
├── config.py                   # Configurations module (dev/prod settings)
├── Procfile                    # PaaS execution configurations (Puma/Gunicorn WSGI)
├── requirements.txt            # Project dependencies manifest
├── README.md                   # Setup guide and documentation
├── .gitignore                  # Git exclusions (ignores .venv, caches, logs)
│
├── data/
│   └── crop_recommendation.csv # Legitimate crop dataset
│
├── docs/
│   ├── API.md                  # RESTful API specifications
│   └── PROJECT_REPORT.md       # B.Tech Project Report outline
│
├── src/
│   ├── __init__.py             # Package marker
│   ├── data_analysis.py        # Dataset quality inspection script
│   ├── data_preprocessing.py   # Dataset load & cleaning module
│   ├── eda.py                  # Exploratory plotting generator
│   ├── train_model.py          # Multi-algorithm comparison script
│   ├── final_model.py          # Full retraining & metadata serializer
│   └── prediction.py           # Deserialization and prediction wrapper
│
├── models/
│   ├── crop_model.joblib       # Serialized Random Forest classifier
│   ├── model_metadata.json     # JSON-serialized model stats
│   └── evaluation/             # Evaluated metrics files, text reports & plots
│
├── templates/
│   ├── base.html               # Shared Jinja base template
│   ├── index.html              # Homepage with recommendation form
│   ├── result.html             # Crop recommendation results page
│   ├── about.html              # About page mapping technical details
│   └── error.html              # Custom user error panels
│
└── static/
    ├── css/
    │   └── style.css           # Premium responsive stylesheet
    ├── js/
    │   └── script.js           # Submissions loading spinner script
    └── images/                 # Theme icons and generated plots
```

---

## 8. Installation Instructions (Windows)

Follow these steps to set up the project on your Windows machine:

1.  **Clone the repository**:
    ```powershell
    git clone <your-repository-url>
    cd OptiCrop
    ```

2.  **Create a virtual environment**:
    ```powershell
    C:\Users\anilk\AppData\Local\Programs\Python\Python310\python.exe -m venv .venv
    ```

3.  **Activate the virtual environment**:
    ```powershell
    .venv\Scripts\activate
    ```

4.  **Install dependencies**:
    ```powershell
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    ```

---

## 9. Execution Instructions

### Run the Data Analysis:
```powershell
.venv\Scripts\python.exe src\data_analysis.py
```

### Run Model Training and Comparison:
```powershell
.venv\Scripts\python.exe src\train_model.py
```

### Save the Production Model:
```powershell
.venv\Scripts\python.exe src\final_model.py
```

### Run Backend Unit Tests:
```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Start the Local Flask Server:
```powershell
.venv\Scripts\python.exe app.py
```
After launching, open your browser and navigate to `http://127.0.0.1:5000`.

---

## 10. Example Input & Output Verification

### Verifying the Rice Example:
Input parameters:
*   Nitrogen (N) = `90`
*   Phosphorus (P) = `42`
*   Potassium (K) = `43`
*   Temperature = `20.87`
*   Humidity = `82.00`
*   pH Level = `6.50`
*   Rainfall = `202.93`

**Expected Output**: **`Rice`** (Verification completed successfully).

---

## 11. API Specifications

### POST /api/predict
Accepts JSON parameters and returns crop recommendations.
*   **Request Headers**: `Content-Type: application/json`
*   **Example Request Body**:
    ```json
    {"N": 90, "P": 42, "K": 43, "temperature": 20.87, "humidity": 82.0, "ph": 6.5, "rainfall": 202.93}
    ```
*   **Success Response (200 OK)**:
    ```json
    {"success": true, "prediction": "rice", "inputs": {...}}
    ```

### GET /health
Returns status of the web service and model loading state.
*   **Response (200 OK)**:
    ```json
    {"status": "healthy", "model_loaded": true}
    ```

### GET /api/model-info
Returns details about the trained model.
*   **Response (200 OK)**:
    ```json
    {"project_name": "OptiCrop", "model_type": "Random Forest Classifier", ...}
    ```

---

## 12. Deployment Guidelines
For production environments, the app is configured to use the WSGI server `gunicorn`. The directory includes a `Procfile` ready for deployments on PaaS hosts like Render or Railway.
Command:
```bash
gunicorn app:app
```
*Note: Make sure to set `DEBUG = False` in the environment configurations.*

---

## 13. Limitations & Disclaimers
*   **Scope**: Recommendations are based solely on patterns in the offline project dataset.
*   **Agronomic Limitations**: The model does not account for subsoil microbiome variables, irrigation drainage systems, or regional pest occurrences.
*   **Non-Guarantee**: Predictions are not guarantees of crop yield. They are designed to support, not replace, localized soil assessments and agricultural expert advisory.

---

## 14. Screenshots Section
*(Place your web screenshots here to showcase your project layout)*
- `Screenshot 1: Homepage & Form`
- `Screenshot 2: Prediction Result Screen`
- `Screenshot 3: About & Model Statistics`
