# OptiCrop: Smart Agricultural Production Optimization Engine
## Project Report & Design Document
**Course Requirement: B.Tech Computer Science & Engineering**

---

### Abstract
Agriculture is the backbone of the economy, but it faces challenges due to soil depletion, climate change, and traditional unscientific practices. Precision agriculture uses data-driven machine learning models to help. This project, **OptiCrop**, is a smart recommendation system. It analyzes soil macronutrients (Nitrogen, Phosphorus, Potassium) and climatic indicators (temperature, humidity, pH, rainfall) to suggest the most suitable crop for planting. 

We compared four classification models: K-Nearest Neighbors (KNN), Logistic Regression, Decision Tree, and Random Forest. Random Forest was the best-performing model, with a cross-validation accuracy of 99.38% and a test-set accuracy of 99.55%. The model was saved using Joblib and integrated into a Flask web application with a responsive Bootstrap 5 interface.

---

### 1. Introduction
Modern agriculture relies on data-driven decisions to increase efficiency. Knowing what crop matches specific soil and weather conditions helps reduce crop failure and optimize resource use. This project implements a crop recommendation engine. It bridges data science and farming by providing an easy-to-use web interface for predictions.

---

### 2. Problem Statement
Traditional farming often relies on guesswork or outdated crop choices, ignoring changing soil nutrient levels and climate conditions. This causes issues like:
*   Over-fertilization of nitrogen, phosphorus, and potassium (NPK), which damages the soil.
*   Crop failure due to planting in unsuitable temperatures or rain conditions.
*   Reduced farm income and inefficient land use.

---

### 3. Objectives
*   Develop an automated machine learning classifier for crop selection.
*   Train, compare, and validate multiple supervised classification algorithms (KNN, Logistic Regression, Decision Tree, and Random Forest).
*   Encapsulate preprocessing steps to prevent data leakage during cross-validation.
*   Serialize the best model and build a Flask API backend.
*   Create a responsive, user-friendly frontend using Bootstrap 5.

---

### 4. Existing System Limitations
Existing agricultural recommendations often use lookup tables or basic rules:
*   **Static Rules**: They do not adjust to real-time, non-linear environmental changes.
*   **Unscaled Analysis**: Treating all parameters equally, despite their different weights.
*   **Accessibility**: Many agricultural tools lack a modern, mobile-friendly interface for field use.

---

### 5. Proposed System
The proposed **OptiCrop** system uses machine learning:
*   **Multi-Parametric Evaluation**: Simultaneously evaluates soil chemistry (N, P, K) and environmental metrics (temperature, humidity, pH, rainfall).
*   **Random Forest Classifier**: Captures non-linear decision boundaries.
*   **Flask Web Server**: Integrates the model with both a browser-based UI and a JSON API.
*   **Input Bounds Checks**: Rejects out-of-range inputs to ensure reliability.

---

### 6. System Architecture

```text
  +------------------+     POST /predict     +-------------------+
  |  HTML Form UI /  | --------------------> |   Flask Backend   |
  |  REST JSON Client| <-------------------- |     (app.py)      |
  +------------------+     JSON / HTML       +-------------------+
                                                       |
                                                       | Calls
                                                       v
  +------------------+                       +-------------------+
  | serialized Model | <-------------------- | Prediction Module |
  | (.joblib File)   |   joblib.load()       |  (prediction.py)  |
  +------------------+                       +-------------------+
```

---

### 7. Dataset Description
The dataset contains 2,200 samples with 8 features:
1.  **Nitrogen (N)**: Nitrogen content ratio in soil (mg/kg).
2.  **Phosphorus (P)**: Phosphorus content ratio in soil (mg/kg).
3.  **Potassium (K)**: Potassium content ratio in soil (mg/kg).
4.  **Temperature**: Ambient temperature in °C.
5.  **Humidity**: Relative humidity in %.
6.  **pH Level**: Acidity/alkalinity of the soil.
7.  **Rainfall**: Rainfall volume in mm.
8.  **Label**: Recommended crop class (Target variable, 22 unique crops).

The dataset is perfectly balanced, containing exactly 100 samples per crop class.

---

### 8. Data Preprocessing & Validation
*   **Clean Data**: Checks confirmed 0 missing values, 0 duplicate rows, and no infinite numbers.
*   **Data Leakage Prevention**: Features were separated from targets before any scaling. Scaling parameters (using `StandardScaler` inside Scikit-learn pipelines) were fitted only on the training folds.

---

### 9. Exploratory Data Analysis (EDA)
Key findings from EDA:
*   **Nutrient Correlation**: Phosphorus (P) and Potassium (K) show a strong positive correlation of `0.736`. Grapes and apples require high amounts of both nutrients.
*   **Water Needs**: Rice has the highest water requirement (average rainfall `236 mm`), followed by Coconut (`176 mm`).
*   **Soil pH Preferences**: Chickpeas prefer slightly alkaline soils (pH `7.34`), while Mango and Kidney Beans prefer acidic soils (pH `5.75`).

---

### 10. Algorithms Used
*   **K-Nearest Neighbors (KNN)**: Classifies points based on distance metrics.
*   **Logistic Regression**: Used as a baseline linear model.
*   **Decision Tree**: Uses a tree structure of decisions.
*   **Random Forest**: An ensemble of decision trees that reduces variance and improves accuracy.

---

### 11. Evaluation Methodology
Models were evaluated using two steps:
1.  **5-Fold Stratified Cross-Validation**: Performed only on the training set to check stability.
2.  **Test Set Validation**: Evaluated on an isolated 20% test split ($N=440$) using accuracy, precision, recall, and F1-score.

---

### 12. Results & Discussion

| Model | CV Mean Accuracy | Test Accuracy | Macro F1-Score |
| :--- | :--- | :--- | :--- |
| **Random Forest** | **0.9938** | **0.9955** | **0.9955** |
| **Decision Tree** | 0.9852 | 0.9795 | 0.9794 |
| **K-Nearest Neighbors** | 0.9653 | 0.9795 | 0.9793 |
| **Logistic Regression** | 0.9682 | 0.9727 | 0.9725 |

---

### 13. Selected Model
Random Forest was chosen because it achieved the highest test accuracy (99.55%) and the lowest cross-validation variance ($\sigma = 0.0061$). It is well-suited for the multi-class dataset and runs predictions instantly.

---

### 14. Software Implementation

#### Flask Backend:
*   `app.py` pre-loads the model once at startup to save resources.
*   It exposes standard HTML rendering routes alongside RESTful JSON API endpoints.

#### Frontend Interface:
*   Created with Bootstrap 5 and custom CSS for mobile responsiveness.
*   JavaScript validates form bounds, prevents double submissions, and shows loading animations.

---

### 15. Testing & Verification
The application was tested against 22 test cases using Python's `unittest` module:
*   Checks for homepage redirects, about routes, health indicators, API returns, empty forms, and malformed JSON.
*   **Verification Case**: Input values `N=90, P=42, K=43, Temp=20.87, Hum=82, pH=6.5, Rain=202.93` return **`Rice`** as expected.

---

### 16. Future Enhancements
*   **Sensor Integration**: Connecting the web engine to IoT hardware for real-time soil analysis.
*   **Live Weather API**: Pulling local weather forecasts to automate environmental metrics.
*   **Larger Regional Datasets**: Extending the model to support local regional soil conditions.

---

### 17. References
1.  Ingle, A. (2020). *Crop Recommendation Dataset*. Kaggle.
2.  Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.
3.  Grinberg, M. (2018). *Flask Web Development*. O'Reilly Media.
