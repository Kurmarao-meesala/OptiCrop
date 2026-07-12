"""
OptiCrop: Smart Agricultural Production Optimization Engine
Final Model Training and Serialization Script
------------------------------------------------------------
Trains the selected Random Forest model on the complete validated dataset,
serializes it using Joblib, extracts evaluation metrics from Phase 5/6,
and saves the model metadata as a JSON file.
"""

import os
import sys
import json
import datetime
from pathlib import Path
import pandas as pd
import joblib
import sklearn
from sklearn.ensemble import RandomForestClassifier

# Reuse existing preprocessing functions
from data_preprocessing import load_dataset, validate_dataset, prepare_features_target

def train_production_model(X, y):
    """
    Trains a fresh Random Forest classifier on the entire dataset.
    """
    print("Training final production model on the complete dataset...")
    # Selected configuration from Phase 5/6
    rf_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
    
    rf_model.fit(X, y)
    print("Model training complete.")
    return rf_model

def save_model_artifact(model, filepath):
    """
    Serializes the model artifact to disk using joblib.
    """
    print(f"Saving model to: {filepath}")
    try:
        # Ensure parent directory exists
        filepath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, filepath)
        print("Model artifact successfully saved.")
    except Exception as e:
        print(f"Error: Failed to save model artifact. Details: {e}", file=sys.stderr)
        sys.exit(1)

def load_metrics_from_csv(csv_path):
    """
    Loads Phase 5/6 evaluation metrics for Random Forest from model_comparison.csv.
    """
    if not csv_path.exists():
        print(f"Warning: Evaluation comparison CSV not found at '{csv_path}'. Using default placeholder values.", file=sys.stderr)
        return {
            "official_test_accuracy_from_phase_6": None,
            "official_cv_mean_accuracy_from_phase_6": None,
            "official_macro_f1_from_phase_6": None
        }
        
    try:
        df = pd.read_csv(csv_path)
        # Filter for Random Forest row
        rf_row = df[df['Model'] == 'Random Forest']
        if rf_row.empty:
            print("Warning: Random Forest metrics not found in CSV. Using placeholders.", file=sys.stderr)
            return {
                "official_test_accuracy_from_phase_6": None,
                "official_cv_mean_accuracy_from_phase_6": None,
                "official_macro_f1_from_phase_6": None
            }
            
        metrics = {
            "official_test_accuracy_from_phase_6": float(rf_row['Test Accuracy'].values[0]),
            "official_cv_mean_accuracy_from_phase_6": float(rf_row['CV Mean Accuracy'].values[0]),
            "official_macro_f1_from_phase_6": float(rf_row['Macro F1'].values[0])
        }
        return metrics
    except Exception as e:
        print(f"Warning: Failed to parse evaluation comparison CSV. Details: {e}", file=sys.stderr)
        return {
            "official_test_accuracy_from_phase_6": None,
            "official_cv_mean_accuracy_from_phase_6": None,
            "official_macro_f1_from_phase_6": None
        }

def save_model_metadata(filepath, X, y, metrics):
    """
    Generates and saves the model metadata JSON file.
    """
    metadata = {
        "project_name": "OptiCrop: Smart Agricultural Production Optimization Engine",
        "model_type": "Random Forest Classifier",
        "model_library": "scikit-learn",
        "sklearn_version": sklearn.__version__,
        "training_date": datetime.date.today().isoformat(),
        "number_of_training_samples": len(X),
        "number_of_features": len(X.columns),
        "feature_names": list(X.columns),
        "feature_order": list(X.columns),
        "target_name": y.name,
        "number_of_crop_classes": int(y.nunique()),
        "crop_classes": sorted(list(y.unique())),
        "random_state": 42,
        "n_estimators": 100,
        "official_test_accuracy_from_phase_6": metrics["official_test_accuracy_from_phase_6"],
        "official_cv_mean_accuracy_from_phase_6": metrics["official_cv_mean_accuracy_from_phase_6"],
        "official_macro_f1_from_phase_6": metrics["official_macro_f1_from_phase_6"]
    }
    
    try:
        with open(filepath, 'w') as f:
            json.dump(metadata, f, indent=4)
        print(f"Model metadata successfully saved to: {filepath}")
    except Exception as e:
        print(f"Error: Failed to save model metadata. Details: {e}", file=sys.stderr)
        sys.exit(1)

def main():
    print("=" * 60)
    print("OPTICROP: FINAL MODEL TRAINING & PERSISTENCE")
    print("=" * 60)

    # Setup Pathlib paths
    base_dir = Path(__file__).resolve().parent.parent
    model_path = base_dir / "models" / "crop_model.joblib"
    metadata_path = base_dir / "models" / "model_metadata.json"
    comparison_csv_path = base_dir / "models" / "evaluation" / "model_comparison.csv"

    # 1. Load and validate full dataset
    try:
        df = load_dataset()
        val_results = validate_dataset(df)
        if not val_results['status']:
            print(f"Error: Dataset validation failed: {val_results['errors']}", file=sys.stderr)
            sys.exit(1)
        X, y = prepare_features_target(df)
    except Exception as e:
        print(f"Error loading dataset: {e}", file=sys.stderr)
        sys.exit(1)

    # 2. Train model on ALL data
    rf_model = train_production_model(X, y)

    # 3. Save model artifact
    save_model_artifact(rf_model, model_path)

    # 4. Load evaluation metrics and save metadata
    metrics = load_metrics_from_csv(comparison_csv_path)
    save_model_metadata(metadata_path, X, y, metrics)

    # 5. Verification checks
    if model_path.exists():
        file_size_bytes = model_path.stat().st_size
        file_size_kb = file_size_bytes / 1024
        print(f"\nVerification:")
        print(f"  - Model file exists: True")
        print(f"  - Model size: {file_size_bytes} bytes ({file_size_kb:.2f} KB)")
        print(f"  - Model file is non-empty: {file_size_bytes > 0}")
    else:
        print("Error: Model verification failed. File does not exist.", file=sys.stderr)
        sys.exit(1)
        
    print("\nNote on evaluation metrics:")
    print("  * Retraining uses the full dataset to leverage all available data for production.")
    print("  * No test-set evaluation was performed on this retrained model to avoid data leakage.")
    print("  * The metrics saved in metadata are the official evaluation metrics from Phase 5/6.")
    print("=" * 60)

if __name__ == '__main__':
    main()
