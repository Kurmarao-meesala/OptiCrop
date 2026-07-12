"""
OptiCrop: Smart Agricultural Production Optimization Engine
Model Training and Comparison Script
------------------------------------------------------------
Trains KNN, Logistic Regression, Decision Tree, and Random Forest models
using pipelines to avoid data leakage. Evaluates models using cross-validation
and test sets, and saves metrics, classification reports, and confusion matrices.
"""

import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
# Use 'Agg' non-interactive backend
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# Scikit-learn imports
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Import preprocessing utility
from data_preprocessing import load_dataset, validate_dataset, prepare_features_target

def split_dataset(X, y):
    """
    Performs train/test split with stratify=y, test_size=0.20, and random_state=42.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test

def create_models():
    """
    Initializes base classifiers and pipelines to prevent data leakage.
    - KNN and Logistic Regression use a standard scaler inside a Pipeline.
    - Decision Tree and Random Forest do not require feature scaling.
    """
    models = {
        "K-Nearest Neighbors": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier())
        ]),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42))
        ]),
        "Decision Tree": Pipeline([
            ("classifier", DecisionTreeClassifier(random_state=42))
        ]),
        "Random Forest": Pipeline([
            ("classifier", RandomForestClassifier(random_state=42))
        ])
    }
    return models

def evaluate_cross_validation(model, X_train, y_train):
    """
    Computes 5-fold Stratified K-Fold cross validation on the training set.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy', n_jobs=-1)
    return np.mean(scores), np.std(scores)

def train_and_evaluate_model(name, model, X_train, X_test, y_train, y_test):
    """
    Trains a model, records training and inference times, and calculates metrics on the test set.
    """
    # Record Training Time
    start_train = time.perf_counter()
    model.fit(X_train, y_train)
    end_train = time.perf_counter()
    train_time = end_train - start_train

    # Record Inference Time
    start_pred = time.perf_counter()
    y_pred = model.predict(X_test)
    end_pred = time.perf_counter()
    pred_time = end_pred - start_pred

    # Calculate Test Metrics
    test_acc = accuracy_score(y_test, y_pred)
    macro_prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
    macro_rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
    macro_f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)

    weighted_prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    weighted_rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    weighted_f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    # Classification Report
    cls_report = classification_report(y_test, y_pred, zero_division=0)

    # Confusion Matrix
    conf_mat = confusion_matrix(y_test, y_pred)

    results = {
        "Test Accuracy": test_acc,
        "Macro Precision": macro_prec,
        "Macro Recall": macro_rec,
        "Macro F1": macro_f1,
        "Weighted Precision": weighted_prec,
        "Weighted Recall": weighted_rec,
        "Weighted F1": weighted_f1,
        "Training Time": train_time,
        "Prediction Time": pred_time,
        "Classification Report": cls_report,
        "Confusion Matrix": conf_mat
    }

    return results

def save_classification_report(output_dir, name, report):
    """Saves the classification report text file."""
    filename = name.lower().replace(" ", "_") + "_classification_report.txt"
    filepath = output_dir / filename
    with open(filepath, "w") as f:
        f.write(f"=== {name} Classification Report ===\n")
        f.write(report)
    print(f"  - Saved report: {filepath.name}")

def save_confusion_matrix(output_dir, name, conf_mat, labels):
    """Generates and saves a confusion matrix heatmap."""
    filename = name.lower().replace(" ", "_") + "_confusion_matrix.png"
    filepath = output_dir / filename

    plt.figure(figsize=(12, 10))
    sns.heatmap(
        conf_mat, annot=True, fmt='d', cmap='YlGn',
        xticklabels=labels, yticklabels=labels,
        linewidths=0.5, linecolor='lightgray'
    )
    plt.title(f'{name} Confusion Matrix', fontsize=16, fontweight='bold', pad=15)
    plt.xlabel('Predicted Crop', fontsize=12, fontweight='bold')
    plt.ylabel('True Crop', fontsize=12, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(filepath, dpi=150)
    plt.close()
    print(f"  - Saved matrix plot: {filepath.name}")

def compare_models(results_df, output_dir):
    """
    Generates comparison plots for Test Accuracy, Macro F1, and CV Mean Accuracy.
    """
    plots_to_generate = [
        ("Test Accuracy", "test_accuracy_comparison.png", "#2E7D32"),
        ("Macro F1", "macro_f1_comparison.png", "#E65100"),
        ("CV Mean Accuracy", "cv_accuracy_comparison.png", "#0D47A1")
    ]

    for metric, filename, color in plots_to_generate:
        plt.figure(figsize=(10, 6))
        # Sort values to make the comparison visually clear
        sorted_df = results_df.sort_values(metric, ascending=False)
        sns.barplot(data=sorted_df, x='Model', y=metric, color=color, edgecolor='black', width=0.5)
        
        plt.title(f'Model Comparison: {metric}', fontsize=15, fontweight='bold', pad=15)
        plt.xlabel('Model', fontsize=12, fontweight='bold')
        plt.ylabel(metric, fontsize=12, fontweight='bold')
        plt.ylim(0, 1.05)
        
        # Add labels on top of the bars
        for idx, row in sorted_df.iterrows():
            plt.text(
                row.name, row[metric] + 0.01, f"{row[metric]:.4f}",
                ha='center', fontsize=11, fontweight='bold'
            )
            
        plt.tight_layout()
        plt.savefig(output_dir / filename, dpi=150)
        plt.close()
        print(f"  - Saved comparison plot: {filename}")

def main():
    print("=" * 60)
    print("OPTICROP: MACHINE LEARNING TRAINING & EVALUATION")
    print("=" * 60)

    # 1. Define paths using Pathlib
    base_dir = Path(__file__).resolve().parent.parent
    eval_dir = base_dir / "models" / "evaluation"
    img_dir = base_dir / "static" / "images" / "model_evaluation"

    # Create directories
    eval_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    # 2. Load and validate data
    try:
        df = load_dataset()
        val_results = validate_dataset(df)
        if not val_results['status']:
            print(f"Error: Dataset validation failed: {val_results['errors']}")
            return
        
        X, y = prepare_features_target(df)
    except Exception as e:
        print(f"Error loading and preprocessing: {e}")
        return

    # 3. Train/Test Split
    X_train, X_test, y_train, y_test = split_dataset(X, y)
    print("Dataset Split Details:")
    print(f"  - X_train Shape: {X_train.shape} (Expected: (1760, 7))")
    print(f"  - X_test Shape: {X_test.shape} (Expected: (440, 7))")
    print(f"  - y_train Shape: {y_train.shape} (Expected: (1760,))")
    print(f"  - y_test Shape: {y_test.shape} (Expected: (440,))")
    
    # Class balance verification
    train_dist = y_train.value_counts()
    test_dist = y_test.value_counts()
    print(f"  - Class stratification verification: Train has {train_dist.min()}-{train_dist.max()} samples per crop.")
    print(f"  - Class stratification verification: Test has {test_dist.min()}-{test_dist.max()} samples per crop.")
    print("-" * 60)

    # Get sorted crop labels for confusion matrix visualization
    unique_crops = sorted(y.unique())

    # 4. Initialize models
    models = create_models()
    comparison_data = []
    
    # 5. Evaluate models
    for name, pipeline in models.items():
        print(f"\nEvaluating: {name}...")
        
        # Cross-validation (on Training Data only)
        cv_mean, cv_std = evaluate_cross_validation(pipeline, X_train, y_train)
        print(f"  - 5-Fold CV Accuracy: {cv_mean:.4f} (+/- {cv_std:.4f})")

        # Test set evaluation
        metrics = train_and_evaluate_model(name, pipeline, X_train, X_test, y_train, y_test)
        print(f"  - Test Set Accuracy:  {metrics['Test Accuracy']:.4f}")
        print(f"  - Macro F1-Score:     {metrics['Macro F1']:.4f}")
        print(f"  - Training Time:      {metrics['Training Time']:.4f}s")
        print(f"  - Prediction Time:    {metrics['Prediction Time']:.4f}s")

        # Save classification report
        save_classification_report(eval_dir, name, metrics["Classification Report"])

        # Save confusion matrix
        save_confusion_matrix(eval_dir, name, metrics["Confusion Matrix"], unique_crops)

        # Record metrics for comparison CSV
        comparison_data.append({
            "Model": name,
            "CV Mean Accuracy": cv_mean,
            "CV Std Accuracy": cv_std,
            "Test Accuracy": metrics["Test Accuracy"],
            "Macro Precision": metrics["Macro Precision"],
            "Macro Recall": metrics["Macro Recall"],
            "Macro F1": metrics["Macro F1"],
            "Weighted Precision": metrics["Weighted Precision"],
            "Weighted Recall": metrics["Weighted Recall"],
            "Weighted F1": metrics["Weighted F1"],
            "Training Time": metrics["Training Time"],
            "Prediction Time": metrics["Prediction Time"]
        })

    # 6. Save Comparison CSV
    results_df = pd.DataFrame(comparison_data)
    # Sort models by Test Accuracy descending
    results_df = results_df.sort_values(by="Test Accuracy", ascending=False)
    results_csv_path = eval_dir / "model_comparison.csv"
    results_df.to_csv(results_csv_path, index=False)
    print(f"\nSaved model comparisons to: {results_csv_path.name}")

    # 7. Generate Comparison Plots
    print("\nGenerating model comparison plots...")
    # Set model name as index for easy plotting
    plot_df = results_df.copy().reset_index(drop=True)
    compare_models(plot_df, img_dir)
    
    print("\nSummary Table:")
    print(results_df[["Model", "CV Mean Accuracy", "Test Accuracy", "Macro F1", "Training Time"]].to_string(index=False))
    print("=" * 60)

if __name__ == "__main__":
    main()
