"""
OptiCrop: Smart Agricultural Production Optimization Engine
Data Analysis Script
------------------------------------------------------------
This script loads the crop recommendation dataset, performs initial basic inspection,
checks for data quality (missing values, duplicates), and displays statistical summaries.
"""

import os
import pandas as pd
import sys

def analyze_dataset():
    # 1. Define dataset path (relative to the project root)
    # Using relative pathing based on this file's location to ensure it works across systems.
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_path = os.path.join(base_dir, 'data', 'crop_recommendation.csv')

    print("=" * 60)
    print("OPTICROP: DATA ANALYSIS PHASE")
    print("=" * 60)
    print(f"Target file path: {dataset_path}")

    # 2. Error Handling: Check if file exists
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset file not found at '{dataset_path}'", file=sys.stderr)
        print("Please ensure you have run the download step and the file is located in the data/ folder.", file=sys.stderr)
        sys.exit(1)

    # 3. Load dataset
    try:
        df = pd.read_csv(dataset_path)
    except Exception as e:
        print(f"Error: Failed to read the dataset file. Details: {e}", file=sys.stderr)
        sys.exit(1)

    # 4. Error Handling: Check if empty
    if df.empty:
        print("Error: The dataset is empty.", file=sys.stderr)
        sys.exit(1)

    # 5. Error Handling: Verify required columns
    required_columns = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall', 'label']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        print(f"Error: Missing required columns in the dataset: {missing_columns}", file=sys.stderr)
        print(f"Expected columns: {required_columns}", file=sys.stderr)
        sys.exit(1)

    print("Status: Dataset loaded successfully!\n")

    # 6. Dimensions and shape
    rows, cols = df.shape
    print("-" * 50)
    print("1. DATASET DIMENSIONS")
    print("-" * 50)
    print(f"Number of rows (samples): {rows}")
    print(f"Number of columns (features): {cols}")
    print()

    # 7. First 5 rows
    print("-" * 50)
    print("2. FIRST 5 ROWS")
    print("-" * 50)
    print(df.head().to_string())
    print()

    # 8. Column Names and Data Types
    print("-" * 50)
    print("3. COLUMNS & DATA TYPES")
    print("-" * 50)
    print(df.dtypes.to_string())
    print()

    # 9. Statistical Summary
    print("-" * 50)
    print("4. BASIC STATISTICAL INFORMATION")
    print("-" * 50)
    print(df.describe().to_string())
    print()

    # 10. Check Missing Values
    print("-" * 50)
    print("5. MISSING VALUES CHECK")
    print("-" * 50)
    missing_counts = df.isnull().sum()
    print(missing_counts.to_string())
    total_missing = missing_counts.sum()
    print(f"\nTotal missing values: {total_missing}")
    print()

    # 11. Check Duplicates
    print("-" * 50)
    print("6. DUPLICATE ROWS CHECK")
    print("-" * 50)
    duplicate_count = df.duplicated().sum()
    print(f"Number of duplicate rows: {duplicate_count}")
    print()

    # 12. Class Labels analysis
    print("-" * 50)
    print("7. CROP LABELS (TARGET CLASSES) ANALYSIS")
    print("-" * 50)
    unique_crops = df['label'].unique()
    num_classes = len(unique_crops)
    print(f"Number of unique crop classes: {num_classes}")
    print("\nCrop classes:")
    print(", ".join(sorted(unique_crops)))
    print()

    # 13. Sample distribution per crop class
    print("-" * 50)
    print("8. SAMPLES PER CROP CLASS")
    print("-" * 50)
    print(df['label'].value_counts().to_string())
    print("=" * 60)

if __name__ == '__main__':
    analyze_dataset()
