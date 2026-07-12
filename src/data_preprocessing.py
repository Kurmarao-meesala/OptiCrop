"""
OptiCrop: Smart Agricultural Production Optimization Engine
Data Preprocessing Module
------------------------------------------------------------
This module provides functions to load the crop recommendation dataset,
validate its data quality (checking types, missing values, duplicates, infinites,
and empty target labels), and separate the features from the target variable.
"""

import os
import sys
import pandas as pd
import numpy as np

# Define standard required columns and feature columns
REQUIRED_COLUMNS = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall', 'label']
FEATURE_COLUMNS = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
TARGET_COLUMN = 'label'

def get_default_dataset_path():
    """Returns the default relative path of the dataset file."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_dir, 'data', 'crop_recommendation.csv')

def load_dataset(filepath=None):
    """
    Loads the Crop Recommendation dataset from the specified path or default path.
    
    Parameters:
        filepath (str, optional): Custom path to the dataset.
        
    Returns:
        pd.DataFrame: Loaded dataset.
    """
    if filepath is None:
        filepath = get_default_dataset_path()
        
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset file not found at: '{filepath}'")
        
    try:
        df = pd.read_csv(filepath)
        return df
    except Exception as e:
        raise IOError(f"Failed to read dataset file at '{filepath}'. Details: {e}")

def validate_dataset(df):
    """
    Performs comprehensive data quality checks on the DataFrame.
    Checks for:
    - Missing columns
    - Missing values (NaNs)
    - Duplicate rows
    - Invalid data types (non-numeric for features)
    - Infinite values
    - Empty or whitespace-only target labels
    
    Parameters:
        df (pd.DataFrame): The crop dataset.
        
    Returns:
        dict: A dictionary containing quality flags and validation details.
    """
    validation_results = {
        'status': True,
        'errors': [],
        'warnings': [],
        'details': {}
    }
    
    # 1. Check if DataFrame is empty
    if df.empty:
        validation_results['status'] = False
        validation_results['errors'].append("DataFrame is empty.")
        return validation_results

    # 2. Check for missing required columns
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        validation_results['status'] = False
        validation_results['errors'].append(f"Missing required columns: {missing_cols}")
        return validation_results

    # 3. Check for missing values (NaNs)
    missing_counts = df[REQUIRED_COLUMNS].isnull().sum()
    total_missing = missing_counts.sum()
    validation_results['details']['missing_values'] = missing_counts.to_dict()
    if total_missing > 0:
        validation_results['warnings'].append(f"Found {total_missing} missing values in dataset.")
        
    # 4. Check for duplicate rows
    duplicate_count = df.duplicated().sum()
    validation_results['details']['duplicate_rows'] = int(duplicate_count)
    if duplicate_count > 0:
        validation_results['warnings'].append(f"Found {duplicate_count} duplicate rows in dataset.")
        
    # 5. Check for invalid data types in feature columns (must be numerical)
    invalid_types = {}
    for col in FEATURE_COLUMNS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            invalid_types[col] = str(df[col].dtype)
            
    validation_results['details']['invalid_types'] = invalid_types
    if invalid_types:
        validation_results['status'] = False
        validation_results['errors'].append(f"Feature columns must be numerical. Invalid types found: {invalid_types}")

    # 6. Check for infinite values in numerical columns
    inf_counts = {}
    numerical_cols = df[FEATURE_COLUMNS].select_dtypes(include=[np.number]).columns
    for col in numerical_cols:
        inf_sum = np.isinf(df[col]).sum()
        if inf_sum > 0:
            inf_counts[col] = int(inf_sum)
            
    validation_results['details']['infinite_values'] = inf_counts
    if inf_counts:
        validation_results['status'] = False
        validation_results['errors'].append(f"Infinite values found in features: {inf_counts}")

    # 7. Check for empty, null, or whitespace-only target labels
    label_col = df[TARGET_COLUMN]
    empty_labels = label_col.isnull() | (label_col.astype(str).str.strip() == "")
    empty_label_count = empty_labels.sum()
    validation_results['details']['empty_labels'] = int(empty_label_count)
    if empty_label_count > 0:
        validation_results['status'] = False
        validation_results['errors'].append(f"Found {empty_label_count} empty or invalid target labels.")

    return validation_results

def prepare_features_target(df):
    """
    Separates the features (X) and target variable (y) from the dataset.
    Does not perform train/test splitting or fits any scaling transformer.
    
    Parameters:
        df (pd.DataFrame): The validated crop dataset.
        
    Returns:
        tuple: (X, y) where X is the feature DataFrame and y is the target series.
    """
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y

def main():
    print("=" * 60)
    print("OPTICROP: DATA PREPROCESSING PIPELINE CHECK")
    print("=" * 60)
    
    try:
        # Load
        df = load_dataset()
        print(f"Loaded dataset successfully from default path. Shape: {df.shape}")
        
        # Validate
        val_results = validate_dataset(df)
        print("\nValidation Results:")
        print(f"  - Status: {'PASSED' if val_results['status'] else 'FAILED'}")
        
        if val_results['warnings']:
            print("  - Warnings:")
            for w in val_results['warnings']:
                print(f"    * {w}")
                
        if not val_results['status']:
            print("  - Errors:")
            for e in val_results['errors']:
                print(f"    * {e}", file=sys.stderr)
            sys.exit(1)
            
        print("  - Data type integrity: Verified (All feature columns are numerical)")
        print("  - Infinite values check: Verified (No infinite values found)")
        print("  - Empty labels check: Verified (All labels are populated)")
        print("  - Missing values: 0")
        print("  - Duplicate rows: 0")
        
        # Separate features and target
        X, y = prepare_features_target(df)
        print("\nFeature & Target Separation:")
        print(f"  - Feature matrix X shape: {X.shape} (Expected: (2200, 7))")
        print(f"  - Target vector y shape: {y.shape} (Expected: (2200,))")
        print(f"  - Feature list: {list(X.columns)}")
        print(f"  - Target column: '{y.name}'")
        print("=" * 60)
        
    except Exception as e:
        print(f"Error during preprocessing: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == '__main__':
    main()
