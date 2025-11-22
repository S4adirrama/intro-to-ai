"""
Data loading utilities
"""

import pandas as pd
import os
import sys

# Handle imports for both package and script usage
try:
    from .config import TRAIN_PATH, TEST_PATH, TARGET
except ImportError:
    from config import TRAIN_PATH, TEST_PATH, TARGET


def load_data(train_path=None, test_path=None):
    """
    Load cleaned training and test data
    
    Args:
        train_path: Path to training data CSV (default: from config)
        test_path: Path to test data CSV (default: from config)
    
    Returns:
        X_train: Training features
        y_train: Training target
        X_test: Test features
        cat_cols: List of categorical column names
    """
    train_path = train_path or TRAIN_PATH
    test_path = test_path or TEST_PATH
    
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Training file not found: {train_path}")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Test file not found: {test_path}")
    
    print("Loading data...")
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    
    print(f"Train shape: {train.shape}")
    print(f"Test shape: {test.shape}")
    
    # Separate features and target
    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET]
    X_test = test.copy()
    
    # Identify categorical columns (integer encoded)
    cat_cols = X_train.select_dtypes(include=['int64']).columns.tolist()
    # Keep only columns with low cardinality (< 50 unique values)
    cat_cols = [col for col in cat_cols 
                if X_train[col].nunique() < 50 and X_train[col].nunique() > 1]
    
    print(f"\nFeatures: {X_train.shape[1]}")
    print(f"Categorical features: {len(cat_cols)}")
    print(f"Target classes: {y_train.nunique()}")
    print(f"Target distribution:\n{y_train.value_counts()}")
    
    return X_train, y_train, X_test, cat_cols

