"""
LightGBM model training module
"""

import numpy as np
import pickle
from sklearn.metrics import accuracy_score, log_loss

try:
    from ..config import MODEL_DIR, LIGHTGBM_PARAMS
except ImportError:
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import MODEL_DIR, LIGHTGBM_PARAMS


try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False


def train_lightgbm(X_train, y_train, X_test, cat_cols, cv_folds, model_name="lightgbm_model"):
    """
    Train LightGBM model with cross-validation
    
    Args:
        X_train: Training features
        y_train: Training target
        X_test: Test features
        cat_cols: List of categorical column names
        cv_folds: Cross-validation fold generator
        model_name: Name for saving the model
    
    Returns:
        oof_predictions: Out-of-fold predictions (probabilities)
        test_predictions: Test predictions (probabilities, averaged across folds)
        scores: List of dictionaries with fold scores
    """
    if not LIGHTGBM_AVAILABLE:
        print("Warning: LightGBM not available. Install with: pip install lightgbm")
        return None, None, None
    
    print("\n" + "="*60)
    print("Training LightGBM...")
    print("="*60)
    
    n_classes = y_train.nunique()
    oof_predictions = np.zeros((X_train.shape[0], n_classes))
    test_predictions = np.zeros((X_test.shape[0], n_classes))
    scores = []
    models = []
    
    for fold, (train_idx, val_idx) in enumerate(cv_folds.split(X_train, y_train)):
        print(f"\nFold {fold + 1}/{cv_folds.n_splits}")
        
        X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
        
        # Update params with number of classes
        params = LIGHTGBM_PARAMS.copy()
        params['num_class'] = n_classes
        
        train_data = lgb.Dataset(X_tr, label=y_tr, categorical_feature=cat_cols if cat_cols else None)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        model = lgb.train(
            params,
            train_data,
            num_boost_round=500,
            valid_sets=[val_data],
            callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(100)]
        )
        
        # Predictions
        val_pred = model.predict(X_val, num_iteration=model.best_iteration)
        test_pred = model.predict(X_test, num_iteration=model.best_iteration)
        
        oof_predictions[val_idx] = val_pred
        test_predictions += test_pred / cv_folds.n_splits
        
        # Evaluation
        val_pred_class = np.argmax(val_pred, axis=1)
        acc = accuracy_score(y_val, val_pred_class)
        ll = log_loss(y_val, val_pred)
        scores.append({'fold': fold + 1, 'accuracy': acc, 'log_loss': ll})
        print(f"Fold {fold + 1} - Accuracy: {acc:.4f}, Log Loss: {ll:.4f}")
        
        models.append(model)
    
    # Overall metrics
    oof_pred_class = np.argmax(oof_predictions, axis=1)
    overall_acc = accuracy_score(y_train, oof_pred_class)
    overall_ll = log_loss(y_train, oof_predictions)
    
    print(f"\nLightGBM OOF Accuracy: {overall_acc:.4f}")
    print(f"LightGBM OOF Log Loss: {overall_ll:.4f}")
    
    # Save best model
    best_model = models[0]
    model_path = f"{MODEL_DIR}/{model_name}.pkl"
    pickle.dump(best_model, open(model_path, "wb"))
    print(f"Model saved to {model_path}")
    
    return oof_predictions, test_predictions, scores

