"""
Ensemble (stacking) module
"""

import numpy as np
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

try:
    from .config import MODEL_DIR, META_LEARNER_PARAMS
except ImportError:
    from config import MODEL_DIR, META_LEARNER_PARAMS


def train_meta_learner(oof_predictions_list, y_train, model_name="meta_learner"):
    """
    Train meta-learner (stacking) on out-of-fold predictions
    
    Args:
        oof_predictions_list: List of out-of-fold predictions from base models
        y_train: Training target
        model_name: Name for saving the model
    
    Returns:
        meta_model: Trained meta-learner
    """
    print("\n" + "="*60)
    print("Training Meta-Learner (Stacking)...")
    print("="*60)
    
    # Stack all OOF predictions
    meta_features = np.hstack([pred for pred in oof_predictions_list if pred is not None])
    
    print(f"Meta-features shape: {meta_features.shape}")
    
    # Train logistic regression as meta-learner
    meta_model = LogisticRegression(**META_LEARNER_PARAMS)
    
    meta_model.fit(meta_features, y_train)
    
    # Evaluate meta-learner
    meta_pred = meta_model.predict(meta_features)
    meta_pred_proba = meta_model.predict_proba(meta_features)
    
    acc = accuracy_score(y_train, meta_pred)
    ll = log_loss(y_train, meta_pred_proba)
    
    print(f"Meta-Learner Accuracy: {acc:.4f}")
    print(f"Meta-Learner Log Loss: {ll:.4f}")
    
    # Save meta-model
    model_path = f"{MODEL_DIR}/{model_name}.pkl"
    pickle.dump(meta_model, open(model_path, "wb"))
    print(f"Meta-learner saved to {model_path}")
    
    return meta_model


def generate_ensemble_predictions(test_predictions_list, meta_model):
    """
    Generate final ensemble predictions using meta-learner
    
    Args:
        test_predictions_list: List of test predictions from base models
        meta_model: Trained meta-learner
    
    Returns:
        ensemble_pred: Final class predictions
        ensemble_pred_proba: Final class probabilities
    """
    print("\n" + "="*60)
    print("Generating Final Ensemble Predictions...")
    print("="*60)
    
    # Stack all test predictions
    meta_test_features = np.hstack([pred for pred in test_predictions_list if pred is not None])
    
    # Get meta-learner predictions
    ensemble_pred_proba = meta_model.predict_proba(meta_test_features)
    ensemble_pred = np.argmax(ensemble_pred_proba, axis=1)
    
    print(f"Ensemble predictions shape: {ensemble_pred.shape}")
    
    return ensemble_pred, ensemble_pred_proba

