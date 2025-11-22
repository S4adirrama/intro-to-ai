"""
Utility functions for model training and evaluation
"""

import numpy as np
from sklearn.metrics import accuracy_score, log_loss


def evaluate_predictions(y_true, y_pred_proba, y_pred=None):
    """
    Evaluate predictions with accuracy and log loss
    
    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        y_pred: Predicted labels (optional, will compute from probabilities if None)
    
    Returns:
        Dictionary with accuracy and log_loss
    """
    if y_pred is None:
        y_pred = np.argmax(y_pred_proba, axis=1)
    
    acc = accuracy_score(y_true, y_pred)
    ll = log_loss(y_true, y_pred_proba)
    
    return {'accuracy': acc, 'log_loss': ll, 'predictions': y_pred}

