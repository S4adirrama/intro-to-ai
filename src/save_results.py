"""
Result saving utilities
"""

import pandas as pd
import numpy as np

try:
    from .config import PREDICTION_DIR, REPORT_DIR
except ImportError:
    from config import PREDICTION_DIR, REPORT_DIR


def save_predictions(ensemble_pred, ensemble_pred_proba, target_name="OfficeCategory", save_submission=True):
    """
    Save ensemble predictions and probabilities
    
    Args:
        ensemble_pred: Final class predictions
        ensemble_pred_proba: Final class probabilities
        target_name: Name of target column
        save_submission: Whether to create submission.csv file
    """
    print("\n" + "="*60)
    print("Saving Results...")
    print("="*60)
    
    # Save ensemble predictions
    submission = pd.DataFrame({
        target_name: ensemble_pred
    })
    pred_path = f"{PREDICTION_DIR}/ensemble_predictions.csv"
    submission.to_csv(pred_path, index=False)
    print(f"Saved ensemble predictions to {pred_path}")
    
    # Save prediction probabilities
    proba_df = pd.DataFrame(
        ensemble_pred_proba, 
        columns=[f'Class_{i}' for i in range(ensemble_pred_proba.shape[1])]
    )
    proba_path = f"{PREDICTION_DIR}/ensemble_probabilities.csv"
    proba_df.to_csv(proba_path, index=False)
    print(f"Saved prediction probabilities to {proba_path}")
    
    # Save submission file with Id column (1-indexed)
    if save_submission:
        submission_file = pd.DataFrame({
            'Id': range(1, len(ensemble_pred) + 1),  # 1-indexed IDs
            target_name: ensemble_pred
        })
        submission_path = "submission.csv"
        submission_file.to_csv(submission_path, index=False)
        print(f"Saved submission file to {submission_path}")


def generate_report(base_scores, n_folds, random_state, target_name):
    """
    Generate training report
    
    Args:
        base_scores: List of score lists from base models
        n_folds: Number of CV folds
        random_state: Random state used
        target_name: Name of target column
    """
    model_names = ['CatBoost', 'XGBoost', 'LightGBM']
    report_lines = [
        "# Ensemble Model Training Report\n\n",
        f"## Configuration\n",
        f"- Target: {target_name}\n",
        f"- Cross-Validation Folds: {n_folds}\n",
        f"- Random State: {random_state}\n",
        f"\n## Base Model Performance\n\n"
    ]
    
    for i, (name, scores) in enumerate(zip(model_names, base_scores)):
        if scores:
            report_lines.append(f"### {name}\n\n")
            for score in scores:
                report_lines.append(
                    f"- Fold {score['fold']}: "
                    f"Accuracy={score['accuracy']:.4f}, "
                    f"Log Loss={score['log_loss']:.4f}\n"
                )
            
            # Calculate average
            avg_acc = np.mean([s['accuracy'] for s in scores])
            avg_ll = np.mean([s['log_loss'] for s in scores])
            report_lines.append(
                f"- **Average**: Accuracy={avg_acc:.4f}, "
                f"Log Loss={avg_ll:.4f}\n\n"
            )
    
    report_lines.append("\n## Ensemble\n\n")
    report_lines.append("- Method: Stacking with Logistic Regression meta-learner\n")
    report_lines.append(f"- Number of base models: {sum(1 for s in base_scores if s)}\n")
    
    report_path = f"{REPORT_DIR}/training_report.md"
    with open(report_path, "w") as f:
        f.writelines(report_lines)
    
    print(f"Saved training report to {report_path}")

