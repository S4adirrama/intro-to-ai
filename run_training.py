#!/usr/bin/env python3
"""Run ensemble training and display accuracy scores"""

import sys
import os
import warnings
warnings.filterwarnings('ignore')

# Add project root and src to path
project_root = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(project_root, 'src')
sys.path.insert(0, project_root)
sys.path.insert(0, src_path)

# Change to project root for relative paths
os.chdir(project_root)

# Import modules
from sklearn.model_selection import StratifiedKFold
from config import TARGET, RANDOM_STATE, N_FOLDS
from data_loader import load_data
from models import train_catboost, train_xgboost, train_lightgbm
from ensemble import train_meta_learner, generate_ensemble_predictions
from save_results import save_predictions, generate_report

def main():
    print("="*60)
    print("ENSEMBLE MODEL TRAINING")
    print("="*60)
    
    # Load data
    X_train, y_train, X_test, cat_cols = load_data()
    
    # Setup cross-validation
    cv_folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    print(f"\nCross-validation: {N_FOLDS} folds, Random state: {RANDOM_STATE}")
    
    # Initialize lists
    oof_predictions_list = []
    test_predictions_list = []
    base_scores = []
    
    # Train CatBoost
    print("\n" + "="*60)
    cb_oof, cb_test, cb_scores = train_catboost(
        X_train, y_train, X_test, cat_cols, cv_folds, model_name="catboost_model"
    )
    if cb_oof is not None:
        oof_predictions_list.append(cb_oof)
        test_predictions_list.append(cb_test)
        base_scores.append(cb_scores)
        # Calculate average accuracy
        avg_acc = sum(s['accuracy'] for s in cb_scores) / len(cb_scores)
        avg_ll = sum(s['log_loss'] for s in cb_scores) / len(cb_scores)
        print(f"\n✓ CatBoost Average CV Accuracy: {avg_acc:.4f} (Log Loss: {avg_ll:.4f})")
    else:
        base_scores.append(None)
    
    # Train XGBoost
    print("\n" + "="*60)
    xgb_oof, xgb_test, xgb_scores = train_xgboost(
        X_train, y_train, X_test, cv_folds, model_name="xgboost_model"
    )
    if xgb_oof is not None:
        oof_predictions_list.append(xgb_oof)
        test_predictions_list.append(xgb_test)
        base_scores.append(xgb_scores)
        avg_acc = sum(s['accuracy'] for s in xgb_scores) / len(xgb_scores)
        avg_ll = sum(s['log_loss'] for s in xgb_scores) / len(xgb_scores)
        print(f"\n✓ XGBoost Average CV Accuracy: {avg_acc:.4f} (Log Loss: {avg_ll:.4f})")
    else:
        base_scores.append(None)
    
    # Train LightGBM
    print("\n" + "="*60)
    lgb_oof, lgb_test, lgb_scores = train_lightgbm(
        X_train, y_train, X_test, cat_cols, cv_folds, model_name="lightgbm_model"
    )
    if lgb_oof is not None:
        oof_predictions_list.append(lgb_oof)
        test_predictions_list.append(lgb_test)
        base_scores.append(lgb_scores)
        avg_acc = sum(s['accuracy'] for s in lgb_scores) / len(lgb_scores)
        avg_ll = sum(s['log_loss'] for s in lgb_scores) / len(lgb_scores)
        print(f"\n✓ LightGBM Average CV Accuracy: {avg_acc:.4f} (Log Loss: {avg_ll:.4f})")
    else:
        base_scores.append(None)
    
    # Train meta-learner
    if len(oof_predictions_list) > 0:
        print("\n" + "="*60)
        meta_model = train_meta_learner(
            oof_predictions_list, y_train, model_name="meta_learner"
        )
        
        # Generate ensemble predictions
        ensemble_pred, ensemble_pred_proba = generate_ensemble_predictions(
            test_predictions_list, meta_model
        )
        
        # Save results
        save_predictions(ensemble_pred, ensemble_pred_proba, target_name=TARGET)
        generate_report(base_scores, N_FOLDS, RANDOM_STATE, TARGET)
        
        # Print summary
        print("\n" + "="*60)
        print("TRAINING SUMMARY")
        print("="*60)
        
        model_names = ['CatBoost', 'XGBoost', 'LightGBM']
        for name, scores in zip(model_names, base_scores):
            if scores:
                avg_acc = sum(s['accuracy'] for s in scores) / len(scores)
                print(f"{name:15s}: {avg_acc:.4f} accuracy")
        
        # Meta-learner accuracy on training set
        from sklearn.metrics import accuracy_score
        meta_features = __import__('numpy', fromlist=['']).hstack([pred for pred in oof_predictions_list if pred is not None])
        meta_pred = meta_model.predict(meta_features)
        ensemble_train_acc = accuracy_score(y_train, meta_pred)
        print(f"{'Ensemble':15s}: {ensemble_train_acc:.4f} accuracy (on training data)")
        
        print("\n" + "="*60)
        print("Training Complete!")
        print("="*60)
    else:
        print("\nError: No base models were trained. Please install required packages.")

if __name__ == "__main__":
    main()

