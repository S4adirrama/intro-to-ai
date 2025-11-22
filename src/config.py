"""
Configuration file for ensemble training
"""

import os

# Data paths
DATA_DIR = "data"
TRAIN_PATH = os.path.join(DATA_DIR, "train_clean.csv")
TEST_PATH = os.path.join(DATA_DIR, "test_clean.csv")

# Model paths
MODEL_DIR = "models"
PREDICTION_DIR = "predictions"
REPORT_DIR = "reports"

# Create directories
for dir_path in [MODEL_DIR, PREDICTION_DIR, REPORT_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# Model parameters
TARGET = "OfficeCategory"
RANDOM_STATE = 42
N_FOLDS = 5

# Model hyperparameters
CATBOOST_PARAMS = {
    'iterations': 500,
    'learning_rate': 0.05,
    'depth': 6,
    'l2_leaf_reg': 3,
    'loss_function': 'MultiClass',
    'eval_metric': 'MultiClass',
    'random_seed': RANDOM_STATE,
    'verbose': 100,
    'early_stopping_rounds': 50,
}

XGBOOST_PARAMS = {
    'n_estimators': 500,
    'max_depth': 6,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 3,
    'gamma': 0.1,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'objective': 'multi:softprob',
    'eval_metric': 'mlogloss',
    'random_state': RANDOM_STATE,
    'tree_method': 'hist',
    'enable_categorical': False,
}

LIGHTGBM_PARAMS = {
    'objective': 'multiclass',
    'metric': 'multi_logloss',
    'boosting_type': 'gbdt',
    'num_leaves': 31,
    'learning_rate': 0.05,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'min_child_samples': 20,
    'lambda_l1': 0.1,
    'lambda_l2': 1.0,
    'random_state': RANDOM_STATE,
    'verbosity': -1,
}

META_LEARNER_PARAMS = {
    'max_iter': 1000,
    'random_state': RANDOM_STATE,
    'multi_class': 'multinomial',
    'solver': 'lbfgs',
}

