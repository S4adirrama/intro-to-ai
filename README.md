# AI1010 Competition - Ensemble Model

This project implements a modular ensemble model combining CatBoost, XGBoost, and LightGBM for classification tasks.

## Project Structure

```
.
├── data/                          # Data files
│   ├── office_train.csv          # Original training data
│   ├── office_test.csv           # Original test data
│   ├── train_clean.csv           # Cleaned training data
│   └── test_clean.csv            # Cleaned test data
├── src/                          # Source code modules
│   ├── config.py                 # Configuration parameters
│   ├── data_loader.py            # Data loading utilities
│   ├── utils.py                  # Utility functions
│   ├── ensemble.py               # Ensemble/stacking logic
│   ├── save_results.py           # Result saving utilities
│   └── models/                   # Model training modules
│       ├── catboost_model.py     # CatBoost training
│       ├── xgboost_model.py      # XGBoost training
│       └── lightgbm_model.py     # LightGBM training
├── notebooks/                    # Jupyter notebooks
│   └── train_ensemble.ipynb      # Main training notebook
├── models/                       # Saved trained models
├── predictions/                  # Final predictions
├── reports/                      # Training reports
├── data_cleaning.py              # Data preprocessing script
└── requirements.txt              # Python dependencies
```

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure cleaned data files exist:
   - `data/train_clean.csv`
   - `data/test_clean.csv`
   
   If not, run the data cleaning script first:
```bash
python data_cleaning.py
```

## Usage

### Option 1: Jupyter Notebook (Recommended)

Open and run the main training notebook:
```bash
jupyter notebook notebooks/train_ensemble.ipynb
```

The notebook contains:
1. Data loading
2. Base model training (CatBoost, XGBoost, LightGBM) with cross-validation
3. Meta-learner training (stacking)
4. Final prediction generation
5. Result saving

### Option 2: Python Script (Alternative)

You can also create a Python script that imports from `src/` modules:

```python
from sklearn.model_selection import StratifiedKFold
from config import TARGET, RANDOM_STATE, N_FOLDS
from data_loader import load_data
from models import train_catboost, train_xgboost, train_lightgbm
from ensemble import train_meta_learner, generate_ensemble_predictions
from save_results import save_predictions, generate_report

# Load data and train models...
```

## Output Files

After training, the following files will be created:

- `models/catboost_model.pkl` - Trained CatBoost model
- `models/xgboost_model.pkl` - Trained XGBoost model
- `models/lightgbm_model.pkl` - Trained LightGBM model
- `models/meta_learner.pkl` - Trained stacking meta-learner
- `predictions/ensemble_predictions.csv` - Final class predictions
- `predictions/ensemble_probabilities.csv` - Prediction probabilities for each class
- `reports/training_report.md` - Detailed training report with metrics

## Model Details

### Base Models
- **CatBoost**: Gradient boosting with categorical feature handling
- **XGBoost**: Extreme gradient boosting with regularization
- **LightGBM**: Light gradient boosting machine

Each model is trained with:
- 5-fold stratified cross-validation
- Early stopping to prevent overfitting
- Hyperparameters configured in `src/config.py`

### Ensemble Method
- **Stacking**: Uses logistic regression as a meta-learner to combine base model predictions
- The meta-learner is trained on out-of-fold predictions to prevent overfitting

## Configuration

Key parameters can be modified in `src/config.py`:
- `N_FOLDS`: Number of cross-validation folds (default: 5)
- `RANDOM_STATE`: Random seed for reproducibility (default: 42)
- Model-specific hyperparameters for each algorithm

## Code Organization

The code is organized into modular components:

- **`src/config.py`**: All configuration parameters in one place
- **`src/data_loader.py`**: Data loading and preprocessing logic
- **`src/models/`**: Separate modules for each model type
- **`src/ensemble.py`**: Ensemble/stacking implementation
- **`src/save_results.py`**: Result saving and report generation
- **`notebooks/train_ensemble.ipynb`**: Main workflow notebook

This modular structure makes the code:
- Easy to maintain
- Simple to extend with new models
- Clear separation of concerns
- Reusable components
# intro-to-ai
# intro-to-ai
