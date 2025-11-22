# Ensemble Model Training Report

## Configuration
- Target: OfficeCategory
- Cross-Validation Folds: 5
- Random State: 42

## Base Model Performance

### CatBoost

- Fold 1: Accuracy=0.8523, Log Loss=0.4851
- Fold 2: Accuracy=0.8491, Log Loss=0.4992
- Fold 3: Accuracy=0.8587, Log Loss=0.4835
- Fold 4: Accuracy=0.8540, Log Loss=0.4933
- Fold 5: Accuracy=0.8473, Log Loss=0.5032
- **Average**: Accuracy=0.8523, Log Loss=0.4929

### XGBoost

- Fold 1: Accuracy=0.8480, Log Loss=0.4568
- Fold 2: Accuracy=0.8377, Log Loss=0.4698
- Fold 3: Accuracy=0.8513, Log Loss=0.4527
- Fold 4: Accuracy=0.8426, Log Loss=0.4696
- Fold 5: Accuracy=0.8383, Log Loss=0.4739
- **Average**: Accuracy=0.8436, Log Loss=0.4646

### LightGBM

- Fold 1: Accuracy=0.8417, Log Loss=0.4542
- Fold 2: Accuracy=0.8356, Log Loss=0.4732
- Fold 3: Accuracy=0.8417, Log Loss=0.4522
- Fold 4: Accuracy=0.8389, Log Loss=0.4721
- Fold 5: Accuracy=0.8344, Log Loss=0.4762
- **Average**: Accuracy=0.8385, Log Loss=0.4656


## Ensemble

- Method: Stacking with Logistic Regression meta-learner
- Number of base models: 3
