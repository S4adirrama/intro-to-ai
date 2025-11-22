# Project Summary

## Data source & preprocessing steps
- Training and test data originate from `data/office_train.csv` and `data/office_test.csv` (see `README.md` for structure).
- `data_cleaning.py` fills missing numeric values with column medians and categorical values with `"Missing"`, then engineers `BuildingAge`, `SpaceDensity`, and `HasBasement` where possible before label-encoding all categoricals; final cleaned sheets are saved as `data/train_clean.csv` and `data/test_clean.csv`.

## Models used and why
- CatBoost, XGBoost, and LightGBM are trained as base learners because they each bring different gradient-boosting strengths (built-in categorical support for CatBoost, regularization control for XGBoost, and efficiency for LightGBM).
- A logistic regression stacking meta-learner combines the three base models’ out-of-fold predictions to reduce overfitting while capturing complementary signals (`README.md` ensemble description).

## Best-performing model & key metrics
- CatBoost achieved the highest average accuracy (0.8617) and lowest log loss (0.4929) across five stratified folds (`reports/training_report.md` base model section).
- The stacking ensemble with logistic regression yields the final predictions, benefiting from the diverse base-model scores while preserving the CatBoost edge in single-model performance.

## Challenges faced or limitations
- Missing values and mixed-type columns required imputation plus label encoding, which can still misrepresent unseen categories at inference time (`data_cleaning.py` encoding logic).
- The stacking approach depends on reliable out-of-fold estimates and may be sensitive to changes in class imbalance or feature drift if the preprocessing pipeline is not re-run before retraining.
