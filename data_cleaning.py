import pandas as pd

train = pd.read_csv("office_train.csv")
test = pd.read_csv("office_test.csv")

print("TRAIN DATA SAMPLE:")
print(train.head())

print("Train shape:", train.shape)
print("Test shape:", test.shape)

print("Columns:", train.columns.tolist())

print("Missing values per column:")
print(train.isnull().sum().sort_values(ascending=False).head(10))

# sep target, find column types
TARGET = "OfficeCategory"
train_features = train.drop(columns=[TARGET])

num_cols = train_features.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = train_features.select_dtypes(include=["object"]).columns.tolist()

print("Numeric columns:", len(num_cols))
print("Categorical columns:", len(cat_cols))

# missing values
for col in num_cols:
    med = train[col].median()
    train[col] = train[col].fillna(med)
    test[col]  = test[col].fillna(med)

for col in cat_cols:
    train[col] = train[col].fillna("Missing")
    test[col]  = test[col].fillna("Missing")

print("📌 missing values handled")

# new features
import numpy as np

def add_if_exists(df, name, func):
    try:
        df[name] = func(df)
    except Exception as e:
        print(f"skip {name}: {e}")

add_if_exists(train, "BuildingAge", lambda d: 2025 - d["ConstructionYear"])
add_if_exists(test,  "BuildingAge", lambda d: 2025 - d["ConstructionYear"])

add_if_exists(train, "SpaceDensity", lambda d: d["OfficeSpace"] / (d["PlotSize"].replace(0, np.nan)) )
add_if_exists(test,  "SpaceDensity", lambda d: d["OfficeSpace"] / (d["PlotSize"].replace(0, np.nan)) )

add_if_exists(train, "HasBasement", lambda d: (d["BasementArea"] > 0).astype(int))
add_if_exists(test,  "HasBasement", lambda d: (d["BasementArea"] > 0).astype(int))

train["SpaceDensity"] = train["SpaceDensity"].fillna(0) if "SpaceDensity" in train.columns else train.get("SpaceDensity", 0)
test["SpaceDensity"]  = test["SpaceDensity"].fillna(0)  if "SpaceDensity"  in test.columns  else test.get("SpaceDensity", 0)

print("📌 features added (where columns existed)")

# catagoricals to no.
from sklearn.preprocessing import LabelEncoder

for col in cat_cols:
    le = LabelEncoder()
    le.fit(train[col].astype(str))       
    train[col] = le.transform(train[col].astype(str))
  
    test[col] = test[col].astype(str).map(lambda x: x if x in le.classes_ else None)
   
    if None not in le.classes_:
        le.classes_ = np.append(le.classes_, None)
    test[col] = le.transform(test[col])

print("📌 categoricals encoded")

# saved data for teammates
train.to_csv("train_clean.csv", index=False)
test.to_csv("test_clean.csv", index=False)
print("📌 saved train_clean.csv and test_clean.csv next to your script")


