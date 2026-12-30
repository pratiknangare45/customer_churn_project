
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer


# 1. Load Dataset

df = pd.read_csv("dataset/raw/Telco-Customer-Churn.csv")


# 2. Convert TotalCharges into Numeric

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)


# 3. Remove Customer ID

df.drop(columns=["customerID"], inplace=True)


# 4. Separate Features and Target

X = df.drop(columns=["Churn"])

y = df["Churn"].map({
    "No": 0,
    "Yes": 1
})


# 5. Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 6. Identify Numerical and Categorical Features

numerical_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object"]
).columns.tolist()


# 7. Numerical Preprocessing

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])


# 8. Categorical Preprocessing

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# 9. Combine Preprocessing

preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features)
])


# 10. Fit and Transform Training Data

X_train_processed = preprocessor.fit_transform(X_train)


# 11. Transform Testing Data

X_test_processed = preprocessor.transform(X_test)


# 12. Display Results

print("Preprocessing Completed!")

print("Training Shape:", X_train_processed.shape)
print("Testing Shape:", X_test_processed.shape)

print("Numerical Features:", len(numerical_features))
print("Categorical Features:", len(categorical_features))


# 13. Save Preprocessor


joblib.dump(
    preprocessor,
    "models/preprocessor_xgboost.pkl"
)

print("XGBoost Preprocessor Saved Successfully!")
