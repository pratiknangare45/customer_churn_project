
from xgboost import XGBClassifier
import pandas as pd    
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


numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median'))
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)




# 10. Fit and Transform Training Data

X_train_processed = preprocessor.fit_transform(X_train)


# 11. Transform Testing Data

X_test_processed = preprocessor.transform(X_test)

model =XGBClassifier(
    n_estimators=500,
    max_depth=5,
    learning_rate=0.01,
    subsample=0.9,
    colsample_bytree=0.9,
    min_child_weight=3,
    gamma=0.1,
    reg_lambda=5,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    tree_method="hist",
    n_jobs=-1
)
#parameter achive from hyperparameter tuning 
model.fit(X_train_processed, y_train)

y_pred = model.predict(X_test_processed)

from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score

)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:",precision_score(y_test,y_pred))
print("Recall:",recall_score(y_test,y_pred))

with open("test_model_report.txt","a") as file:
    file.write(f"Accuracy: {round(accuracy_score(y_test, y_pred),2)*100} %\n")
    file.write(f"precision: {round(precision_score(y_test, y_pred),2)*100} %\n")
    file.write(f"Recall: {round(recall_score(y_test, y_pred),2)*100} %")

# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.metrics import confusion_matrix

# cm = confusion_matrix(y_test, y_pred)

# plt.ioff()
# plt.figure(figsize=(7, 5))

# sns.heatmap(
#     cm,
#     annot=True,
#     fmt="d",
#     cmap="Blues",
#     xticklabels=["Not Churn", "Churn"],
#     yticklabels=["Not Churn", "Churn"]
# )

# plt.xlabel("Predicted Label")
# plt.ylabel("Actual Label")
# plt.title("XGBoost Confusion Matrix")
# plt.savefig("imgs/confusion_matrix")
# plt.show()

import joblib
# Save trained XGBoost model 
joblib.dump(model, "xgboost_model.pkl")

print("Model saved successfully!")



