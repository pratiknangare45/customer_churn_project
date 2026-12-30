import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

data=pd.read_csv("dataset/raw/Telco-Customer-Churn.csv")
# print(data.shape)
# print(data.head(10))

# print(data.info())
# print(data.isnull().sum())

# print((data==" ").sum())

#TotalCharges Have 11 blank space values

data["TotalCharges"] = pd.to_numeric(
    data["TotalCharges"],
    errors="coerce"
)

# print("Missing values:")
# print(data.isnull().sum())

# print(data["Churn"].value_counts())
# print("\nPercentage distribution:")
# print(data["Churn"].value_counts(normalize=True) * 100)

# plt.figure(figsize=(7, 5))

# sns.countplot(data=data, x="Churn")

# plt.title("Customer Churn Distribution")
# plt.xlabel("Churn")
# plt.ylabel("Number of Customers")

# plt.show()
# plt.savefig("imgs/Customer_Churn_Distribution")

numerical_features = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]
# print(data[numerical_features].describe())
# for col in numerical_features:
    
#     plt.figure(figsize=(8, 4))

#     sns.histplot(
#         data=data,
#         x=col,
#         kde=True,
#         bins=30
#     )

#     plt.title(f"Distribution of {col}")
#     plt.savefig(f"imgs/Distribution_of_{col}")
#     plt.show()


# plt.figure(figsize=(9, 5))

# sns.countplot(
#     data=data,
#     x="Contract",
#     hue="Churn"
# )

# plt.title("Contract Type vs Customer Churn")
# plt.xticks(rotation=15)
# plt.savefig("imgs/Contract Type vs Customer Churn")
# plt.show()



# categorical_features = [
#     "Contract",
#     "InternetService",
#     "PaymentMethod",
#     "OnlineSecurity",
#     "TechSupport",
#     "PaperlessBilling"
# ]

# for col in categorical_features:

#     plt.figure(figsize=(9, 5))

#     sns.countplot(
#         data=data,
#         x=col,
#         hue="Churn"
#     )

#     plt.title(f"{col} vs Churn")
#     plt.xticks(rotation=20)
#     plt.tight_layout()
#     plt.savefig(f"imgs/{col} vs Churn")
#     plt.show()


# churn_rate = (
#     data.groupby("Contract", observed=True)["Churn"]
#     .apply(lambda x: (x == "Yes").mean() * 100)
# )

# print(churn_rate)
# churn_rate.plot(
#     kind="bar",
#     figsize=(8, 5),
#     title="Churn Rate by Contract Type",
#     ylabel="Churn Rate (%)"
# )

# plt.xticks(rotation=0)
# plt.show()