
import joblib
import pandas as pd

# Load dataset
df = pd.read_csv("dataset/raw/Telco-Customer-Churn.csv")

# Remove unnecessary column
df.drop(columns=["customerID", "Churn"], inplace=True)

# Select one customer (third row)
X = df.iloc[[17]]
print(X)

#insert input by user 
# def get_customer_input():
    
#     gender = input("Gender (Male/Female): ")
#     SeniorCitizen = int(input("Senior Citizen (0/1): "))
#     Partner = input("Partner (Yes/No): ")
#     Dependents = input("Dependents (Yes/No): ")
#     tenure = int(input("Tenure (months): "))
#     PhoneService = input("Phone Service (Yes/No): ")
#     MultipleLines = input("Multiple Lines (Yes/No/No phone service): ")
#     InternetService = input("Internet Service (DSL/Fiber optic/No): ")
#     OnlineSecurity = input("Online Security (Yes/No): ")
#     OnlineBackup = input("Online Backup (Yes/No): ")
#     DeviceProtection = input("Device Protection (Yes/No): ")
#     TechSupport = input("Tech Support (Yes/No): ")
#     StreamingTV = input("Streaming TV (Yes/No): ")
#     StreamingMovies = input("Streaming Movies (Yes/No): ")
#     Contract = input("Contract (Month-to-month/One year/Two year): ")
#     PaperlessBilling = input("Paperless Billing (Yes/No): ")
#     PaymentMethod = input("Payment Method: ")
#     MonthlyCharges = float(input("Monthly Charges: "))
#     TotalCharges = float(input("Total Charges: "))

#     data = {
#         "gender": [gender],
#         "SeniorCitizen": [SeniorCitizen],
#         "Partner": [Partner],
#         "Dependents": [Dependents],
#         "tenure": [tenure],
#         "PhoneService": [PhoneService],
#         "MultipleLines": [MultipleLines],
#         "InternetService": [InternetService],
#         "OnlineSecurity": [OnlineSecurity],
#         "OnlineBackup": [OnlineBackup],
#         "DeviceProtection": [DeviceProtection],
#         "TechSupport": [TechSupport],
#         "StreamingTV": [StreamingTV],
#         "StreamingMovies": [StreamingMovies],
#         "Contract": [Contract],
#         "PaperlessBilling": [PaperlessBilling],
#         "PaymentMethod": [PaymentMethod],
#         "MonthlyCharges": [MonthlyCharges],
#         "TotalCharges": [TotalCharges]
#     }

#     return pd.DataFrame(data)


# # Get customer input
# customer_df = get_customer_input()

# print("\nCustomer Data:")
# print(customer_df)

# Load trained preprocessing pipeline
preprocessor = joblib.load("models/preprocessor_xgboost.pkl")

# Load trained XGBoost model
model = joblib.load("models/xgboost_model.pkl")

# Transform customer data
# X_processed = preprocessor.transform(customer_df)
X_processed = preprocessor.transform(X)


# Predict
prediction = model.predict(X_processed)

probability = model.predict_proba(X_processed)
if prediction==0:
    result="No"
else:
    result="Yes"
# Display result
print(f"Prediction: {prediction[0]} ({result})")
print("Not Churn Probability:", probability[0][0])
print("Churn Probability:", probability[0][1])

if prediction[0] == 1:
    print("Customer is likely to Churn")
else:
    print("Customer is likely to Stay")
