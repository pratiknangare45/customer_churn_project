# Customer Churn Prediction using Machine Learning

## Project Overview

Customer Churn Prediction is a Machine Learning project that predicts whether a customer is likely to leave a telecommunications service provider.

This project uses the **XGBoost Classifier** to analyze customer information, service subscriptions, contract details, and billing information to identify potential customer churn.

The objective is to help businesses understand customer behavior and identify customers who may discontinue their services.

## Objectives

- Analyze customer information and service usage.
- Perform data cleaning and preprocessing.
- Handle missing values and categorical features.
- Train an XGBoost classification model.
- Evaluate model performance using classification metrics.
- Predict customer churn using new customer information.
- Save and reuse the trained model without retraining.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- CatBoost (experimental)
- Matplotlib
- Seaborn
- Joblib

## Dataset Information

This project uses the **IBM Telco Customer Churn Dataset**.

The dataset contains customer information, including:

- Gender
- Senior Citizen
- Partner
- Dependents
- Tenure
- Phone Service
- Internet Service
- Online Security
- Online Backup
- Device Protection
- Tech Support
- Streaming Services
- Contract
- Payment Method
- Monthly Charges
- Total Charges
- Churn (Target Variable)

### Important Dataset Note

The dataset is not included in this GitHub repository due to dataset distribution and file management considerations.

To run the project:

1. Download the Telco Customer Churn dataset.
2. Create a folder named `dataset/raw/`.
3. Place the CSV file inside that folder.
4. Rename the file to `Telco-Customer-Churn.csv`.

## Project Structure

```text
customer_churn_project/
│
├── dataset/
│   └── raw/
│       └── Telco-Customer-Churn.csv
│
├── models/
│   ├── xgboost_model.pkl
│   └── preprocessing.pkl
│
├── src/
│   ├── train.py
│   └── predict.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Directory

```bash
cd customer_churn_project
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate Virtual Environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## Machine Learning Workflow

### 1. Data Preprocessing

- Remove unnecessary customer identification columns.
- Handle missing values.
- Separate numerical and categorical features.
- Apply median imputation to numerical features.
- Apply most-frequent imputation to categorical features.
- Encode categorical variables using OneHotEncoder.

### 2. Model Development

XGBoost Classifier is used for binary classification.

The model predicts two possible outcomes:

- 0 – Customer will stay.
- 1 – Customer will churn.

### 3. Hyperparameter Optimization

RandomizedSearchCV with StratifiedKFold cross-validation is used to search for suitable XGBoost hyperparameters.

### 4. Model Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

### 5. Model Persistence

Joblib is used to save the trained model and preprocessing pipeline.

```python
import joblib

joblib.dump(xgb_model, "models/xgboost_model.pkl")
joblib.dump(preprocessor, "models/preprocessing.pkl")
```

### 6. Customer Prediction

New customer information is converted into a Pandas DataFrame and passed through the saved preprocessing pipeline before making predictions.

## Model Performance

The initial XGBoost model achieved the following results:

| Metric | Score |
|---|---:|
| Accuracy | 78.78% |
| Precision | 61.40% |
| Recall | 54.01% |
| F1-score | 57.47% |

After threshold optimization at 0.30:

| Metric | Score |
|---|---:|
| Accuracy | 76.30% |
| Precision | 54.07% |
| Recall | 71.12% |
| F1-score | 61.43% |

**Note:** The threshold-optimized results use a different classification threshold. Accuracy, precision, and recall involve trade-offs.

## Requirements

Install the required Python libraries using:

```bash
pip install -r requirements.txt
```

## Future Improvements

- Improve model performance through advanced feature engineering.
- Experiment with CatBoost and LightGBM.
- Perform advanced hyperparameter optimization.
- Improve churn detection recall.
- Develop an interactive customer churn prediction web application.
- Deploy the model using Flask or FastAPI.

## Key Learnings

Through this project, I explored:

- Data preprocessing and feature engineering.
- Handling numerical and categorical data.
- Machine Learning classification.
- XGBoost algorithm.
- Hyperparameter tuning using RandomizedSearchCV.
- Cross-validation.
- Model evaluation and threshold optimization.
- Saving and loading trained Machine Learning models.

## Author

**Pratik Patil**

B.Tech – Computer Science and Engineering (AIML)

GitHub: https://github.com/pratikapatil45-star

---

If you find this project useful, consider giving the repository a ⭐ on GitHub!