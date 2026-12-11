# PROJECT: LOAN DEFAULT RISK ANALYSIS

# BUSINESS OBJECTIVE:
# To analyse loan repayment patterns and identify
# factors associated with loan defaults.

# ANALYTICAL OBJECTIVE:
# To understand customer profiles, loan characteristics,
# and default patterns using Python.

# SECTION 1: IMPORT LIBRARIES
#To prepare the Python environment and required libraries for analysing loan default patterns.
import pandas as pd
import numpy as np
# SECTION 2: DATASET LOADING
#To understand customer profiles, loan details, and the overall structure of the bank's loan dataset
# Load loan dataset for analysis
df = pd.read_csv("Loan_default.csv")

# Check dataset dimensions
print(df.head())
print(df.shape)
print(df.columns)
print(df.info())
# SECTION 3: DATA QUALITY CHECK
#To identify missing values, duplicate records, and data quality issues to ensure reliable analysis
print("\nMissing Values:")
print(df.isnull().sum())
print("\nDuplicate Records:")
print(df.duplicated().sum())
# SECTION 4: LOAN DEFAULT DISTRIBUTION
#To measure the proportion of customers who successfully repay loans and those who default.
print("\nLoan Default Distribution:")
print(df["Default"].value_counts())
print("\nDefault Percentage:")
print(df["Default"].value_counts(normalize=True) * 100)
# SECTION 5: NUMERICAL DATA ANALYSIS
#To understand customer financial profiles and loan characteristics through statistical analysis
print("\nNumerical Data Summary:")
print(df.describe())
# SECTION 6: DEFAULT VS NON-DEFAULT ANALYSIS
#To compare financial profiles of defaulters and non-defaulters and identify patterns associated with loan default risk.
print("\nDefault Risk Comparison:")
print(
    df.groupby("Default")[
        ["Age", "Income", "LoanAmount", "CreditScore", "InterestRate"]
    ].mean().round(2)
)
# SECTION 7: LOAN PURPOSE ANALYSIS
# Calculate loan purpose-wise default statistics
loan_purpose_analysis = df.groupby("LoanPurpose")["Default"].agg(
    Total_Loans="count",
    Total_Defaults="sum",
    Default_Rate="mean"
)
# Convert default rate into percentage
loan_purpose_analysis["Default_Rate"] = (
    loan_purpose_analysis["Default_Rate"] * 100
)
# Sort categories by default rate
loan_purpose_analysis = loan_purpose_analysis.sort_values(
    by="Default_Rate", ascending=False
)
print("Loan Purpose-wise Default Analysis:")
print(loan_purpose_analysis.round(2))
import matplotlib.pyplot as plt
# SECTION 8: LOAN PURPOSE-WISE DEFAULT VISUALIZATION
#To present important loan default patterns through clear and meaningful visualizations.
plt.figure(figsize=(9, 5))
plt.bar(
    loan_purpose_analysis.index,
    loan_purpose_analysis["Default_Rate"]
)
plt.title("Loan Purpose-wise Default Rate")
plt.xlabel("Loan Purpose")
plt.ylabel("Default Rate (%)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show(block=False)
plt.pause(3)
plt.close()

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.compose import make_column_selector
# SECTION 9: MACHINE LEARNING MODEL
#To develop a predictive model that estimates the likelihood of loan default based on customer and loan information.
# Separate features and target
model_data = df.sample(n=30000, random_state=42)
X = model_data.drop(columns=["Default", "LoanID"], errors="ignore")
y = model_data["Default"]

# Identify numerical and categorical columns
numeric_features = make_column_selector(dtype_include="number")
categorical_features = make_column_selector(dtype_include="object")

# Prepare data
preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric_features),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])

# Build model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train model
model.fit(X_train, y_train)

print("Machine Learning Model Trained Successfully!")
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# SECTION 10: MODEL EVALUATION
#To evaluate model performance and understand how effectively it identifies potential loan defaults.
# Predict on test data
y_pred = model.predict(X_test)
# Evaluate model
print("Model Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
# SECTION 11: BUSINESS INSIGHTS & RECOMMENDATIONS
#To measure the proportion of customers who successfully repay loans and those who default.
print("\nBUSINESS INSIGHTS")

print("1. Overall loan default rate is 11.61%.")

print("2. Business loans show the highest default rate.")

print("3. Default customers have lower average income and credit scores.")

print("4. Default customers have higher average loan amounts and interest rates.")

print("5. The improved model identifies 71% of actual defaulters.")

print("\nBUSINESS RECOMMENDATIONS")

print("1. Review high-risk loan applications carefully.")

print("2. Consider customer income and credit score during loan assessment.")

print("3. Monitor customers with higher default risk.")

print("4. Improve the model to reduce incorrect risk predictions.")