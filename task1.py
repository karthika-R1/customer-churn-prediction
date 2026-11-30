
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

df = pd.read_csv(r"D:\Gen AI\ML\Day5\WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nChurn Count:")
print(df["Churn"].value_counts())

print("\nChurn Percentage:")
print(df["Churn"].value_counts(normalize=True) * 100)


df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

print("\nMissing Values After Conversion:")
print(df.isnull().sum())

df = df.drop("customerID", axis=1)

X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)

print("\nTraining Target Shape:")
print(y_train.shape)

print("\nTesting Target Shape:")
print(y_test.shape)

train_data = X_train.copy()
train_data["Churn"] = y_train

plt.figure(figsize=(6, 4))

sns.countplot(data=train_data, x="Churn")

plt.title("Customer Churn Count")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")

plt.show()

plt.figure(figsize=(7, 4))

sns.boxplot(data=train_data, x="Churn", y="tenure")

plt.title("Tenure vs Churn")
plt.xlabel("Churn")
plt.ylabel("Tenure")

plt.show()

plt.figure(figsize=(7, 4))

sns.boxplot(data=train_data, x="Churn", y="MonthlyCharges")

plt.title("Monthly Charges vs Churn")
plt.xlabel("Churn")
plt.ylabel("Monthly Charges")

plt.show()


plt.figure(figsize=(7, 4))

sns.countplot(data=train_data, x="Contract", hue="Churn")

plt.title("Contract Type vs Churn")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")

plt.xticks(rotation=15)

plt.show()

plt.figure(figsize=(7, 4))

sns.countplot(data=train_data, x="InternetService", hue="Churn")

plt.title("Internet Service vs Churn")
plt.xlabel("Internet Service")
plt.ylabel("Number of Customers")

plt.show()

assumptions = [
    "Customer information is correctly recorded.",
    "Churn indicates whether a customer has left the service.",
    "Customer ID is not useful for predicting churn.",
    "Missing values in TotalCharges need to be handled.",
    "The dataset contains numerical and categorical features."
]

print("\nProject Assumptions:")

for i, assumption in enumerate(assumptions, 1):
    print(i, assumption)

print("\nSelected Metric: F1 Score")

print("Reason: F1 Score balances Precision and Recall.")

print("It is useful when the target classes are imbalanced.")

