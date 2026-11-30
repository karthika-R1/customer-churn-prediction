
import pandas as pd
import joblib

model_details = joblib.load("churn_model.pkl")

model = model_details["model"]
threshold = model_details["threshold"]

new_data = pd.read_csv("new_customers.csv")

new_data["TotalCharges"] = pd.to_numeric(
    new_data["TotalCharges"],
    errors="coerce"
)

new_data["tenure_group"] = pd.cut(
    new_data["tenure"],
    bins=[0, 12, 24, 48, 72],
    labels=["New", "Short", "Medium", "Long"],
    include_lowest=True
)

new_data["spend_per_month"] = (
    new_data["TotalCharges"] / new_data["tenure"].replace(0, 1)
)

service_columns = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies"
]

new_data["service_count"] = (
    new_data[service_columns] == "Yes"
).sum(axis=1)

new_data["is_month_to_month"] = (
    new_data["Contract"] == "Month-to-month"
).astype(int)

customer_ids = new_data["customerID"]

new_data = new_data.drop("customerID", axis=1)

if "Churn" in new_data.columns:
    new_data = new_data.drop("Churn", axis=1)

churn_probabilities = model.predict_proba(new_data)[:, 1]

churn_predictions = (
    churn_probabilities >= threshold
).astype(int)

results = pd.DataFrame({
    "customerID": customer_ids,
    "Churn_Prediction": churn_predictions,
    "Churn_Probability": churn_probabilities
})

results["Churn_Prediction"] = results["Churn_Prediction"].map({
    0: "No",
    1: "Yes"
})

results.to_csv("predictions.csv", index=False)

print("New Customer Predictions:")
print(results.head())

print("Predictions saved successfully")

