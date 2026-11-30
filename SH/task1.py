import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score, roc_curve, precision_score, recall_score
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.drop("customerID", axis=1)

df["tenure_group"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["New", "Medium", "Long", "Very Long"]
)
df["spend_per_month"] = df["TotalCharges"] / df["tenure"]

df["spend_per_month"] = df["spend_per_month"].replace(
    [np.inf, -np.inf], np.nan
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

df["service_count"] = df[service_columns].eq("Yes").sum(axis=1)

df["is_month_to_month"] = (df["Contract"] == "Month-to-month").astype(int)

X = df.drop("Churn", axis=1)

y = df["Churn"].map({"No": 0, "Yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

numeric_columns = X_train.select_dtypes(include=["int64", "float64"]).columns

categorical_columns = X_train.select_dtypes(include=["object", "category", "str"]).columns

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])

logistic_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))
])

random_forest_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        random_state=42,
        class_weight="balanced"
    ))
])

positive_count = (y_train == 1).sum()
negative_count = (y_train == 0).sum()

scale_value = negative_count / positive_count

xgb_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        scale_pos_weight=scale_value,
        eval_metric="logloss",
        random_state=42
    ))
])

logistic_parameters = {
    "model__C": [0.01, 0.1, 1, 10]
}

forest_parameters = {
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [5, 10, 15, None],
    "model__min_samples_split": [2, 5, 10]
}

logistic_search = RandomizedSearchCV(
    logistic_model,
    logistic_parameters,
    n_iter=4,
    scoring="roc_auc",
    cv=5,
    random_state=42
)

logistic_search.fit(X_train, y_train)

forest_search = RandomizedSearchCV(
    random_forest_model,
    forest_parameters,
    n_iter=5,
    scoring="roc_auc",
    cv=5,
    random_state=42
)

forest_search.fit(X_train, y_train)

best_logistic = logistic_search.best_estimator_

best_forest = forest_search.best_estimator_

xgb_model.fit(X_train, y_train)

models = {
    "Logistic Regression": best_logistic,
    "Random Forest": best_forest,
    "XGBoost": xgb_model
}

results = []

plt.figure(figsize=(7, 5))

for name, model in models.items():

    predictions = model.predict(X_val)

    probabilities = model.predict_proba(X_val)[:, 1]

    roc_score = roc_auc_score(y_val, probabilities)

    f1 = f1_score(y_val, predictions)

    results.append({
        "Model": name,
        "ROC-AUC": roc_score,
        "F1": f1
    })

    fpr, tpr, thresholds = roc_curve(y_val, probabilities)

    plt.plot(fpr, tpr, label=name)


plt.plot([0, 1], [0, 1], linestyle="--")

plt.title("ROC Curve Comparison")

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.legend()

plt.show()


results = pd.DataFrame(results)

print("Model Comparison Results:")
print(results.round(3))


results.to_csv("model_comparison.csv", index=False)


best_model_name = results.loc[results["ROC-AUC"].idxmax(), "Model"]

best_model = models[best_model_name]

print("Best Model:", best_model_name)


best_probabilities = best_model.predict_proba(X_val)[:, 1]

fpr, tpr, thresholds = roc_curve(y_val, best_probabilities)

required_recall = 0.75

valid_thresholds = thresholds[tpr >= required_recall]

chosen_threshold = valid_thresholds[-1]

final_predictions = (best_probabilities >= chosen_threshold).astype(int)


print("Chosen Threshold:", round(chosen_threshold, 3))

print("Recall:", round(recall_score(y_val, final_predictions), 3))

print("Precision:", round(precision_score(y_val, final_predictions, zero_division=0), 3))

print("F1 Score:", round(f1_score(y_val, final_predictions), 3))


importance = permutation_importance(
    best_model,
    X_val,
    y_val,
    scoring="roc_auc",
    n_repeats=5,
    random_state=42
)


importance_table = pd.DataFrame({
    "Feature": X_val.columns,
    "Importance": importance.importances_mean
})


importance_table = importance_table.sort_values(
    by="Importance",
    ascending=False
)


top_features = importance_table.head(5)

print("Top 5 Important Features:")
print(top_features.round(3))


plt.figure(figsize=(8, 5))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("Top 5 Important Features")

plt.xlabel("Importance")

plt.ylabel("Features")

plt.gca().invert_yaxis()

plt.show()

model_details = {
    "model": best_model,
    "threshold": chosen_threshold
}

joblib.dump(model_details, "churn_model.pkl")


