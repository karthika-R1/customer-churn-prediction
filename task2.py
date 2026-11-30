import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier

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
    ("model", LogisticRegression(max_iter=1000))
])
random_forest_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ))
])

dummy_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", DummyClassifier(strategy="most_frequent"))
])

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

logistic_results = cross_validate(
    logistic_model,
    X_train,
    y_train,
    cv=cv,
    scoring=["roc_auc", "f1"]
)

random_forest_results = cross_validate(
    random_forest_model,
    X_train,
    y_train,
    cv=cv,
    scoring=["roc_auc", "f1"]
)

dummy_results = cross_validate(
    dummy_model,
    X_train,
    y_train,
    cv=cv,
    scoring=["roc_auc", "f1"]
)

results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Random Forest",
        "Dummy Classifier"
    ],
    "CV ROC-AUC": [
        logistic_results["test_roc_auc"].mean(),
        random_forest_results["test_roc_auc"].mean(),
        dummy_results["test_roc_auc"].mean()
    ],
    "CV F1": [
        logistic_results["test_f1"].mean(),
        random_forest_results["test_f1"].mean(),
        dummy_results["test_f1"].mean()
    ]
})

print("Baseline Model Results:")
print(results.round(3))

