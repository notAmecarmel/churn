# train.py
import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score

# Paths
DATA_PATH = os.path.join("data", "ecomm_churn.xlsx")
MODEL_PATH = os.path.join("models", "churn_pipeline.joblib")

# 1. Load dataset
df = pd.read_excel(DATA_PATH, sheet_name="E Comm")

# 2. Drop CustomerID
if "CustomerID" in df.columns:
    df = df.drop(columns=["CustomerID"])

# 3. Target
target = "Churn"
X = df.drop(columns=[target])
y = df[target]

# 4. Encode categorical features with OrdinalEncoder
cat_cols = X.select_dtypes(include=["object"]).columns
encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
X[cat_cols] = encoder.fit_transform(X[cat_cols])

# 5. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Train model
model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    use_label_encoder=False,
    eval_metric="logloss"
)
model.fit(X_train, y_train)

# 7. Evaluate
y_pred = model.predict(X_test)
print("✅ Training complete")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# 8. Save pipeline
os.makedirs("models", exist_ok=True)
joblib.dump({
    "model": model,
    "encoder": encoder,
    "cat_cols": list(cat_cols),
}, MODEL_PATH)
print(f"✅ Model saved at {MODEL_PATH}")
