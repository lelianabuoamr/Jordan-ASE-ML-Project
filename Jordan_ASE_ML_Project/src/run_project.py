"""
Jordan Amman Stock Exchange ML Project
Run: python src/run_project.py
The input is the official 2025 closing-prices workbook, converted to long format.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix)

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "ase_2025_long.csv"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(INPUT, parse_dates=["Date"])
df = df.sort_values(["Symbol", "Date"]).copy()
g = df.groupby("Symbol", group_keys=False)

# Features use only information available up to the current session.
df["lag1"] = g["Close"].shift(1)
df["lag2"] = g["Close"].shift(2)
df["lag3"] = g["Close"].shift(3)
df["lag5"] = g["Close"].shift(5)
df["mean5"] = g["Close"].transform(lambda s: s.shift(1).rolling(5, min_periods=5).mean())
df["std5"] = g["Close"].transform(lambda s: s.shift(1).rolling(5, min_periods=5).std())
df["return1"] = g["Close"].pct_change().groupby(df["Symbol"]).shift(1)
df["return3"] = g["Close"].pct_change(3).groupby(df["Symbol"]).shift(1)
df["Target_Close"] = g["Close"].shift(-1)
df["Target_Direction"] = (df["Target_Close"] > df["Close"]).astype(int)

features = ["Symbol", "lag1", "lag2", "lag3", "lag5", "mean5", "std5", "return1", "return3"]
data = df.dropna(subset=features + ["Target_Close"]).copy().sort_values("Date")
dates = sorted(data["Date"].unique())
cutoff = dates[int(len(dates) * 0.8)]
train = data[data["Date"] < cutoff]
test = data[data["Date"] >= cutoff]

# One-hot encode company symbol; align train/test columns.
encoded = pd.get_dummies(data[features], columns=["Symbol"], dtype=int)
X_train, X_test = encoded.loc[train.index], encoded.loc[test.index]

# REGRESSION: predict next observed closing price (numeric target).
reg = RandomForestRegressor(n_estimators=250, random_state=42, min_samples_leaf=2, n_jobs=-1)
reg.fit(X_train, train["Target_Close"])
reg_pred = reg.predict(X_test)
reg_values = {
    "MAE": mean_absolute_error(test["Target_Close"], reg_pred),
    "MSE": mean_squared_error(test["Target_Close"], reg_pred),
    "RMSE": np.sqrt(mean_squared_error(test["Target_Close"], reg_pred)),
    "R2": r2_score(test["Target_Close"], reg_pred),
}
pd.DataFrame([{"Metric": k, "Value": v} for k, v in reg_values.items()]).to_csv(OUT/"regression_metrics.csv", index=False)

plt.figure(figsize=(8, 5))
plt.scatter(test["Target_Close"], reg_pred, alpha=0.25)
lo = min(test["Target_Close"].min(), reg_pred.min())
hi = max(test["Target_Close"].max(), reg_pred.max())
plt.plot([lo, hi], [lo, hi])
plt.xlabel("Actual next closing price"); plt.ylabel("Predicted next closing price")
plt.title("Regression: Actual vs Predicted"); plt.tight_layout()
plt.savefig(OUT/"regression_actual_vs_predicted.png", dpi=150); plt.close()

# CLASSIFICATION: predict whether next close is higher than current close.
clf = RandomForestClassifier(n_estimators=250, random_state=42, min_samples_leaf=2,
                             class_weight="balanced", n_jobs=-1)
clf.fit(X_train, train["Target_Direction"])
class_pred = clf.predict(X_test)
class_prob = clf.predict_proba(X_test)[:, 1]
class_values = {
    "Accuracy": accuracy_score(test["Target_Direction"], class_pred),
    "Precision": precision_score(test["Target_Direction"], class_pred, zero_division=0),
    "Recall": recall_score(test["Target_Direction"], class_pred, zero_division=0),
    "F1": f1_score(test["Target_Direction"], class_pred, zero_division=0),
    "ROC_AUC": roc_auc_score(test["Target_Direction"], class_prob),
}
pd.DataFrame([{"Metric": k, "Value": v} for k, v in class_values.items()]).to_csv(OUT/"classification_metrics.csv", index=False)

cm = confusion_matrix(test["Target_Direction"], class_pred, labels=[0, 1])
pd.DataFrame(cm, index=["Actual Down", "Actual Up"],
             columns=["Predicted Down", "Predicted Up"]).to_csv(OUT/"confusion_matrix.csv")
plt.figure(figsize=(6, 5))
plt.imshow(cm)
plt.title("Classification Confusion Matrix")
plt.xticks([0, 1], ["Down", "Up"]); plt.yticks([0, 1], ["Down", "Up"])
for (i, j), value in np.ndenumerate(cm):
    plt.text(j, i, str(value), ha="center", va="center")
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.tight_layout()
plt.savefig(OUT/"confusion_matrix.png", dpi=150); plt.close()

print("\\nDATA")
print(f"Companies: {data['Symbol'].nunique()} | Samples: {len(data)}")
print(f"Train: {len(train)} | Test: {len(test)} | Test begins: {cutoff.date()}")
print("\\nREGRESSION", reg_values)
print("\\nCLASSIFICATION", class_values)
print("\\nConfusion matrix [Down, Up]:\\n", cm)
print("\\nFiles saved in results/")
