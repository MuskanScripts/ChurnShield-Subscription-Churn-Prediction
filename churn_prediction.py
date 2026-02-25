import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

# ---------------------------
# 1. Load Dataset
# ---------------------------
df = pd.read_csv("churn.csv")

print("Original Shape:", df.shape)
print(df.head())

# ---------------------------
# 2. Data Cleaning
# ---------------------------

# Remove ID column
df.drop(columns=["customerID"], inplace=True)

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Fill missing values
df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

# Encode target variable
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

# One-Hot Encode categorical features
categorical_cols = df.select_dtypes(include="object").columns
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

print("Shape After Encoding:", df.shape)

# ---------------------------
# 3. Train-Test Split
# ---------------------------

X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------
# 4. Train Model
# ---------------------------

model =  RandomForestClassifier(
    n_estimators=250,          # number of trees
    max_depth=10,              # limit tree depth to prevent overfitting
    min_samples_split=5,       # minimum samples required to split a node
    min_samples_leaf=2,        # minimum samples required at a leaf node
    max_features='sqrt',       # number of features considered per split
    class_weight='balanced',   # handle class imbalance
    random_state=42,
    n_jobs=-1                  # use all CPU cores
)

model.fit(X_train, y_train)

# 5. Evaluation
# ---------------------------
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob > 0.5).astype(int)

print("\nModel Performance")
print("------------------")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Churn", "Churn"],
    yticklabels=["No Churn", "Churn"],
)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ---------------------------
# 6. Feature Importance
# ---------------------------

importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(
    ascending=False
)

plt.figure(figsize=(10, 6))
sns.barplot(x=importances.head(10), y=importances.head(10).index)
plt.title("Top 10 Important Features")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.show()
