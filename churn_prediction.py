import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, classification_report

# ----------------------
# 1. Load the dataset
# ----------------------
churn_data = pd.read_csv("churn.csv")

print("Data shape:", churn_data.shape)
print("\nFirst few rows:\n", churn_data.head())

# ----------------------
# 2. Data Cleaning & Preprocessing
# ----------------------
# Dropped customerID (not useful for prediction) - given in the dataset
churn_data = churn_data.drop("customerID", axis=1)

# Convert TotalCharges to numeric (some are blank strings, so handle errors)
churn_data["TotalCharges"] = pd.to_numeric(churn_data["TotalCharges"], errors="coerce")
churn_data["TotalCharges"].fillna(churn_data["TotalCharges"].median(), inplace=True)

# Encode categorical columns (except target 'Churn')
for column in churn_data.select_dtypes(include=['object']).columns:
    if column != 'Churn':
        label_encoder = LabelEncoder()
        churn_data[column] = label_encoder.fit_transform(churn_data[column])

# Encode target column (Yes → 1, No → 0)
churn_encoder = LabelEncoder()
churn_data['Churn'] = churn_encoder.fit_transform(churn_data['Churn'])

# ----------------------
# 3. Splitting the data to training and testSet
# ----------------------
features = churn_data.drop("Churn", axis=1)
target = churn_data["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    features, target, test_size=0.2, random_state=42, stratify=target
)

# ----------------------
# 4. Build Random Forest Model
# ----------------------
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# ----------------------
# 5. Evaluate Model
# ----------------------
y_pred = rf_model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix Heatmap
conf_matrix = confusion_matrix(y_test, y_pred)
sns.heatmap(
    conf_matrix,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['No Churn','Churn'],
    yticklabels=['No Churn','Churn']
)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

# ----------------------
# 6. Feature Importance
# ----------------------
feature_importance = rf_model.feature_importances_
sorted_idx = np.argsort(feature_importance)[::-1]

plt.figure(figsize=(10,6))
sns.barplot(
    x=feature_importance[sorted_idx][:10],
    y=features.columns[sorted_idx][:10],
    palette="viridis"
)
plt.title("Top 10 Important Features (Random Forest)")
plt.show()
