
---

# 📊 Customer Churn Prediction using Random Forest

This project is about predicting whether a customer is likely to **leave a subscription service (churn)** based on their account details and service usage. I picked this because it’s directly relevant to businesses like Amazon Prime, Netflix, or telecom providers where retaining customers is very important.

---

## 🧑‍💻 What I Did

* Collected and worked with the **Telco Customer Churn dataset** (commonly used for churn analysis).
* Cleaned the data:

  * Removed useless columns (like `customerID`).
  * Fixed missing values in `TotalCharges`.
  * Converted categorical values (like contract type, payment method) into numbers.
* Built a **Random Forest Classifier** to predict if a customer will churn or not.
* Evaluated the model using **accuracy, F1-score, ROC-AUC**, and confusion matrix.
* Looked at **feature importance** to understand what factors drive churn the most.

---

## 🔑 Key Insights

* Customers with **month-to-month contracts** are much more likely to leave.
* Long-term contracts and **AutoPay** options reduce churn.
* **Tenure (how long a customer has been with the company)** strongly influences retention.

---

## ⚙️ Tech Stack

* **Python**
* **Pandas**, **NumPy** for data handling
* **Matplotlib**, **Seaborn** for visualization
* **Scikit-learn** (Random Forest, model evaluation)
* **VS Code** for development

---

## 🚀 How to Run

1. Clone this repo:

   ```bash
   git clone https://github.com/MuskanScripts/ChurnShield-Subscription-Churn-Prediction
   cd churn-prediction
   ```
2. Create and activate a virtual environment:

   ```bash
   python -m venv venv
   venv\Scripts\activate   # On Windows
   source venv/bin/activate  # On Mac/Linux
   ```
3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```
4. Place the dataset (`churn.csv`) in the project folder.
   You can get it from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).
5. Run the script:

   ```bash
   python churn_prediction.py
   ```

---

## 📈 Example Output

* Accuracy: ~79-80%
* F1 Score: balanced between churn and non-churn
* Feature importance plot showing the top churn drivers

