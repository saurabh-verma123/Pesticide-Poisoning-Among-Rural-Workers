
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE

# -----------------------------
# 1. Dataset Generation
# -----------------------------
np.random.seed(42)
N = 300

data = pd.DataFrame({
    # Clinical Symptoms
    "Sweating_Intensity": np.random.randint(1, 6, N),
    "Vomiting_Frequency": np.random.randint(0, 7, N),
    "Muscle_Weakness": np.random.randint(1, 6, N),
    "Neurological_Symptoms": np.random.binomial(1, 0.62, N),
    "Respiratory_Difficulty": np.random.randint(1, 6, N),

    # Exposure Features
    "Pesticide_Type": np.random.randint(1, 5, N),
    "Spraying_Duration": np.random.randint(10, 91, N),
    "Protective_Gear": np.random.binomial(1, 0.32, N),
    "Distance_From_Spraying": np.random.randint(1, 11, N),
    "Humidity": np.random.randint(35, 86, N),
    "Wind_Direction": np.random.binomial(1, 0.57, N),

    # Demographics
    "Age": np.random.randint(18, 63, N),
    "Gender_Male": np.random.binomial(1, 0.71, N),
    "Experience": np.random.randint(1, 31, N),

    # Target
    "Poisoning_Status": np.random.binomial(1, 0.28, N)
})

print("\nDATASET SAMPLE:\n", data.head())

# -----------------------------
# 2. Statistical Result Table
# -----------------------------
result_table = data.describe().T
result_table["Median"] = data.median()
result_table = result_table[["mean", "Median", "std", "min", "max"]]
result_table.columns = ["Mean", "Median", "Std. Dev.", "Min", "Max"]

print("\nFEATURE STATISTICS TABLE:\n")
print(result_table)

# -----------------------------
# 3. Feature / Target Split
# -----------------------------
X = data.drop("Poisoning_Status", axis=1)
y = data["Poisoning_Status"]

print("\nClass Distribution (Before SMOTE):\n", y.value_counts())

# -----------------------------
# 4. SMOTE for Class Imbalance
# -----------------------------
smote = SMOTE(random_state=42)
X_bal, y_bal = smote.fit_resample(X, y)

print("\nClass Distribution (After SMOTE):\n", pd.Series(y_bal).value_counts())

# -----------------------------
# 5. Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_bal, y_bal, test_size=0.2, random_state=42, stratify=y_bal
)

# -----------------------------
# 6. Feature Scaling
# -----------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# 7. Model Training
# -----------------------------
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)
model.fit(X_train, y_train)

# -----------------------------
# 8. Model Evaluation
# -----------------------------
y_pred = model.predict(X_test)

print("\nMODEL ACCURACY:", accuracy_score(y_test, y_pred))
print("\nCONFUSION MATRIX:\n", confusion_matrix(y_test, y_pred))
print("\nCLASSIFICATION REPORT:\n", classification_report(y_test, y_pred))

# -----------------------------
# 9. Feature Importance
# -----------------------------
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\nFEATURE IMPORTANCE:\n")
print(importance)
