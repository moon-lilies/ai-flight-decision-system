import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.calibration import CalibratedClassifierCV

# generate synthetic dataset
np.random.seed(42)

n = 1000

wind = np.random.uniform(0, 80, n)              # knots
visibility = np.random.uniform(0, 10, n)        # miles
aircraft = np.random.randint(0, 3, n)           # 0=small,1=jet,2=helicopter
precipitation = np.random.uniform(0, 20, n)     # mm
storm = (wind > 60).astype(int)                 # storm indicator

# logical safety rule (ground truth pattern)
safe = (
    (wind < 45) &
    (visibility > 4) &
    (precipitation < 10) &
    (storm == 0)
).astype(int)

X = np.column_stack((wind, visibility, aircraft, precipitation, storm))
y = safe

# train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# define models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}

best_model = None
best_auc = 0
best_name = ""

print("Model Performance:\n")

for name, model in models.items():
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    print(f"{name}")
    print(f"  Accuracy: {acc:.3f}")
    print(f"  ROC-AUC : {auc:.3f}\n")

    if auc > best_auc:
        best_auc = auc
        best_model = model
        best_name = name

# calibrate best model
print(f"Best Model Selected: {best_name}")

calibrated_model = CalibratedClassifierCV(best_model, method="sigmoid")
calibrated_model.fit(X_train, y_train)

# save model
with open("flight_model.pkl", "wb") as f:
    pickle.dump(calibrated_model, f)

print("\nCalibrated best model saved as flight_model.pkl")
