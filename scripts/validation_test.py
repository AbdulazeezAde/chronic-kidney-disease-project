import joblib
import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

# 1. Load the model trained ONLY on Kaggle/UCI data
# (Assuming you saved it as xgboost.joblib in the previous steps)
try:
    pipe = joblib.load("models/xgboost.joblib")
except FileNotFoundError:
    print("Model not found. Make sure you trained and saved it first!")
    raise

# 2. Load the unseen NHANES data
nhanes = pd.read_csv("data/raw/nhanes_ckd.csv")

y_nhanes = nhanes['target']
X_nhanes = nhanes.drop(columns=['target'])

# 3. Predict on completely unseen, real-world patients
print("Running External Validation on NHANES...")
y_prob_nhanes = pipe.predict_proba(X_nhanes)[:, 1]
auc_nhanes = roc_auc_score(y_nhanes, y_prob_nhanes)

print(f"\n🔥 EXTERNAL VALIDATION ROC-AUC: {auc_nhanes:.3f}")

# 4. See how it performs at classifying them
y_pred_nhanes = (y_prob_nhanes >= 0.5).astype(int)
print("\nClassification Report on NHANES:")
print(classification_report(y_nhanes, y_pred_nhanes))

cm = confusion_matrix(y_nhanes, y_pred_nhanes)
tn, fp, fn, tp = cm.ravel()
print(f"True Positives (Correctly caught CKD): {tp}")
print(f"False Negatives (Missed CKD - DANGEROUS): {fn}")