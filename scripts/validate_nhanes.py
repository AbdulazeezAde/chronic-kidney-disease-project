import sys
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
)

sys.path.append(str(Path(__file__).resolve().parents[1]))

def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    
    # 1. Load the trained pipeline (Baseline Logistic Regression)
    # If you train XGBoost later, change this to 'xgboost.joblib'
    model_path = Path("models/logistic_regression.joblib")
    if not model_path.exists():
        logging.error(f"Model not found at {model_path}. Did you run scripts/train.py?")
        return
        
    pipe = joblib.load(model_path)
    logging.info(f"✅ Loaded model: {model_path.name}")
    
    # 2. Load the external validation dataset (NHANES)
    nhanes_path = Path("data/raw/nhanes_ckd.csv")
    if not nhanes_path.exists():
        logging.error(f"NHANES dataset not found at {nhanes_path}.")
        return
        
    df = pd.read_csv(nhanes_path)
    logging.info(f"✅ Loaded NHANES dataset: {df.shape}")
    
    y_true = df['target']
    X = df.drop(columns=['target'])
    
    # 3. Align features
    # The model expects the exact columns it was trained on.
    # We load the processed Kaggle data to get the exact list of features.
    train_data_path = Path("data/processed/kaggle_processed.csv")
    if train_data_path.exists():
        train_df = pd.read_csv(train_data_path)
        expected_features = [c for c in train_df.columns if c != 'target']
    else:
        # Fallback if the processed Kaggle file is missing
        expected_features = ['age', 'sex', 'sc', 'bu', 'hemo', 'pcv', 'wbcc', 'rbcc', 
                             'bgr', 'sod', 'pot', 'bp', 'dm', 'htn']
        logging.warning("⚠️ Could not find kaggle_processed.csv. Using default feature list.")
        
    # Add any missing columns as NaNs (in case NHANES is missing a feature Kaggle had)
    for col in expected_features:
        if col not in X.columns:
            X[col] = np.nan
            
    # Keep ONLY the expected features in the exact order
    X = X[expected_features]
    
    # 4. Predict probabilities on 7,735 unseen patients
    logging.info("\n🔍 Running predictions on NHANES...")
    y_prob = pipe.predict_proba(X)[:, 1]
    
    # 5. Calculate Metrics
    auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    
    # Find optimal threshold (Youden's J statistic)
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    best_thresh = thresholds[np.argmax(tpr - fpr)]
    y_pred = (y_prob >= best_thresh).astype(int)
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sens = tp / (tp + fn)
    spec = tn / (tn + fp)
    
    # 6. Print Beautiful Results
    logging.info("\n" + "="*50)
    logging.info("  EXTERNAL VALIDATION RESULTS (CDC NHANES)")
    logging.info("="*50)
    logging.info(f"  Model: {model_path.name.title()}")
    logging.info(f"  Patients Evaluated: {len(y_true):,}")
    logging.info(f"  Real-World CKD Prevalence: {y_true.mean():.1%}")
    logging.info("-" * 50)
    logging.info(f"  ROC-AUC: {auc:.3f}")
    logging.info(f"  PR-AUC:  {pr_auc:.3f}")
    logging.info(f"  Optimal Threshold: {best_thresh:.3f}")
    logging.info("-" * 50)
    logging.info(f"  Sensitivity (Recall): {sens:.3f}")
    logging.info(f"  Specificity:          {spec:.3f}")
    logging.info(f"  Precision:            {precision_score(y_true, y_pred):.3f}")
    logging.info(f"  F1-Score:             {f1_score(y_true, y_pred):.3f}")
    logging.info("-" * 50)
    logging.info(f"  True Positives (Caught CKD):      {tp}")
    logging.info(f"  False Negatives (Missed CKD):     {fn}")
    logging.info(f"  False Positives (False Alarms):   {fp}")
    logging.info(f"  True Negatives (Correctly Clear): {tn}")
    logging.info("="*50)
    
    logging.info("\nDetailed Classification Report:")
    logging.info(classification_report(y_true, y_pred, target_names=["No CKD", "CKD"]))

if __name__ == "__main__":
    main()