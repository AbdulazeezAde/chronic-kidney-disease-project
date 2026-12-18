# Early CKD Prediction with ML and Explainable AI

This project builds machine learning models for early detection of chronic kidney disease using structured clinical data.

Models:
- XGBoost
- LightGBM
- Random Forest

Explainability:
- SHAP global summaries
- SHAP local explanations

Datasets:
- UCI Chronic Kidney Disease dataset
- Kaggle CKD dataset
- NHANES processed CSV

## Disclaimer

This is a research prototype, not a medical device or clinical decision support system. Do not use it for diagnosis or treatment decisions without proper clinical validation.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt