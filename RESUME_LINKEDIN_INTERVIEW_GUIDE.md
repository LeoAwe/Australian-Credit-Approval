# Australian Credit Approval

End-to-end machine learning portfolio project for predicting credit approval outcomes from the Australian Credit Approval dataset.

## Project Overview

This project demonstrates a complete data science workflow for credit risk analytics: data inspection, exploratory data analysis, preprocessing, feature engineering, model training, model evaluation, business recommendations, and a Streamlit prediction application.

The repository was created as part of Rachel Oyeyemi's Data Analytics & AI portfolio. It is designed to be resume-ready, recruiter-ready, and interview-ready.

## Business Problem

Financial institutions need to make fast, consistent, and responsible credit approval decisions. Manual review can be slow, inconsistent, and difficult to scale. This project builds classification models that estimate whether a credit application is likely to be approved based on anonymized applicant attributes.

## Dataset Source

- Dataset: Australian Credit Approval Data Set
- Kaggle link: https://www.kaggle.com/datasets/bfueojjsjdjsl/australian-credit-approval-data-set
- Original source lineage: Statlog / Australian Credit Approval dataset
- Target variable: binary credit approval outcome

## Repository Structure

```text
Australian-Credit-Approval/
├── app/
├── data/
├── models/
├── notebooks/
├── presentation/
├── src/
├── visuals/
├── README.md
├── PROJECT_CHARTER.md
├── EDA_REPORT.md
├── MODEL_COMPARISON.md
├── MODEL_EVALUATION.md
└── BUSINESS_RECOMMENDATIONS.md
```

## Methodology

1. Inspect dataset structure, missing values, duplicates, target balance, feature types, and data quality issues.
2. Build an exploratory analysis report with target distribution, feature distributions, correlation analysis, and outlier review.
3. Preprocess the data with reusable Python functions.
4. Train a baseline Logistic Regression model.
5. Train advanced tree-based models such as Random Forest and XGBoost.
6. Evaluate models using accuracy, precision, recall, F1 score, ROC-AUC, and confusion matrix.
7. Translate model results into business recommendations for credit risk stakeholders.
8. Package the solution in a Streamlit application for demonstration.

## Results Summary

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.833 | 0.750 | 0.934 | 0.832 | 0.914 |
| Random Forest | 0.819 | 0.743 | 0.902 | 0.815 | 0.924 |
| XGBoost | 0.855 | 0.797 | 0.902 | 0.846 | 0.936 |

XGBoost is recommended as the best-performing model because it produced the highest accuracy, F1 score, and ROC-AUC while maintaining strong recall.

## How to Run

```bash
pip install -r requirements.txt
python -m src.download_data
python -m src.preprocess
python -m src.train_model
python -m src.evaluate_model
streamlit run app/app.py
```

## Business Impact

A credit approval model can help underwriting teams prioritize applications, identify risk signals earlier, reduce manual review time, and support consistent lending decisions. The model should be used as a decision-support tool with human review, fairness monitoring, and ongoing performance validation.

## Future Improvements

- Add hyperparameter tuning with cross-validation.
- Add SHAP explainability for feature-level interpretation.
- Add fairness and bias testing if protected attributes or proxy groups are available.
- Add model monitoring for drift and recalibration.
- Deploy the Streamlit app to Streamlit Community Cloud.

## Portfolio Notes

This project supports applications for Data Analyst, Risk Analyst, Business Analyst, BI Analyst, Junior Data Scientist, and Analytics Consultant roles.
