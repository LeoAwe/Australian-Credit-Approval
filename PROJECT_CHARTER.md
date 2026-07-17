# Model Comparison

## Models Trained

| Model | Role | Why Used |
|---|---|---|
| Logistic Regression | Baseline | Simple, interpretable benchmark for classification. |
| Random Forest | Advanced Model | Handles non-linear patterns and interactions. |
| XGBoost | Advanced Model | Strong gradient-boosting classifier often effective for tabular data. |

## Performance Summary

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.833 | 0.750 | 0.934 | 0.832 | 0.914 |
| Random Forest | 0.819 | 0.743 | 0.902 | 0.815 | 0.924 |
| XGBoost | 0.855 | 0.797 | 0.902 | 0.846 | 0.936 |

## Interpretation

- Logistic Regression is a strong baseline and offers interpretability.
- Random Forest improves non-linear learning but did not outperform XGBoost overall.
- XGBoost produced the strongest overall performance with the highest accuracy, F1 score, and ROC-AUC.

## Recommended Model

**XGBoost** is recommended for the portfolio demonstration because it balances predictive performance and practical business value. In a production credit environment, this should be paired with model explainability, fairness testing, threshold analysis, and regular monitoring.
