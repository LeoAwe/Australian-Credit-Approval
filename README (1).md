# Model Evaluation

## Evaluation Metrics

This is a binary classification problem, so the following metrics were used:

- Accuracy
- Precision
- Recall
- F1 score
- ROC-AUC
- Confusion matrix

## Results

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.833 | 0.750 | 0.934 | 0.832 | 0.914 |
| Random Forest | 0.819 | 0.743 | 0.902 | 0.815 | 0.924 |
| XGBoost | 0.855 | 0.797 | 0.902 | 0.846 | 0.936 |

## Confusion Matrix Summary

### Logistic Regression

| Actual / Predicted | Predicted Reject | Predicted Approve |
|---|---:|---:|
| Actual Reject | 58 | 19 |
| Actual Approve | 4 | 57 |

### Random Forest

| Actual / Predicted | Predicted Reject | Predicted Approve |
|---|---:|---:|
| Actual Reject | 58 | 19 |
| Actual Approve | 6 | 55 |

### XGBoost

| Actual / Predicted | Predicted Reject | Predicted Approve |
|---|---:|---:|
| Actual Reject | 63 | 14 |
| Actual Approve | 6 | 55 |

## Business Interpretation

The XGBoost model reduced false approvals compared with the baseline while maintaining high recall. This makes it a strong decision-support model for a credit risk workflow.

## Deployment Considerations

- Tune decision thresholds based on risk appetite.
- Monitor performance drift over time.
- Use explainability tools before operational deployment.
- Validate fairness and compliance requirements.
