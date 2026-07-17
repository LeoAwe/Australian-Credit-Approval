# Exploratory Data Analysis Report

## Dataset Overview

The Australian Credit Approval dataset is a binary classification dataset used to predict credit approval outcomes. The dataset contains anonymized applicant attributes and a target variable representing whether the application was approved.

## Structure

| Item | Finding |
|---|---|
| Rows | 690 |
| Columns | 15 |
| Feature Columns | 14 anonymized attributes |
| Target Variable | Binary approval outcome |
| Problem Type | Classification |

## Data Quality Review

- Missing values: no missing values identified in the prepared dataset used for modelling.
- Duplicate rows: no duplicate rows identified.
- Data types: numeric-coded features with a mix of continuous and categorical-style variables.
- Privacy: feature names are anonymized, limiting direct business interpretation.

## Target Analysis

The target is moderately balanced, with both approval and rejection outcomes represented. Because credit decisions involve asymmetric risk, model evaluation should not rely on accuracy alone.

Recommended metrics:

- Accuracy for broad performance.
- Precision to understand false approvals.
- Recall to understand missed approvals.
- F1 score for balance between precision and recall.
- ROC-AUC for ranking quality.
- Confusion matrix for business error analysis.

## Distribution Analysis

Several features are numeric but represent coded categories. Continuous variables may be skewed, which supports the use of tree-based models that handle non-linear patterns and outliers well.

## Correlation Analysis

Correlation analysis helps identify potential predictive features and multicollinearity. Because the features are anonymized, correlations should be interpreted as statistical signals rather than direct business causes.

## Outlier Analysis

Potential outliers exist in continuous variables. Logistic Regression can be sensitive to scaling and outliers, so preprocessing uses scaling. Tree-based models such as Random Forest and XGBoost are more robust to skew and non-linear relationships.

## Key Findings

1. The dataset is suitable for supervised binary classification.
2. The target variable is appropriate for credit approval modelling.
3. The anonymized structure limits direct policy interpretation but still supports predictive modelling.
4. Advanced models are expected to perform well due to possible non-linear relationships.
5. Business users should treat predictions as decision support, not automated final decisions.
