# Resume, LinkedIn, and Interview Guide

## Resume Bullet Points

- Built an end-to-end credit approval classification pipeline using Python, pandas, scikit-learn, Random Forest, and XGBoost to predict application outcomes and support credit risk decision-making.
- Developed a production-style GitHub portfolio repository with modular source code, EDA documentation, model evaluation reports, business recommendations, and a Streamlit prediction app.
- Compared Logistic Regression, Random Forest, and XGBoost models using accuracy, precision, recall, F1 score, ROC-AUC, and confusion matrices; selected XGBoost as the top model with ROC-AUC of 0.936.

## LinkedIn Project Description

I completed an end-to-end machine learning project using the Australian Credit Approval dataset to predict credit approval outcomes. The project includes data exploration, preprocessing, baseline and advanced modelling, model evaluation, business recommendations, and a Streamlit app for interactive predictions. XGBoost achieved the strongest performance with a ROC-AUC of 0.936. This project demonstrates applied machine learning, credit risk analytics, technical documentation, and portfolio-ready GitHub project design.

## Interview Talking Points

- Why the problem matters: credit approval decisions affect risk, revenue, and customer experience.
- Why Logistic Regression was used: it provides a transparent baseline.
- Why XGBoost was selected: it captured non-linear relationships and achieved the best ROC-AUC/F1 score.
- Why accuracy is not enough: false approvals and false rejections have different business costs.
- How the app helps: it translates a model into a usable tool for non-technical stakeholders.

## Common Interview Questions and Sample Answers

### Why did you use multiple models?

I used Logistic Regression as an interpretable baseline and compared it with Random Forest and XGBoost to determine whether more flexible models improved performance on the tabular dataset.

### Which metric matters most?

ROC-AUC is useful for ranking model quality, while precision and recall help understand credit decision tradeoffs. In credit risk, the final metric depends on the cost of false approvals versus false rejections.

### How would you improve the project?

I would add cross-validation, hyperparameter tuning, SHAP explainability, threshold optimization, fairness testing, and model monitoring.

### How would this be deployed?

The model could be wrapped in an API or Streamlit interface, versioned as a model artifact, monitored for drift, and used as a decision-support tool for analysts.
