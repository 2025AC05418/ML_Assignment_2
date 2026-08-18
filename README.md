# ML Assignment 2 - Classification Models with Streamlit

**Student:** G GOVARDHAN REDDY  
**BITS ID:** 2025AC05418  
**GitHub Repository:** https://github.com/2025AC05418/ML_Assignment_2

## Problem statement

Build a complete end-to-end classification solution on a public dataset with at least 12 features and 500 instances, train six required machine learning models, evaluate them with six required metrics, and present the solution through an interactive Streamlit application.

## Dataset description

- **Dataset:** Breast Cancer Wisconsin (Diagnostic)
- **Source:** UCI Machine Learning Repository / scikit-learn
- **Instances:** 569
- **Features:** 30
- **Classes:** 2 (`Benign` and `Malignant`)
- **Task type:** Binary classification

This dataset satisfies the assignment constraints and is well suited for comparing linear, tree-based, distance-based, probabilistic, and ensemble classifiers.

## Repository structure

```text
ML_Assignment_2/
|-- app.py
|-- requirements.txt
|-- README.md
|-- SETUP.md
|-- DEPLOYMENT_GUIDE.md
|-- SUBMISSION_TEMPLATE.md
`-- model/
    |-- train_models.py
    |-- logistic_regression.pkl
    |-- decision_tree.pkl
    |-- k-nearest_neighbor.pkl
    |-- naive_bayes.pkl
    |-- random_forest.pkl
    |-- xgboost.pkl
    |-- scaler.pkl
    |-- feature_names.pkl
    |-- results.csv
    `-- sample_upload.csv
```

## Models used and evaluation metrics

All six models were trained on the same dataset using an 80:20 train-test split and `StandardScaler` preprocessing.

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.9825 | 0.9954 | 0.9861 | 0.9861 | 0.9861 | 0.9623 |
| Decision Tree | 0.9211 | 0.9163 | 0.9565 | 0.9167 | 0.9362 | 0.8341 |
| K-Nearest Neighbor | 0.9561 | 0.9788 | 0.9589 | 0.9722 | 0.9655 | 0.9054 |
| Naive Bayes | 0.9298 | 0.9868 | 0.9444 | 0.9444 | 0.9444 | 0.8492 |
| Random Forest | 0.9561 | 0.9932 | 0.9589 | 0.9722 | 0.9655 | 0.9054 |
| XGBoost | 0.9474 | 0.9947 | 0.9459 | 0.9722 | 0.9589 | 0.8864 |

## Observations on model performance

| ML Model Name | Observation about model performance |
| --- | --- |
| Logistic Regression | Best overall model on this dataset, with the highest accuracy, F1 score, MCC score, and AUC score. |
| Decision Tree | Most interpretable model, but it gives the weakest overall performance among the six models. |
| K-Nearest Neighbor | Strong recall and F1 score; performs consistently well after feature scaling. |
| Naive Bayes | Fast baseline model with good AUC, but lower overall accuracy than the best models. |
| Random Forest | Strong ensemble model with balanced performance across all metrics and good robustness. |
| XGBoost | High AUC and recall with competitive overall performance, though slightly behind Logistic Regression here. |

## Streamlit application features

The Streamlit app in `app.py` includes the required assignment features:

1. **Dataset upload option (CSV)** for testing data.
2. **Model selection dropdown** for uploaded dataset predictions.
3. **Display of evaluation metrics** for trained models and uploaded data with labels.
4. **Confusion matrix and classification report** when the uploaded CSV contains a `Target` column.

Additional app sections include model comparison charts, interactive prediction inputs, and dataset information.

## How to run

### 1. Clone the repository

```bash
git clone https://github.com/2025AC05418/ML_Assignment_2.git
cd ML_Assignment_2
```

### 2. Install dependencies

```bash
py -3 -m pip install -r requirements.txt
```

### 3. Train the models

```bash
py -3 model/train_models.py
```

This creates all trained model files and `model/results.csv`.

### 4. Launch the Streamlit app

```bash
py -3 -m streamlit run app.py
```

## Deployment note

- **GitHub repository link:** https://github.com/2025AC05418/ML_Assignment_2
- **Live Streamlit app link:** Add the deployed Streamlit Community Cloud URL after publishing the app.

## Author

**G GOVARDHAN REDDY**  
**BITS ID:** 2025AC05418
