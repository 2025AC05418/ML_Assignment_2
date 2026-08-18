# ML Assignment 2 - Classification Models with Streamlit

**Student:** G GOVARDHAN REDDY  
**BITS ID:** 2025AC05418  
**GitHub Repository:** https://github.com/2025AC05418/ML_Assignment_2

## Problem statement

Build a complete end-to-end classification solution on a public dataset with at least 12 features and 500 instances, train five classification models, evaluate them with six required metrics, and present the solution through an interactive Streamlit application.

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
    |-- scaler.pkl
    |-- feature_names.pkl
    |-- results.csv
    `-- sample_upload.csv
```

## Models used and evaluation metrics

All five models were trained on the same dataset using an 80:20 train-test split and `StandardScaler` preprocessing.

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.9649 | 0.9960 | 0.9750 | 0.9286 | 0.9512 | 0.9245 |
| Decision Tree | 0.9211 | 0.9448 | 0.9459 | 0.8333 | 0.8861 | 0.8299 |
| K-Nearest Neighbor | 0.9561 | 0.9823 | 0.9744 | 0.9048 | 0.9383 | 0.9058 |
| Naive Bayes | 0.9211 | 0.9891 | 0.9231 | 0.8571 | 0.8889 | 0.8292 |
| Random Forest | 0.9649 | 0.9942 | 1.0000 | 0.9048 | 0.9500 | 0.9258 |

## Observations on model performance

| ML Model Name | Observation about model performance |
| --- | --- |
| Logistic Regression | Best all-round model on this dataset with the highest average score across the six evaluation metrics. |
| Decision Tree | Simple and interpretable, but it has the lowest overall balance of recall, F1, and MCC among the models used. |
| K-Nearest Neighbor | Performs strongly after scaling and gives a good balance between accuracy and recall. |
| Naive Bayes | Fast and lightweight, with strong AUC but lower overall classification balance than the top models. |
| Random Forest | Matches the top accuracy and gives the best precision and MCC, making it highly reliable for positive predictions. |

## Overall Winner

**Overall Winner: Logistic Regression**

Logistic Regression is the overall winner for this dataset based on the **highest average across Accuracy, AUC Score, Precision, Recall, F1 Score, and MCC Score**.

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

This creates all trained model files, `model/results.csv`, and `test_data.csv`.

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
