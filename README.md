# ML Assignment 2: Classification Models with Streamlit Deployment

**Student Name:** G GOVARDHAN REDDY  
**BITS ID:** 2025AC05418  
**GitHub Repository:** https://github.com/2025AC05418/ML_Assignment_2   
**Live Streamlit app link:** https://2025ac05418-ml-assignment2.streamlit.app/


## Project Overview

This project implements a complete machine learning pipeline for the **Breast Cancer Wisconsin (Diagnostic)** dataset and presents the results through an interactive Streamlit application. The repository includes model training code, saved model artifacts, evaluation results, test data for upload, and deployment-ready application files.

### Problem statement

Build a classification solution on a public dataset, evaluate multiple models on the same dataset using common performance metrics, and provide an interactive Streamlit interface for model comparison and predictions.

### Dataset description

- **Dataset Name:** Breast Cancer Wisconsin (Diagnostic)
- **Source:** UCI Machine Learning Repository / scikit-learn
- **Problem Type:** Binary Classification
- **Target Classes:** Benign = 0, Malignant = 1
- **Number of Instances:** 569
- **Number of Predictive Features:** 30

This dataset satisfies the assignment constraints of at least 500 instances and at least 12 predictive features. It is suitable for comparing linear, tree-based, distance-based, probabilistic, and ensemble classification models.

## Classification Models Implemented

1. **Logistic Regression** - Linear classification model
2. **Decision Tree Classifier** - Tree-based classification
3. **K-Nearest Neighbor (KNN)** - Instance-based learning (k=5)
4. **Naive Bayes Classifier** - Gaussian probabilistic classifier
5. **Random Forest** - Ensemble of decision trees (100 estimators)

## Evaluation Metrics

For each model, the following metrics are calculated:

1. **Accuracy** - Proportion of correct predictions
2. **AUC Score** - Area under the Receiver Operating Characteristic curve
3. **Precision** - Proportion of true positives among predicted positives
4. **Recall** - Proportion of true positives among actual positives
5. **F1 Score** - Harmonic mean of precision and recall
6. **MCC Score** - Matthews Correlation Coefficient (balanced accuracy measure)

## Repository structure

```
ML_Assignment_2/
|-- app.py
|-- requirements.txt
|-- README.md
|-- SETUP.md
|-- DEPLOYMENT_GUIDE.md
|-- SUBMISSION_TEMPLATE.md
|-- test_data.csv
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
## Installation & Setup

### 1. Clone or Download the Repository
```bash
git clone https://github.com/2025AC05418/ML_Assignment_2.git
cd ML_Assignment_2
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the models
```bash
python model/train_models.py
```
This script will:
- Load the Breast Cancer dataset
- Split data into 80% training and 20% testing
- Standardize features using StandardScaler
- Train all 5 classification models
- Calculate evaluation metrics for each model
- Save trained models as pickle files
- Generate results.csv with all metrics

Expected output: Display of accuracy, AUC, precision, recall, F1, and MCC scores for each model.

### 4. Run the Streamlit application
```bash
streamlit run app.py
```

## Application Features

### Model Performance Page
- View all evaluation metrics in a table
- Identify best-performing models for each metric
- Visualize model performance across different metrics
- Line charts and bar charts for easy comparison

### Make Predictions Page
- Interactive sliders for all 30 features
- Real-time predictions from all 6 trained models
- Confidence scores for each prediction
- Compare predictions across different algorithms

### Metrics Comparison Page
- Detailed comparison of specific metrics
- Filter and sort by individual evaluation metrics
- Statistical summary (best, worst, average)
- Side-by-side model comparison

### About Dataset Page
- Comprehensive dataset information
- Feature descriptions and categories
- Dataset characteristics and use cases
- Binary classification details

## Model Performance Summary

All models are trained on the same preprocessed dataset with 80-20 train-test split.

**Key Metrics:**
- All models achieve high accuracy (>90%)
- Evaluation based on consistent metrics: Accuracy, AUC, Precision, Recall, F1, MCC
- Ensemble methods (Random Forest, XGBoost) typically show superior performance
- Results are reproducible with fixed random_state=42

## Deployment

### Local Testing
1. Run `python model/train_models.py` to train models
2. Run `streamlit run app.py` to test locally
3. Test all features: Model metrics view, predictions, comparisons

### Streamlit Community Cloud Deployment
1. Push the repository to GitHub
2. Sign up at streamlit
3. Deploy by connecting your GitHub repository
4. Access your live app via the provided Streamlit Community Cloud URL at https://2025ab05180-ml-assignment2.streamlit.app/

**Requirements for deployment:**
- requirements.txt with all dependencies
- app.py as the main Streamlit file
- model/ directory with trained .pkl files
- Public GitHub repository

## Data Preprocessing

1. **Loading:** Breast Cancer dataset from scikit-learn
2. **Train-Test Split:** 80% training, 20% testing (stratified)
3. **Feature Standardization:** StandardScaler normalization
4. **Class Balance:** Ensured through stratified splitting

## Technical Stack

- **Python 3.8+**
- **Scikit-learn** - Machine learning models and metrics
- **XGBoost** - Gradient boosting implementation
- **Pandas** - Data manipulation
- **NumPy** - Numerical computations
- **Streamlit** - Interactive web application framework

## Performance Notes

- Training time: < 1 second on modern hardware
- Model inference: Instant predictions
- Dataset size: Small enough for rapid iteration, large enough for meaningful evaluation
- Scalability: Code can be easily adapted for larger datasets

## Key Features

**Complete Implementation** - All 6 models and 6 metrics as per assignment

**Interactive UI** - Streamlit-based user-friendly interface

**Real-time Predictions** - Test models with custom feature inputs

**Metric Visualization** - Charts and comparisons for analysis

**Reproducible** - Fixed random seeds for consistent results

**Deployment Ready** - Optimized for Streamlit Community Cloud

## Model Performance Summary

- Logistic Regression and Random Forest achieved the highest accuracy in the current implementation.
- Logistic Regression achieved the best overall average score across the six evaluation metrics.
- Random Forest achieved the highest precision.
- All implemented models achieved accuracy greater than 92% on the held-out test set.

#### Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.9649 | 0.9960 | 0.9750 | 0.9286 | 0.9512 | 0.9245 |
| Decision Tree | 0.9211 | 0.9448 | 0.9459 | 0.8333 | 0.8861 | 0.8299 |
| kNN | 0.9561 | 0.9823 | 0.9744 | 0.9048 | 0.9383 | 0.9058 |
| Naive Bayes | 0.9211 | 0.9891 | 0.9231 | 0.8571 | 0.8889 | 0.8292 |
| Random Forest (Ensemble) | 0.9649 | 0.9942 | 1.0000 | 0.9048 | 0.9500 | 0.9258 |

#### Observations on model performance

| ML Model Name | Observation about model performance |
| --- | --- |
| Logistic Regression | Best all-round model on this dataset and the overall winner based on the highest average across the six evaluation metrics. |
| Decision Tree | Easy to interpret, but it has the weakest overall balance of recall, F1 score, and MCC among the implemented models. |
| kNN | Performs strongly after feature scaling and gives a good balance between accuracy, precision, and recall. |
| Naive Bayes | Lightweight and fast, with strong AUC performance, but lower overall classification balance than the top-performing models. |
| Random Forest (Ensemble) | Matches the best accuracy and delivers perfect precision, making it highly reliable for positive predictions on this dataset. |

#### Overall Winner

**Logistic Regression** is the overall winner for this dataset based on the highest average across **Accuracy, AUC, Precision, Recall, F1, and MCC**.


## Author Notes

This project demonstrates:
- End-to-end ML pipeline development
- Multiple classification algorithm implementation
- Comprehensive model evaluation framework
- Interactive data science application design
- Enterprise-grade code organization

<img src="assets/screenshots/ML-AS2BITS-LAB-1.png" alt="BITS Virtual Lab Screenshot 1" width="800" />

<img src="assets/screenshots/ML-AS2BITS-LAB-2.png" alt="BITS Virtual Lab Screenshot 2" width="800" />
