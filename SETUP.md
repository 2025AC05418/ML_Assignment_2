# Setup Instructions

## Student details

- **Name:** G GOVARDHAN REDDY
- **BITS ID:** 2025AC05418
- **Repository:** https://github.com/2025AC05418/ML_Assignment_2

## 1. Clone the repository

```bash
git clone https://github.com/2025AC05418/ML_Assignment_2.git
cd ML_Assignment_2
```

## 2. Install dependencies

```bash
py -3 -m pip install -r requirements.txt
```

## 3. Train the models

```bash
py -3 model/train_models.py
```

Generated files:

- `model/logistic_regression.pkl`
- `model/decision_tree.pkl`
- `model/k-nearest_neighbor.pkl`
- `model/naive_bayes.pkl`
- `model/random_forest.pkl`
- `model/xgboost.pkl`
- `model/scaler.pkl`
- `model/feature_names.pkl`
- `model/results.csv`
- `model/sample_upload.csv`

## 4. Run the Streamlit app

```bash
py -3 -m streamlit run app.py
```

## 5. BITS Virtual Lab requirement

Run the same steps on BITS Virtual Lab and capture a screenshot showing:

1. Successful model training output.
2. The Streamlit app running.
3. Evidence that the run was performed inside BITS Virtual Lab.
