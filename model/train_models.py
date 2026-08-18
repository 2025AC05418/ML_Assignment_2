from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


RANDOM_STATE = 42
MODEL_DIR = Path(__file__).resolve().parent
ROOT_DIR = MODEL_DIR.parent
CLASS_LABELS = {0: "Benign", 1: "Malignant"}


def load_prepared_dataset() -> tuple[pd.DataFrame, pd.Series]:
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data.copy()
    y = pd.Series((dataset.target == 0).astype(int), name="Target")
    return X, y


def calculate_overall_winner(results_df: pd.DataFrame) -> tuple[str, float]:
    overall_scores = results_df.mean(axis=1)
    winner = overall_scores.idxmax()
    return winner, float(overall_scores.loc[winner])


def build_models() -> dict[str, object]:
    return {
        "Logistic Regression": LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE, max_depth=5),
        "K-Nearest Neighbor": KNeighborsClassifier(n_neighbors=5),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def model_filename(model_name: str) -> str:
    return {
        "Logistic Regression": "logistic_regression.pkl",
        "Decision Tree": "decision_tree.pkl",
        "K-Nearest Neighbor": "k-nearest_neighbor.pkl",
        "Naive Bayes": "naive_bayes.pkl",
        "Random Forest": "random_forest.pkl",
    }[model_name]


def save_pickle(path: Path, value: object) -> None:
    with path.open("wb") as file:
        pickle.dump(value, file)


def main() -> None:
    X, y = load_prepared_dataset()

    print("Loading Breast Cancer Dataset...")
    print(f"Dataset Shape: {X.shape}")
    print(f"Features: {X.shape[1]}")
    print(f"Instances: {X.shape[0]}")
    print(f"Classes: {sorted(CLASS_LABELS.values())}")
    print("Diagnosis Encoding: Benign=0, Malignant=1")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"\nTraining Set Size: {X_train.shape[0]}")
    print(f"Test Set Size: {X_test.shape[0]}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, float | str]] = []

    print("\n" + "=" * 80)
    print("TRAINING MODELS AND CALCULATING METRICS")
    print("=" * 80)

    for model_name, model in build_models().items():
        print(f"\nTraining {model_name}...")
        model.fit(X_train_scaled, y_train)

        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

        metrics = {
            "Model": model_name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "AUC Score": roc_auc_score(y_test, y_pred_proba),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1 Score": f1_score(y_test, y_pred, zero_division=0),
            "MCC Score": matthews_corrcoef(y_test, y_pred),
        }
        results.append(metrics)

        save_pickle(MODEL_DIR / model_filename(model_name), model)

        print(f"  Accuracy:  {metrics['Accuracy']:.4f}")
        print(f"  AUC Score: {metrics['AUC Score']:.4f}")
        print(f"  Precision: {metrics['Precision']:.4f}")
        print(f"  Recall:    {metrics['Recall']:.4f}")
        print(f"  F1 Score:  {metrics['F1 Score']:.4f}")
        print(f"  MCC Score: {metrics['MCC Score']:.4f}")

    results_df = pd.DataFrame(results).set_index("Model")
    results_df.to_csv(MODEL_DIR / "results.csv")

    save_pickle(MODEL_DIR / "scaler.pkl", scaler)
    save_pickle(MODEL_DIR / "feature_names.pkl", list(X.columns))

    sample_upload_df = pd.concat(
        [X_test.reset_index(drop=True), y_test.rename("Target").reset_index(drop=True)],
        axis=1,
    ).head(20)
    sample_upload_df.to_csv(MODEL_DIR / "sample_upload.csv", index=False)
    sample_upload_df.to_csv(ROOT_DIR / "test_data.csv", index=False)

    print("\n" + "=" * 80)
    print("SAVING MODELS AND RESULTS")
    print("=" * 80)
    for model_name in build_models().keys():
        print(f"Saved: {MODEL_DIR / model_filename(model_name)}")
    print(f"Saved: {MODEL_DIR / 'scaler.pkl'}")
    print(f"Saved: {MODEL_DIR / 'results.csv'}")
    print(f"Saved: {MODEL_DIR / 'feature_names.pkl'}")
    print(f"Saved: {MODEL_DIR / 'sample_upload.csv'}")
    print(f"Saved: {ROOT_DIR / 'test_data.csv'}")

    print("\n" + "=" * 80)
    print("SUMMARY OF RESULTS")
    print("=" * 80)
    print(results_df.round(4))
    overall_winner, overall_score = calculate_overall_winner(results_df)
    print(f"\nOverall Winner: {overall_winner} (average metric score: {overall_score:.4f})")
    print("\nTraining Complete! All models and results saved.")


if __name__ == "__main__":
    main()
