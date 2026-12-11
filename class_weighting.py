"""Compare each original model with its class-weighted version."""

from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier

from baseline_verification import RANDOM_STATE, load_datasets, make_preprocessor


RESULTS_CSV = Path("week4_results/final_weighting_results.csv")


def class_weights(dataset, labels):
    if dataset == "Credit Card Fraud":
        negatives, positives = np.bincount(labels, minlength=2)
        return {0: len(labels) / (2 * negatives), 1: ceil(len(labels) / (2 * positives))}
    return "balanced"


def balanced_test_rows(labels):
    # Keep every positive and sample the same number of negatives.
    positives = np.flatnonzero(labels == 1)
    negatives = np.flatnonzero(labels == 0)
    rng = np.random.default_rng(RANDOM_STATE)
    sampled_negatives = rng.choice(negatives, size=len(positives), replace=False)
    return np.sort(np.concatenate([positives, sampled_negatives]))


def score_model(labels, predictions, probabilities):
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    precision, recall, _ = precision_recall_curve(labels, probabilities)
    return {
        "Accuracy (%)": 100 * accuracy_score(labels, predictions),
        "Balanced Accuracy (%)": 100 * balanced_accuracy_score(labels, predictions),
        "Precision (%)": 100 * precision_score(labels, predictions, zero_division=0),
        "Recall (%)": 100 * recall_score(labels, predictions, zero_division=0),
        "F1 (%)": 100 * f1_score(labels, predictions, zero_division=0),
        "PR-AUC (%)": 100 * auc(recall, precision),
        "False Positives": fp,
        "Missed Positives": fn,
        "True Positives": tp,
        "True Negatives": tn,
    }


def compare_models(dataset, features, labels):
    labels = labels.to_numpy()
    # Keep identical feature rows together in either training or testing.
    groups = pd.util.hash_pandas_object(features, index=False)
    split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    train_rows, test_rows = next(split.split(features, labels, groups))
    assert not groups.iloc[train_rows].isin(groups.iloc[test_rows]).any()

    preprocessor = make_preprocessor(features)
    X_train = preprocessor.fit_transform(features.iloc[train_rows])
    X_test = preprocessor.transform(features.iloc[test_rows])
    y_train, y_test = labels[train_rows], labels[test_rows]
    balanced_rows = balanced_test_rows(y_test)
    assert len(balanced_rows) == 2 * y_test.sum() > 0

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }
    treatments = [("Original", None), ("Class weighting", class_weights(dataset, y_train))]
    test_sets = [("Full holdout", slice(None)), ("Balanced subset", balanced_rows)]

    for model_name, estimator in models.items():
        for treatment, weights in treatments:
            model = clone(estimator).set_params(class_weight=weights)
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            probabilities = model.predict_proba(X_test)[:, 1]

            for test_name, rows in test_sets:
                test_labels = y_test[rows]
                yield {
                    "Dataset": dataset,
                    "Model": model_name,
                    "Treatment": treatment,
                    "Test Set": test_name,
                    "Test Rows": len(test_labels),
                    "Test Positives": int(test_labels.sum()),
                    **score_model(test_labels, predictions[rows], probabilities[rows]),
                }


def main():
    results = []
    for dataset, features, labels in load_datasets():
        print(f"Checking class weighting on {dataset}", flush=True)
        results.extend(compare_models(dataset, features, labels))

    RESULTS_CSV.parent.mkdir(exist_ok=True)
    pd.DataFrame(results).round(6).to_csv(RESULTS_CSV, index=False)
    print(f"Saved {RESULTS_CSV}")


if __name__ == "__main__":
    main()
