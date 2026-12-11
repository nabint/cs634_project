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
    precision_recall_curve,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier

from week1_baseline_verification import RANDOM_STATE, load_datasets, make_preprocessor


RESULTS_CSV = Path("week4_results/week4_class_weighting_results.csv")


def class_weights(dataset, labels):
    if dataset == "Credit Card Fraud":
        negatives, positives = np.bincount(labels, minlength=2)
        negative_weight = len(labels) / (2 * negatives)
        positive_weight = ceil(len(labels) / (2 * positives))
        return {0: negative_weight, 1: positive_weight}
    return "balanced"


def make_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }


def split_train_and_test(features, labels):
    groups = pd.util.hash_pandas_object(features, index=False)
    split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    return next(split.split(features, labels, groups))


def balanced_test_rows(labels):
    positives = np.flatnonzero(labels == 1)
    negatives = np.flatnonzero(labels == 0)
    random = np.random.default_rng(RANDOM_STATE)
    sampled_negatives = random.choice(negatives, size=len(positives), replace=False)
    return np.sort(np.concatenate([positives, sampled_negatives]))


def positive_class_scores(labels, predictions):
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0
    )
    return {
        "Precision (%)": 100 * precision,
        "Recall (%)": 100 * recall,
        "F1 (%)": 100 * f1,
    }


def score_model(labels, predictions, probabilities):
    true_negatives, false_positives, missed_positives, true_positives = confusion_matrix(
        labels, predictions, labels=[0, 1]
    ).ravel()
    curve_precision, curve_recall, _ = precision_recall_curve(labels, probabilities)
    return {
        "Accuracy (%)": 100 * accuracy_score(labels, predictions),
        "Balanced Accuracy (%)": 100 * balanced_accuracy_score(labels, predictions),
        **positive_class_scores(labels, predictions),
        "PR-AUC (%)": 100 * auc(curve_recall, curve_precision),
        "False Positives": false_positives,
        "Missed Positives": missed_positives,
        "True Positives": true_positives,
        "True Negatives": true_negatives,
    }


def compare_models(dataset, features, labels):
    labels = labels.to_numpy()
    train_rows, test_rows = split_train_and_test(features, labels)

    preprocessor = make_preprocessor(features)
    training_features = preprocessor.fit_transform(features.iloc[train_rows])
    test_features = preprocessor.transform(features.iloc[test_rows])
    training_labels = labels[train_rows]
    test_labels = labels[test_rows]
    balanced_rows = balanced_test_rows(test_labels)

    weights = class_weights(dataset, training_labels)
    methods = [("Original", None), ("Class weighting", weights)]
    test_sets = [("Full test set", slice(None)), ("Balanced test set", balanced_rows)]

    for model_name, untrained_model in make_models().items():
        for method, training_weights in methods:
            model = clone(untrained_model).set_params(class_weight=training_weights)
            model.fit(training_features, training_labels)
            predictions = model.predict(test_features)
            probabilities = model.predict_proba(test_features)[:, 1]

            for test_name, rows in test_sets:
                labels_for_test = test_labels[rows]
                yield {
                    "Dataset": dataset,
                    "Model": model_name,
                    "Method": method,
                    "Test Set": test_name,
                    "Test Rows": len(labels_for_test),
                    "Test Positives": int(labels_for_test.sum()),
                    **score_model(labels_for_test, predictions[rows], probabilities[rows]),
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
