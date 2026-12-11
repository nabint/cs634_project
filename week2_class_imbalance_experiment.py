from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from week1_baseline_verification import (
    RANDOM_STATE,
    load_datasets,
    make_preprocessor,
    train_and_evaluate,
)
from week3_class_weighting import (
    balanced_test_rows,
    make_models,
    positive_class_scores,
    split_train_and_test,
)


POSITIVE_SHARES = (5, 10, 20, 30, 40, 50)
RESULTS_CSV = Path("week2_results/week2_class_imbalance_results.csv")
COMPARISONS_CSV = Path("week2_results/week2_class_imbalance_comparisons.csv")


def run_dataset(dataset, features, labels, positive_shares=POSITIVE_SHARES):
    labels = np.asarray(labels, dtype=int)
    all_training_rows, all_test_rows = split_train_and_test(features, labels)

    test_rows = all_test_rows[balanced_test_rows(labels[all_test_rows])]
    test_features = features.iloc[test_rows]
    test_labels = labels[test_rows]
    test_negatives, test_positives = np.bincount(test_labels, minlength=2)

    random = np.random.default_rng(RANDOM_STATE)
    training_labels = labels[all_training_rows]
    negative_rows = random.permutation(all_training_rows[training_labels == 0])
    positive_rows = random.permutation(all_training_rows[training_labels == 1])

    largest_negative_share = 100 - min(positive_shares)
    largest_positive_share = max(positive_shares)
    rows_from_negatives = len(negative_rows) * 100 // largest_negative_share
    rows_from_positives = len(positive_rows) * 100 // largest_positive_share
    train_size = min(rows_from_negatives, rows_from_positives)
    train_size -= train_size % 20

    results = []
    for positive_share in positive_shares:
        positive_count = train_size * positive_share // 100
        negative_count = train_size - positive_count
        selected_rows = np.concatenate([
            negative_rows[:negative_count],
            positive_rows[:positive_count],
        ])
        train_rows = np.sort(selected_rows)
        training_mix = f"{100 - positive_share}/{positive_share}"

        preprocessor = make_preprocessor(features)
        training_features = preprocessor.fit_transform(features.iloc[train_rows])
        prepared_test_features = preprocessor.transform(test_features)
        for model_name, model in make_models().items():
            model.fit(training_features, labels[train_rows])
            predictions = model.predict(prepared_test_features)
            results.append({
                "Dataset": dataset,
                "Training mix (negative/positive)": training_mix,
                "Algorithm": model_name,
                "Train rows": len(train_rows),
                "Train negatives": negative_count,
                "Train positives": positive_count,
                "Test rows": len(test_rows),
                "Test negatives": int(test_negatives),
                "Test positives": int(test_positives),
                "Accuracy (%)": 100 * accuracy_score(test_labels, predictions),
                **positive_class_scores(test_labels, predictions),
            })
    return pd.DataFrame(results)


def compare_results(results, baseline=None):
    metrics = ["Accuracy (%)", "Precision (%)", "Recall (%)", "F1 (%)"]
    scores = results.set_index(["Training mix (negative/positive)", "Algorithm"])[metrics]
    five_percent = scores.loc["95/5"].round(2)
    if baseline is None:
        reference = scores.loc["50/50"].round(2)
        reference_name = "50% positives (balanced test)"
    else:
        reference = pd.DataFrame(baseline).set_index("Algorithm")[metrics].round(2)
        reference_name = "Baseline (original test mix)"

    differences = (five_percent - reference).round(2)
    average = pd.DataFrame([differences.mean().round(2)], index=["Average"])
    comparison = pd.concat(
        {
            "5% positives (balanced test)": five_percent,
            reference_name: reference,
            "Difference (percentage points)": differences,
            "Average (percentage points)": average,
        },
        names=["Dataset Version", "Algorithm"],
    ).reset_index()
    comparison.insert(0, "Dataset", results["Dataset"].iat[0])
    return comparison


def main():
    results_by_dataset = []
    comparisons_by_dataset = []
    for name, features, labels in load_datasets():
        print(f"Testing training mixes for {name}", flush=True)
        results = run_dataset(name, features, labels)
        results_by_dataset.append(results)
        baseline = train_and_evaluate(name, features, labels) if name == "Spambase" else None
        comparisons_by_dataset.append(compare_results(results, baseline))

    results = pd.concat(results_by_dataset, ignore_index=True)
    comparisons = pd.concat(comparisons_by_dataset, ignore_index=True)
    RESULTS_CSV.parent.mkdir(exist_ok=True)
    results.round(6).to_csv(RESULTS_CSV, index=False)
    comparisons.to_csv(COMPARISONS_CSV, index=False, float_format="%.2f")
    print(f"Saved {len(results)} model results to {RESULTS_CSV}")
    print(f"Saved comparisons to {COMPARISONS_CSV}")


if __name__ == "__main__":
    main()
