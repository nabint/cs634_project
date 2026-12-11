from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter


BASELINE = Path("week1_results/week1_baseline_results.csv")
OUTPUT = Path("week4_results/figures/recreated_slides")
MODELS = ("Logistic Regression", "Decision Tree", "Random Forest")

# Spambase Comparison in the Week 3 report, in the order listed in MODELS.
SPAMBASE_95_5 = [
    (77.55, 98.54, 55.92, 71.35),
    (76.72, 96.63, 55.37, 70.40),
    (78.10, 100.00, 56.20, 71.96),
]

# Accuracy and recall from the Week 3 report, in the order listed in MODELS.
SAMPLING_RESULTS = {
    "Random undersampling": {
        "Credit Card Fraud": [(94.92, 94.90), (92.39, 93.88), (95.43, 95.92)],
        "Bank Marketing": [(68.62, 61.63), (64.74, 64.93), (72.54, 66.92)],
    },
    "Random oversampling": {
        "Credit Card Fraud": [(94.89, 92.01), (99.97, 100.00), (100.00, 100.00)],
        "Bank Marketing": [(69.67, 61.99), (94.51, 99.91), (97.39, 99.87)],
    },
}


def paired_bars(axis, categories, before, after, after_label):
    positions = np.arange(len(categories))
    width = 0.36
    axis.bar(positions - width / 2, before, width, color="#537493", label="Original baseline")
    axis.bar(positions + width / 2, after, width, color="#C76531", label=after_label)
    axis.set_xticks(positions, categories)
    axis.set_ylim(0, 105)
    axis.set_yticks([0, 25, 50, 75, 100])
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    axis.grid(axis="y", color="#DDE4E9")
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)


def plot_spambase(baseline):
    metrics = ("Accuracy", "Precision", "Recall", "F1")
    columns = [f"{metric} (%)" for metric in metrics]
    original = baseline.loc["Spambase", list(columns)].mean()
    adjusted = np.mean(SPAMBASE_95_5, axis=0)
    figure, axis = plt.subplots(figsize=(8.3, 4.5), layout="constrained")
    paired_bars(axis, metrics, original, adjusted, "95/5 training mix")
    axis.set_title("Spambase scores with fewer spam examples in training", loc="left")
    axis.set_ylabel("Average across the three models")
    handles, names = axis.get_legend_handles_labels()
    figure.legend(handles, names, loc="outside lower center", ncols=2, frameon=False)
    figure.savefig(OUTPUT / "spambase_imbalance_slide.png", dpi=180)
    plt.close(figure)


def plot_sampling(baseline, method, scores_by_dataset):
    metrics = ("Accuracy", "Recall")
    labels = ("Logistic\nRegression", "Decision\nTree", "Random\nForest")
    figure, axes = plt.subplots(2, 2, figsize=(8.5, 6.5), sharey=True, layout="constrained")
    for row, (dataset, scores) in enumerate(scores_by_dataset.items()):
        original = baseline.loc[dataset].loc[list(MODELS)]
        for column, metric in enumerate(metrics):
            axis = axes[row, column]
            paired_bars(axis, labels, original[f"{metric} (%)"], np.array(scores)[:, column], method)
            axis.set_title(f"{dataset} {metric.lower()}", loc="left")
    handles, names = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, names, loc="outside lower center", ncols=2, frameon=False)
    figure.suptitle(f"Reported scores after {method.lower()}")
    filename = "undersampling_slide.png" if method == "Random undersampling" else "oversampling_slide.png"
    figure.savefig(OUTPUT / filename, dpi=180)
    plt.close(figure)


def main():
    baseline_csv = BASELINE
    older_baseline = BASELINE.with_name("initial_model_baseline_results.csv")
    if not baseline_csv.is_file() and older_baseline.is_file():
        baseline_csv = older_baseline
    baseline = pd.read_csv(baseline_csv).set_index(["Dataset", "Algorithm"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plot_spambase(baseline)
    for method, scores_by_dataset in SAMPLING_RESULTS.items():
        plot_sampling(baseline, method, scores_by_dataset)
    print(f"Saved the redrawn slide charts to {OUTPUT}")


if __name__ == "__main__":
    main()
