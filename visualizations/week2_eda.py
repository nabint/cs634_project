from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from week1_baseline_verification import load_datasets


OUTPUT_DIR = Path("week2_results/eda")
BASELINE_CSV = Path("week1_results/week1_baseline_results.csv")
BLUE = "#315b82"
ORANGE = "#b54818"

def save_plot(fig, filename):
    path = OUTPUT_DIR / filename
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")


def plot_class_balance(datasets):
    fig, ax = plt.subplots(figsize=(9, 3.2), layout="constrained")
    names = [name for name, _, _ in datasets]
    counts = [int(labels.sum()) for _, _, labels in datasets]
    totals = [len(labels) for _, _, labels in datasets]
    shares = [100 * count / total for count, total in zip(counts, totals)]

    bars = ax.barh(names, shares, color=ORANGE, height=0.55)
    labels = [f"{share:.2f}% ({count:,} of {total:,})"
              for share, count, total in zip(shares, counts, totals)]
    ax.bar_label(bars, labels=labels, padding=5)
    ax.invert_yaxis()
    ax.set_title("How common is the positive class?")
    ax.set_xlim(0, 60)
    ax.set_xlabel("Share of all rows (%)")
    ax.grid(axis="y", visible=False)
    save_plot(fig, "class_balance.png")


def plot_feature_overlap(datasets):
    fig, axes = plt.subplots(1, len(datasets), figsize=(12, 4.1), sharey=True, layout="constrained")
    fig.suptitle("One feature compared across classes")

    for ax, (name, features, labels) in zip(axes, datasets):
        if name == "Credit Card Fraud":
            ranges = ["Under 10", "10 to <25", "25 to <50", "50 to <100", "100+"]
            groups = pd.cut(
                features["Amount"], [-np.inf, 10, 25, 50, 100, np.inf],
                labels=ranges, right=False,
            )
            feature_name = "Transaction amount"
        elif name == "Bank Marketing":
            ranges = ["Under 30", "30–39", "40–49", "50–59", "60+"]
            groups = pd.cut(
                features["age"], [-np.inf, 30, 40, 50, 60, np.inf],
                labels=ranges, right=False,
            )
            feature_name = "Age (years)"
        else:
            ranges = ["No !", "Has !"]
            groups = (features["char_freq_!"] > 0).map({False: "No !", True: "Has !"})
            feature_name = "Exclamation marks"

        # Use the count of each class as its own total.
        shares = 100 * pd.crosstab(groups, labels, normalize="columns").reindex(ranges, fill_value=0)
        x = np.arange(len(ranges))
        ax.bar(x - 0.18, shares[0], width=0.36, color=BLUE, label="Majority class")
        ax.bar(x + 0.18, shares[1], width=0.36, color=ORANGE, label="Positive class")
        ax.set_title(name)
        ax.set_xticks(x, ranges, fontsize=8)
        ax.set_xlabel(feature_name)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="x", visible=False)

    axes[0].set_ylabel("Share within each class (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    save_plot(fig, "feature_overlap.png")


def plot_baseline_scores(scores, dataset_names):
    fig, axes = plt.subplots(1, len(dataset_names), figsize=(11, 4.2), sharey=True, layout="constrained")
    fig.suptitle("Week 1 baseline accuracy and recall")
    algorithms = scores["Algorithm"].drop_duplicates().tolist()
    x = np.arange(len(algorithms))
    for ax, name in zip(axes, dataset_names):
        dataset = scores[scores["Dataset"] == name].set_index("Algorithm").loc[algorithms]
        accuracy = ax.bar(x - 0.18, dataset["Accuracy (%)"], width=0.36, color=BLUE, label="Accuracy")
        recall = ax.bar(x + 0.18, dataset["Recall (%)"], width=0.36, color=ORANGE, label="Positive-class recall")
        ax.bar_label(accuracy, fmt="%.2f", padding=2, fontsize=8)
        ax.bar_label(recall, fmt="%.2f", padding=2, fontsize=8)
        ax.set_title(name)
        ax.set_xticks(x, [algorithm.replace(" ", "\n", 1) for algorithm in algorithms])
        ax.set_ylim(0, 110)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="x", visible=False)

    axes[0].set_ylabel("Test score (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    save_plot(fig, "baseline_accuracy_recall.png")


def main():
    plt.style.use("seaborn-v0_8-whitegrid")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    datasets = list(load_datasets())
    plot_class_balance(datasets)
    plot_feature_overlap(datasets)

    baseline_csv = BASELINE_CSV
    if not baseline_csv.is_file():
        baseline_csv = BASELINE_CSV.with_name("initial_model_baseline_results.csv")
    if baseline_csv.is_file():
        scores = pd.read_csv(baseline_csv)
        plot_baseline_scores(scores, [name for name, _, _ in datasets])
    else:
        print("Run python week1_baseline_verification.py first to make the baseline score plot.")


if __name__ == "__main__":
    main()
