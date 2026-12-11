from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

if __package__:
    from .week4_plot_class_weighting import read_test_results, read_weighting_results
else:
    from week4_plot_class_weighting import read_test_results, read_weighting_results


RESULTS = Path("week4_results")
FIGURES = RESULTS / "figures"
COLORS = ["#245478", "#A84925", "#237C70"]


def save_figure(figure, filename):
    figure.savefig(FIGURES / filename, dpi=180, bbox_inches="tight", pad_inches=0.25)
    plt.close(figure)


def percent_axis(axis):
    axis.set_ylim(0, 106)
    axis.yaxis.set_major_formatter(PercentFormatter())
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)


def plot_fraud_scores():
    data = pd.read_csv(RESULTS / "fraud_training_ratio_full_holdout.csv")
    data = data.loc[data["Algorithm"] == "Random Forest"].sort_values("Train Positives")
    figure, axis = plt.subplots(figsize=(8.6, 4.7), layout="constrained")
    counts = data["Train Positives"]
    for metric, color, marker in zip(("Accuracy", "Precision", "Recall"), COLORS, ("s", "^", "o")):
        axis.plot(counts, data[f"{metric} (%)"], color=color, marker=marker, linewidth=2.4, label=metric)
    axis.set_xticks(counts)
    axis.set_xlabel("Fraud examples in 50,000 training rows")
    axis.set_ylabel("Score on the full test set")
    axis.set_title("Random Forest missed fraud despite high accuracy", loc="left", fontweight="bold")
    percent_axis(axis)
    axis.legend(loc="lower right", frameon=False)
    for count, recall in zip(counts, data["Recall (%)"]):
        axis.annotate(f"{recall:.1f}%", (count, recall), xytext=(0, -16),
                      textcoords="offset points", ha="center", color=COLORS[2])
    save_figure(figure, "fraud_accuracy_precision_recall.png")


def plot_overlap():
    data = pd.read_csv(RESULTS / "overlap_check.csv")
    figure, axis = plt.subplots(figsize=(8.6, 4.7), layout="constrained")
    for (name, rows), color, marker in zip(data.groupby("Model", sort=False), COLORS, ("o", "s", "^")):
        axis.plot(rows["Class Center Distance"], rows["Recall (%)"], color=color,
                  marker=marker, linewidth=2.4, label=name)
    axis.set_xticks([0, 2, 4], ["0 (same distribution)", "2", "4"])
    axis.set_xlabel("Distance between class centers")
    axis.set_ylabel("Positive recall")
    axis.set_title("Positive recall fell as the classes overlapped", loc="left", fontweight="bold")
    percent_axis(axis)
    axis.legend(loc="upper left", frameon=False)
    save_figure(figure, "overlap_recall.png")


def plot_fraud_after_weighting():
    data = read_weighting_results()
    data = data.loc[(data["Dataset"] == "Credit Card Fraud")
                    & (data["Model"] == "Logistic Regression")
                    & (data["Test Set"] == "Full test set")]
    figure, axes = plt.subplots(1, 2, figsize=(8.6, 4.2), layout="constrained")
    for axis, field, heading, limit in zip(
        axes, ("True Positives", "False Positives"), ("Fraud cases caught", "False alarms"), (123, 1430)
    ):
        bars = axis.bar(data["Method"], data[field], color=[COLORS[0], COLORS[2]], width=0.55)
        axis.set_ylim(0, limit)
        axis.bar_label(bars, labels=[f"{value:,}" for value in data[field]], padding=5)
        axis.set_title(heading, loc="left")
        axis.set_ylabel("Number of transactions")
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    figure.suptitle("Logistic Regression with and without class weighting", fontsize=14, fontweight="bold")
    save_figure(figure, "fraud_weighting_tradeoff.png")


def plot_bank_methods():
    data = read_test_results(RESULTS / "bank_mitigation_comparison.csv")
    data = data.loc[(data["Model"] == "Random Forest") & (data["Test Set"] == "Full test set")]
    figure, axis = plt.subplots(figsize=(8.6, 4.7), layout="constrained")
    axis.scatter(data["False Positives"], data["True Positives"], color=COLORS[0], s=65, zorder=3)
    labels = ["Original", "Undersampling", "Oversampling", "Tomek Links", "Edited Nearest Neighbors"]
    offsets = [(5, -14), (-7, 7), (7, 9), (7, -10), (6, 7)]
    for (_, row), label, (dx, dy) in zip(data.iterrows(), labels, offsets):
        axis.annotate(label, (row["False Positives"], row["True Positives"]),
                      xytext=(dx, dy), textcoords="offset points", ha="right" if dx < 0 else "left")
    axis.set_xlim(left=0)
    axis.set_ylim(0, 800)
    axis.set_xlabel("Non-subscribers flagged by mistake")
    axis.set_ylabel("Subscribers caught")
    axis.set_title("Random Forest results for Bank Marketing", loc="left", fontweight="bold")
    axis.grid(alpha=0.25)
    save_figure(figure, "bank_mitigation_tradeoffs.png")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    plot_fraud_scores()
    plot_overlap()
    plot_fraud_after_weighting()
    plot_bank_methods()
    print(f"Saved figures to {FIGURES}")


if __name__ == "__main__":
    main()
