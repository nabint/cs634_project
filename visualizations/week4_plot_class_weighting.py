from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


RESULTS = Path("week4_results/week4_class_weighting_results.csv")
FIGURES = RESULTS.parent / "figures"
DATASETS = ("Credit Card Fraud", "Bank Marketing", "Spambase")
MODELS = ("Logistic Regression", "Decision Tree", "Random Forest")
METHODS = ("Original", "Class weighting")
LEGEND = ("Original", "Class-weighted")


def read_test_results(path):
    results = pd.read_csv(path).rename(columns={"Treatment": "Method"})
    results["Test Set"] = results["Test Set"].replace({
        "Full holdout": "Full test set",
        "Balanced subset": "Balanced test set",
    })
    return results


def read_weighting_results():
    older_results = RESULTS.with_name("final_weighting_results.csv")
    if not RESULTS.is_file() and older_results.is_file():
        return read_test_results(older_results)
    return read_test_results(RESULTS)


def scores_for(results, dataset, model, test_set, metric):
    return [results.loc[(dataset, model, test_set, method), metric] for method in METHODS]


def plot_all_datasets(results):
    metrics = [
        ("Full test precision", "Full test set", "Precision (%)"),
        ("50/50 test precision", "Balanced test set", "Precision (%)"),
        ("Recall", "Full test set", "Recall (%)"),
    ]
    ink, muted = "#192B3B", "#455A6C"
    original, weighted = "#3F5877", "#09776E"
    figure = plt.figure(figsize=(11.6, 6.0), facecolor="white")
    grid = figure.add_gridspec(
        1, 4, width_ratios=[1.48, 2.76, 2.76, 2.76],
        left=0.035, right=0.970, bottom=0.14, top=0.79, wspace=0.19,
    )
    labels = figure.add_subplot(grid[0])
    axes = [figure.add_subplot(grid[i], sharey=labels) for i in range(1, 4)]
    for axis in [labels, *axes]:
        axis.set_ylim(11.75, -0.58)
        axis.axhspan(3.59, 7.55, color="#F2F6F8", zorder=0)
        axis.tick_params(axis="y", left=False, labelleft=False)
        axis.spines[["left", "right", "top"]].set_visible(False)
    labels.set_xlim(0, 1)
    labels.set_axis_off()

    for group, dataset in enumerate(DATASETS):
        top = 4 * group
        labels.text(0.02, top, dataset, color=ink, fontsize=10.3, fontweight="bold", va="center")
        for offset, model in enumerate(MODELS, start=1):
            y = top + offset
            labels.text(0.07, y, model, color=muted, fontsize=9.1, va="center")
            for axis, (_, test_set, metric) in zip(axes, metrics, strict=True):
                before, after = scores_for(results, dataset, model, test_set, metric)
                y_before, y_after = y - 0.13, y + 0.13
                axis.plot([before, after], [y_before, y_after], color="#94A3B2", linewidth=1.5, zorder=2)
                axis.scatter(before, y_before, marker="o", s=30, facecolor="white",
                             edgecolor=original, linewidth=1.4, zorder=3)
                axis.scatter(after, y_after, marker="D", s=28, facecolor=weighted,
                             edgecolor="white", linewidth=0.45, zorder=4)

    for axis, (title, _, _) in zip(axes, metrics, strict=True):
        axis.set_title(title, loc="left", color=ink, fontsize=11, fontweight="bold", pad=12)
        axis.set_xlim(-3, 103)
        axis.set_xticks([0, 25, 50, 75, 100])
        axis.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        axis.grid(axis="x", linewidth=0.75, color="#DCE5EC")
        axis.set_axisbelow(True)
        axis.spines["bottom"].set_color("#CCD7DF")
        axis.tick_params(axis="x", labelsize=9, colors=muted, length=0, pad=6)

    figure.text(0.037, 0.937, "Precision and recall before and after class weighting",
                color=ink, fontsize=17, fontweight="bold", va="top")
    figure.legend(
        handles=[
            Line2D([], [], linestyle="none", marker="o", markersize=6, markerfacecolor="white",
                   markeredgecolor=original, markeredgewidth=1.4, label=LEGEND[0]),
            Line2D([], [], linestyle="none", marker="D", markersize=5, markerfacecolor=weighted,
                   markeredgecolor=weighted, label=LEGEND[1]),
        ],
        loc="upper left", bbox_to_anchor=(0.035, 0.875), ncols=2, frameon=False,
        borderaxespad=0, handletextpad=0.5, columnspacing=1.45, labelcolor=ink,
    )
    figure.text(0.037, 0.055, "Recall is the same for both test sets because they contain the same positive cases.",
                color=muted, fontsize=9, va="center")
    figure.savefig(FIGURES / "class_weighting_precision_recall.png", dpi=210, facecolor="white")
    plt.close(figure)


def plot_two_datasets(results):
    ink, muted = "#172B3C", "#435A6D"
    colors = ("#70849B", "#067B72")
    metrics = ("Precision (%)", "Recall (%)")
    figure, axes = plt.subplots(2, 2, figsize=(11.2, 6.5), sharey=True, facecolor="white")
    figure.subplots_adjust(left=0.105, right=0.968, top=0.77, bottom=0.10, wspace=0.20, hspace=0.52)
    x = np.arange(len(MODELS))
    width = 0.33
    for row, dataset in enumerate(DATASETS[:2]):
        for column, metric in enumerate(metrics):
            axis = axes[row, column]
            score_pairs = [scores_for(results, dataset, model, "Full test set", metric) for model in MODELS]
            for index, values in enumerate(zip(*score_pairs)):
                bars = axis.bar(x + (index - 0.5) * width, values, width=width,
                                color=colors[index], label=LEGEND[index], zorder=3)
                axis.bar_label(bars, labels=[f"{value:.1f}%" for value in values],
                               padding=3, fontsize=8.6, color=ink)
            axis.set_ylim(0, 111)
            axis.set_xticks(x, MODELS, fontsize=9)
            axis.set_yticks((0, 25, 50, 75, 100))
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
            axis.grid(axis="y", color="#DFE6ED", linewidth=0.8)
            axis.tick_params(axis="both", length=0, pad=5, colors=muted)
            axis.spines[["top", "right", "left"]].set_visible(False)
            axis.spines["bottom"].set_color("#CFD9E3")

    for column, title in enumerate(("Precision", "Recall")):
        bounds = axes[0, column].get_position()
        center = (bounds.x0 + bounds.x1) / 2
        figure.text(center, 0.805, title, ha="center", color=ink, fontsize=13, fontweight="bold")
    for row, dataset in enumerate(DATASETS[:2]):
        bounds = axes[row, 0].get_position()
        center = (bounds.y0 + bounds.y1) / 2
        figure.text(0.025, center, dataset, rotation=90, ha="center", va="center",
                    color=ink, fontsize=11, fontweight="bold")

    figure.text(0.044, 0.948, "Before and after class weighting",
                color=ink, fontsize=20, fontweight="bold", va="top")
    figure.text(0.045, 0.887, "Scores on the full test set for each dataset", color=muted, fontsize=11)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.968, 0.94),
                  frameon=False, ncols=2, labelcolor=ink, fontsize=10.5)
    figure.savefig(FIGURES / "class_weighting_precision_recall_bars.png", dpi=210, facecolor="white")
    plt.close(figure)


def main():
    results = read_weighting_results().set_index(["Dataset", "Model", "Test Set", "Method"])
    FIGURES.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10}):
        plot_all_datasets(results)
        plot_two_datasets(results)
    print(f"Saved the class-weighting plots to {FIGURES}")


if __name__ == "__main__":
    main()
