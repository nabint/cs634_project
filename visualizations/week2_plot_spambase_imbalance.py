from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from week2_spambase_imbalance import RESULTS_CSV


OUTPUT = Path("week4_results/figures/spambase_controlled_imbalance.png")


def main():
    scores = pd.read_csv(RESULTS_CSV)
    metrics = ["Accuracy", "Precision", "Recall", "F1"]
    columns = [f"{metric} (%)" for metric in metrics]
    averages = scores.groupby("Training mix (non-spam/spam)")[columns].mean()

    ink = "#182C40"
    figure, axis = plt.subplots(figsize=(9.2, 4.8))
    figure.subplots_adjust(left=0.093, right=0.978, top=0.75, bottom=0.15)
    positions = np.arange(len(metrics))
    width = 0.32
    for offset, mix, color in [(-0.5, "60/40", "#607F9E"), (0.5, "95/5", "#AA501F")]:
        values = averages.loc[mix, columns]
        bars = axis.bar(positions + offset * width, values, width,
                        color=color, label=mix, zorder=3)
        axis.bar_label(bars, labels=[f"{value:.1f}%" for value in values],
                       padding=4, color=ink, fontsize=10)

    axis.set_xticks(positions, metrics)
    axis.set_ylim(0, 106)
    axis.set_yticks([0, 25, 50, 75, 100])
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    axis.tick_params(axis="both", length=0, pad=6, colors=ink)
    axis.grid(axis="y", color="#DCE5EA", linewidth=0.8)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#BFCBD5")

    figure.text(0.05, 0.95, "Spambase scores with fewer spam examples in training",
                color=ink, fontsize=17, fontweight="bold", va="top")
    figure.text(0.05, 0.875, "Average across Logistic Regression, Decision Tree, and Random Forest",
                color="#43576A", fontsize=10)
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, title="Training mix (non-spam/spam)", ncols=2,
                  frameon=False, loc="upper right", bbox_to_anchor=(0.976, 0.862))
    training_rows = scores["Train rows"].iloc[0]
    test_rows = scores["Test rows"].iloc[0]
    figure.text(0.05, 0.038,
                f"Both runs used {training_rows:,} training emails and the same {test_rows:,} test emails.",
                fontsize=9, color="#43576A")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=210, facecolor="white")
    plt.close(figure)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
