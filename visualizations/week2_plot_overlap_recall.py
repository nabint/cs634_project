"""Redraw the Week 2 synthetic-overlap recall chart from the notebook results."""

from pathlib import Path

import matplotlib.pyplot as plt


OUTPUT = Path("week2_results/overlap_recall.png")
DISTANCES = (0, 2, 4)
POSITIVE_RATE = 0.10

# Recall values from synthetic_metrics in class_overlap.ipynb and the
# Week 3 Deliverable (2) PDF, physical page 11. Each run had 100 test positives.
RECALL = {
    "Logistic Regression": (0.00, 0.46, 0.94),
    "Decision Tree": (0.09, 0.51, 0.92),
    "Random Forest": (0.00, 0.45, 0.93),
}


def main():
    figure, axis = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
    for model, values in RECALL.items():
        axis.plot(DISTANCES, values, marker="o", label=model)

    axis.axhline(POSITIVE_RATE, color="gray", linestyle="--", linewidth=1)
    axis.set_title("Recall at a fixed 10% positive rate")
    axis.set_xlabel("Distance between class means")
    axis.set_ylabel("Positive-class recall")
    axis.set_xticks(DISTANCES)
    axis.set_ylim(-0.03, 1.03)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(loc="upper left", frameon=False)

    OUTPUT.parent.mkdir(exist_ok=True)
    figure.savefig(OUTPUT, dpi=180)
    plt.close(figure)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
