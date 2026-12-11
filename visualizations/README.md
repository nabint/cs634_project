# Project figures

Run these commands from the project folder in a Python environment with
Matplotlib installed.

| Command | Figures |
|---|---|
| `python -m visualizations.week2_eda` | Class balance, feature overlap, and baseline accuracy and recall in `week2_results/eda/`. |
| `python -m visualizations.week2_plot_overlap_recall` | The Week 2 recall chart on PDF page 11, using the nine saved recall values from `class_overlap.ipynb`. |
| `python -m visualizations.week2_plot_spambase_imbalance` | Compares Spambase scores with 60/40 and 95/5 training ratios. Run `python week2_spambase_imbalance.py` first to save the scores. |
| `python -m visualizations.week4_plot_results` | The four Week 4 report figures in `week4_results/figures/`. These read the saved results CSVs. |
| `python -m visualizations.week4_plot_class_weighting` | The three-dataset chart and the two-dataset bar chart used on slide 16. Both read `week4_results/week4_class_weighting_results.csv`. |
| `python -m visualizations.week4_plot_reported_slide_results` | Draws the charts for slides 8, 18, and 20 from report scores and saves them to `week4_results/figures/recreated_slides/`. |

## Class overlap notebook

`class_overlap.ipynb` contains the code and images used on slides 10, 11, and 15.
Those slides cover class overlap, Tomek Links, and Edited Nearest Neighbors.
The notebook also needs Jupyter and the `imbalanced-learn` package.

## Source of the redrawn charts

`week4_plot_reported_slide_results.py` uses the original scores listed in
`Week 3 Deliverable.pdf`. The earlier experiment script tested 50/50 and 60/40
for Spambase. Slide 8 uses the 95/5 scores saved in the report.

`week3_oversampler.py` and `week3_undersampler.py` split the data before changing
the class balance in training. The separate `week4_bank_mitigations.py` script
from the Week 4 files uses the same test set for every comparison.

Slide 13 contains the Tomek Links diagram.
