# When Classification Algorithms Fail on Imbalanced Data

For our CS 634 project, we looked at what happens when the cases we want to catch are rare. We tested Logistic Regression, Decision Tree, and Random Forest on Credit Card Fraud, Bank Marketing, and Spambase. Along with accuracy, we looked at precision, recall, and F1 to see how well the models caught fraud, subscribers, and spam.

## Getting started

Run `python download_data.py` to download any missing CSV files into `data/`.

```sh
python -m pip install -r requirements.txt
```



## What we ran each week

- **Week 1.** Run `python week1_baseline_verification.py` to see how the three models perform on the original data.
- **Week 2.** Run `python week2_class_imbalance_experiment.py` to see what changes as the number of positive examples in training goes up. For just the 60/40 and 95/5 Spambase comparison, run `python week2_spambase_imbalance.py`.
- **Week 3.** Run `python week3_class_weighting.py` to compare the models with and without class weighting. It saves the results used in the final report in `week4_results/`. The sampling scripts, `week3_oversampler.py` and `week3_undersampler.py`, split the data before changing the class balance in training. Run `python week3_sampling_comparison.py` to save the baseline, undersampling, and oversampling scores in `week3_results/week3_sampling_comparison.csv`.
- **Week 4.** Open `class_overlap.ipynb` in Jupyter for the final class overlap and data cleaning experiments.

## Reading the Week 2 results

We trained the models with 5%, 10%, 20%, 30%, 40%, and 50% positive examples. For each dataset, the total number of training rows stayed the same, and every model used the same test set with equal numbers of positives and negatives. Rows with identical feature values were kept together when we split the data. The original report doesn’t say exactly how the rows were selected, so the scores from this rerun are different.

- All 54 model results are in [the Week 2 scores CSV](week2_results/week2_class_imbalance_results.csv).
- The comparison table subtracts the reference score from the 5% score. The reference is the 50% training run for Credit Card Fraud and Bank Marketing. For Spambase, it’s the original baseline, which uses the original class mix in its test set. The differences are in percentage points. [Week 2 comparisons CSV](week2_results/week2_class_imbalance_comparisons.csv)

To redraw the charts, use the (visualizations/README.md).



## GenAI was used entirely for the visualizations code, and only slightly ( extremely minimal ) for other experiments.
