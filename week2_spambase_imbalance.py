from pathlib import Path

import pandas as pd

from week1_baseline_verification import DATA_DIR
from week2_class_imbalance_experiment import run_dataset


RESULTS_CSV = Path("week2_results/week2_spambase_fixed_size_imbalance.csv")
SPAM_PERCENTAGES = (40, 5)


def run_experiment():
    emails = pd.read_csv(DATA_DIR / "spambase.csv")
    labels = emails.pop("spam")
    results = run_dataset("Spambase", emails, labels, positive_shares=SPAM_PERCENTAGES)
    return results.drop(columns="Dataset").rename(columns={
        "Training mix (negative/positive)": "Training mix (non-spam/spam)",
        "Train negatives": "Train non-spam",
        "Train positives": "Train spam",
        "Test negatives": "Test non-spam",
        "Test positives": "Test spam",
    })


def main():
    results = run_experiment()
    RESULTS_CSV.parent.mkdir(exist_ok=True)
    results.round(6).to_csv(RESULTS_CSV, index=False)
    print(results.round(2).to_string(index=False))
    print(f"\nSaved {RESULTS_CSV}")


if __name__ == "__main__":
    main()
