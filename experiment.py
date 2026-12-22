"""Rank agreement with the full-data model at increasing sample sizes."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier

SEED = 131


def ranking(X, y, seed):
    return RandomForestClassifier(150, random_state=seed).fit(X, y).feature_importances_


def run():
    X, y = load_breast_cancer(return_X_y=True)
    full = ranking(X, y, SEED)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(y))
    rows = []
    for n in (50, 100, 200, 300, 450):
        agree = [spearmanr(ranking(X[order[:n]], y[order[:n]], s), full).statistic for s in range(5)]
        rows.append({"rows_used": n, "agreement_with_full": np.mean(agree), "spread": np.std(agree)})
    table = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(table.rows_used, table.agreement_with_full, table.spread, marker="o")
    ax.set_xlabel("training rows")
    ax.set_ylabel("Spearman with the 569-row ranking")
    return table, fig


if __name__ == "__main__":
    from report import save

    save(*run())
