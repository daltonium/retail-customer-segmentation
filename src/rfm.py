import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no popup window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler

REPORT_DIR = Path("reports")
# KEY: fixed feature ORDER. A model trained on [recency, frequency, monetary]
# breaks if you later feed [monetary, recency, frequency], like swapping
# the pedals in a car.
FEATURES = ["recency_days", "frequency", "monetary_gbp"]


def make_tag(snapshot, lookback_days=None):
    return snapshot + (f"_lb{lookback_days}" if lookback_days else "")


def build_rfm(clean, snapshot):
    snapshot = pd.Timestamp(snapshot)
    work = clean.assign(line_value=clean["Quantity"] * clean["UnitPrice"])
    # KEY: groupby collapses many rows into ONE row per customer.
    # Like a bank statement: many transactions, one summary per account.
    g = work.groupby("CustomerID")
    rfm = pd.DataFrame(
        {
            "last_purchase": g["InvoiceDate"].max(),
            # KEY: nunique of InvoiceNo = number of VISITS. Using row count
            # would reward a person who bought 30 items in 1 visit over a
            # person who came back 5 times. Basket size is not loyalty.
            "frequency": g["InvoiceNo"].nunique(),
            "monetary_gbp": g["line_value"].sum(),
        }
    )
    # KEY: recency is measured FROM the snapshot, so smaller = more recent.
    # It's like "days since you last called your friend".
    rfm["recency_days"] = (snapshot - rfm["last_purchase"]).dt.days
    rfm["aov_gbp"] = rfm["monetary_gbp"] / rfm["frequency"]
    rfm = rfm.drop(columns="last_purchase").reset_index()
    rfm = rfm.rename(columns={"CustomerID": "customer_id"})
    return rfm[["customer_id", *FEATURES, "aov_gbp"]]


def validate_rfm(rfm):
    # KEY: tripwires for the "one row per customer, all numbers valid" rule.
    assert rfm["customer_id"].is_unique, "duplicate customers"
    assert np.isfinite(rfm[FEATURES + ["aov_gbp"]].to_numpy()).all(), "NaN/inf"
    assert (rfm["recency_days"] >= 0).all(), "negative recency"
    assert (rfm["frequency"] >= 1).all(), "frequency < 1"
    assert (rfm["monetary_gbp"] > 0).all(), "non-positive spend"


def make_matrix(rfm, scaler_name="standard"):
    # KEY: log1p squashes huge values. Spend runs from £3 to £250,000, so one
    # whale would dominate. Analogy: measuring wealth by "number of digits"
    # instead of exact rupees. log1p (log of 1+x) is safe when x = 0.
    x = np.log1p(rfm[FEATURES].to_numpy(dtype=float))
    # KEY: scaling puts all features on the same ruler. Without it, "monetary"
    # (thousands) would drown out "frequency" (single digits) in distance
    # maths. It's like comparing exam marks out of 100 and out of 10 by
    # converting both to percentages.
    scaler = RobustScaler() if scaler_name == "robust" else StandardScaler()
    return scaler.fit_transform(x), scaler


def plot_distributions(rfm, path):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    for i, col in enumerate(FEATURES):
        axes[0, i].hist(rfm[col], bins=50)
        axes[0, i].set_title(f"{col} (raw)")
        axes[1, i].hist(np.log1p(rfm[col]), bins=50)
        axes[1, i].set_title(f"log1p({col})")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_correlation(corr, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", default="2011-12-01")
    parser.add_argument("--lookback-days", type=int, default=None)
    args = parser.parse_args()
    tag = make_tag(args.snapshot, args.lookback_days)

    clean = pd.read_pickle(f"data/processed/clean_purchases_{tag}.pkl")
    rfm = build_rfm(clean, args.snapshot)
    validate_rfm(rfm)
    REPORT_DIR.mkdir(exist_ok=True)
    rfm.to_pickle(f"data/processed/rfm_{tag}.pkl")

    # KEY: skewness measures how lopsided a distribution is. Near 0 is
    # balanced, and above ~1 means a long tail of a few huge values.
    raw_skew = rfm[FEATURES].skew()
    log_skew = np.log1p(rfm[FEATURES]).skew()
    # KEY: correlation checks if two features say the same thing. If
    # frequency and monetary are ~0.9 correlated, the model hears one
    # voice twice. That's why AOV is only added after checking.
    corr = np.log1p(rfm[FEATURES + ["aov_gbp"]]).corr()

    scaled_stats = {}
    for name in ("standard", "robust"):
        xs, _ = make_matrix(rfm, name)
        scaled_stats[name] = {
            "max_abs": np.abs(xs).max(axis=0).round(2).tolist(),
            "share_beyond_3": (np.abs(xs) > 3).mean(axis=0).round(4).tolist(),
        }

    summary = {
        "customers": int(len(rfm)),
        "raw_skew": raw_skew.round(2).to_dict(),
        "log_skew": log_skew.round(2).to_dict(),
        "scaled_stats": scaled_stats,
    }
    with open(REPORT_DIR / f"rfm_summary_{tag}.json", "w") as f:
        json.dump(summary, f, indent=2)
    plot_distributions(rfm, REPORT_DIR / f"rfm_distributions_{tag}.png")
    plot_correlation(corr, REPORT_DIR / f"rfm_correlation_{tag}.png")

    print(rfm.head())
    print(rfm[FEATURES + ["aov_gbp"]].describe().round(2))
    print("Correlation (log space):\n", corr.round(2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()