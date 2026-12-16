import argparse
import hashlib
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.rfm import FEATURES

REPORT_DIR = Path("reports")
ARTIFACT_DIR = Path("artifacts")


def pseudonym(customer_id, salt="rfm-demo"):
    # KEY: one-way hash -> same customer always gets the same nickname, but
    # nobody can reverse it to the real ID. Like a gym locker number.
    return hashlib.sha256(f"{salt}:{customer_id}".encode()).hexdigest()[:8]


def profile_table(df):
    # KEY: MEDIAN of RAW units (days, visits, pounds), not scaled values.
    # Scaled numbers mean nothing to a human reader, and medians ignore whales.
    g = df.groupby("cluster_id")
    out = g.agg(
        customers=("customer_id", "size"),
        median_recency_days=("recency_days", "median"),
        median_frequency=("frequency", "median"),
        median_monetary_gbp=("monetary_gbp", "median"),
        median_aov_gbp=("aov_gbp", "median"),  # AOV used only for profiling
        total_spend_gbp=("monetary_gbp", "sum"),
    )
    out["pct_customers"] = (out["customers"] / len(df) * 100).round(1)
    out["pct_spend"] = (out["total_spend_gbp"] / df["monetary_gbp"].sum() * 100).round(1)
    return out.round(1)


def load_or_create_mapping(path, cluster_ids):
    # KEY: names live in a JSON file, written AFTER you read the profiles.
    # IDs can change on retrain, so we store a stable id -> name table.
    if path.exists():
        with open(path) as f:
            return {int(k): v for k, v in json.load(f).items()}
    mapping = {int(c): f"cluster_{c}" for c in cluster_ids}
    with open(path, "w") as f:
        json.dump(mapping, f, indent=2)
    return mapping


def embed(bundle, rfm):
    # KEY: reuse the SAVED scaler (never refit), so the numbers go through
    # exactly the same recipe as in training.
    x = np.log1p(rfm[FEATURES].to_numpy(dtype=float))
    return bundle["scaler"].transform(x)


def plot_pca(X, labels, mapping, path):
    # KEY: PCA is for LOOKING only. A nice-looking scatter is not proof that
    # clusters are good, since 3D squashed to 2D hides overlap.
    pca = PCA(n_components=2, random_state=42)
    z = pca.fit_transform(X)
    fig, ax = plt.subplots(figsize=(7, 6))
    for c in sorted(set(labels)):
        m = labels == c
        ax.scatter(z[m, 0], z[m, 1], s=8, alpha=0.5, label=f"{c}: {mapping[c]}")
    ax.legend(markerscale=2)
    ax.set_title(f"PCA view (explains {pca.explained_variance_ratio_.sum():.0%})")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return [float(v) for v in pca.explained_variance_ratio_]


def plot_profile(df, prof, mapping, path):
    # KEY: each bar = cluster median / overall median. 1.0 means "typical",
    # 3.0 means "3x the typical customer". Makes different units comparable.
    cols = ["median_recency_days", "median_frequency", "median_monetary_gbp"]
    overall = df[FEATURES].median().to_numpy()
    ratio = prof[cols].to_numpy() / overall
    width = 0.8 / len(prof)
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, cid in enumerate(prof.index):
        ax.bar(np.arange(3) + i * width, ratio[i], width, label=f"{cid}: {mapping[cid]}")
    ax.axhline(1, color="k", lw=0.8)
    ax.set_xticks(np.arange(3) + 0.4 - width / 2, FEATURES)
    ax.set_ylabel("cluster median / overall median")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="2011-12-01")
    parser.add_argument("--compare-tag", default=None)
    args = parser.parse_args()
    tag = args.tag

    df = pd.read_pickle(f"data/processed/rfm_labeled_{tag}.pkl")
    bundle = joblib.load(ARTIFACT_DIR / f"model_{tag}.joblib")
    km = bundle["kmeans"]
    mapping = load_or_create_mapping(
        ARTIFACT_DIR / f"mapping_{tag}.json", sorted(df["cluster_id"].unique())
    )
    X = embed(bundle, df)
    labels = df["cluster_id"].to_numpy()

    prof = profile_table(df)
    prof.insert(0, "segment", [mapping[c] for c in prof.index])
    prof.to_csv(REPORT_DIR / f"cluster_profiles_{tag}.csv")
    print(prof.to_string())

    var = plot_pca(X, labels, mapping, REPORT_DIR / f"pca_scatter_{tag}.png")
    plot_profile(df, prof, mapping, REPORT_DIR / f"profile_chart_{tag}.png")

    # KEY: distance to OWN centroid. The 95th percentile per cluster becomes
    # the "far from the flag" reference used by the CLI in Phase 5.
    dist = np.linalg.norm(X - km.cluster_centers_[labels], axis=1)
    df = df.assign(centroid_distance=dist)
    p95 = df.groupby("cluster_id")["centroid_distance"].quantile(0.95).round(3)

    out = df.sort_values("centroid_distance", ascending=False).head(10).copy()
    out["customer_id"] = out["customer_id"].map(pseudonym)
    out["segment"] = out["cluster_id"].map(mapping)
    cols = ["customer_id", "segment", *FEATURES, "centroid_distance"]
    out[cols].round(2).to_csv(REPORT_DIR / f"outliers_{tag}.csv", index=False)
    print("\nTOP 10 OUTLIERS (pseudonymized)\n", out[cols].round(2).to_string(index=False))

    metrics = {
        "pca_explained_variance": var,
        "centroid_distance_p95": {int(k): float(v) for k, v in p95.items()},
    }
    with open(ARTIFACT_DIR / f"metrics_{tag}.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("\nPCA explained variance:", [round(v, 3) for v in var])
    print("p95 centroid distance:", metrics["centroid_distance_p95"])

    if args.compare_tag:
        # KEY: apply the FROZEN model (no refit) to a different snapshot and
        # see whether segment shares and profiles move. Like re-weighing
        # people on the same scale in another month.
        other = pd.read_pickle(f"data/processed/rfm_{args.compare_tag}.pkl")
        other["cluster_id"] = km.predict(embed(bundle, other))
        print(f"\nFROZEN MODEL ON {args.compare_tag} (windows differ, so approximate)")
        op = profile_table(other)
        op.insert(0, "segment", [mapping.get(c, str(c)) for c in op.index])
        print(op.to_string())


if __name__ == "__main__":
    main()