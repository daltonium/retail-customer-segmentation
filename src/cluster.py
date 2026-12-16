import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src.evaluate import internal_scores, stability_ari, suggest_k
from src.rfm import FEATURES, make_matrix, make_tag

REPORT_DIR = Path("reports")
ARTIFACT_DIR = Path("artifacts")


def sample_indices(n, size, seed):
    # KEY: a seeded random sample is "deterministic". Same seed gives the same
    # customers every run, so results are reproducible.
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=min(size, n), replace=False))


def kmeans_sweep(X, cfg):
    rows = []
    for k in range(cfg["k_min"], cfg["k_max"] + 1):
        # KEY: n_init=20 means 20 random starting positions, keeping the best.
        # It avoids a bad starting guess trapping K-means in a poor answer.
        km = KMeans(n_clusters=k, n_init=cfg["n_init"], random_state=cfg["seed"])
        km.fit(X)
        row = {"k": k, "inertia": float(km.inertia_)}
        row.update(internal_scores(X, km.labels_))
        row.update(
            stability_ari(
                X, k, cfg["seed"], cfg["stability_repeats"],
                cfg["subsample_frac"], cfg["n_init"],
            )
        )
        rows.append(row)
    return pd.DataFrame(rows)


def compare_on_sample(X, cfg):
    # KEY: agglomerative is slow (compares all pairs), so it runs on a sample.
    # K-means runs on the SAME rows, so the comparison is fair.
    idx = sample_indices(len(X), cfg["sample_size"], cfg["seed"])
    Xs = X[idx]
    rows = []
    for k in range(cfg["k_min"], cfg["k_max"] + 1):
        agg = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xs)
        km = KMeans(n_clusters=k, n_init=cfg["n_init"], random_state=cfg["seed"])
        kml = km.fit_predict(Xs)
        a, b = internal_scores(Xs, agg), internal_scores(Xs, kml)
        rows.append(
            {
                "k": k,
                "agg_silhouette": a["silhouette"],
                "agg_db": a["davies_bouldin"],
                "km_silhouette": b["silhouette"],
                "km_db": b["davies_bouldin"],
                # KEY: do the two algorithms find the same groups?
                "ari_agg_vs_km": float(adjusted_rand_score(agg, kml)),
            }
        )
    return pd.DataFrame(rows)


def dbscan_grid(X, cfg):
    rows = []
    for eps in cfg["dbscan_eps"]:
        for ms in cfg["dbscan_min_samples"]:
            labels = DBSCAN(eps=eps, min_samples=ms).fit_predict(X)
            mask = labels != -1  # KEY: -1 means "noise", belongs to no crowd
            n_clusters = len(set(labels[mask]))
            score = None
            if n_clusters >= 2:
                score = float(silhouette_score(X[mask], labels[mask]))
            rows.append(
                {
                    "eps": eps, "min_samples": ms, "clusters": n_clusters,
                    # KEY: coverage matters. A great score on 40% of customers
                    # is not comparable with K-means scoring 100%.
                    "noise_pct": float((~mask).mean() * 100),
                    "silhouette_non_noise": score,
                }
            )
    return pd.DataFrame(rows)


def save_model(path, scaler, km, meta):
    # KEY: scaler + model are saved TOGETHER. A new customer must pass through
    # the exact same log+scale recipe before K-means sees them, like using
    # the same measuring cup that was used in the original recipe.
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"scaler": scaler, "kmeans": km, "meta": meta}, path)


def fit_final(X, k, seed, n_init):
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(X)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--k", type=int, default=None)
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    tag = make_tag(cfg["snapshot"], cfg["lookback_days"])
    rfm = pd.read_pickle(f"data/processed/rfm_{tag}.pkl")
    X, scaler = make_matrix(rfm, cfg["scaler"])
    REPORT_DIR.mkdir(exist_ok=True)

    sweep = kmeans_sweep(X, cfg)
    sweep.to_csv(REPORT_DIR / f"kmeans_sweep_{tag}.csv", index=False)
    print("K-MEANS SWEEP (full data)\n", sweep.round(3).to_string(index=False))

    cmp_df = compare_on_sample(X, cfg)
    cmp_df.to_csv(REPORT_DIR / f"agglo_vs_kmeans_{tag}.csv", index=False)
    print("\nAGGLOMERATIVE vs K-MEANS (same sample)\n", cmp_df.round(3).to_string(index=False))

    if cfg["dbscan_enabled"]:
        db = dbscan_grid(X, cfg)
        db.to_csv(REPORT_DIR / f"dbscan_{tag}.csv", index=False)
        print("\nDBSCAN\n", db.round(3).to_string(index=False))

    suggested = suggest_k(sweep)
    print(f"\nSuggested k (exploratory): {suggested}")

    if args.k:
        km = fit_final(X, args.k, cfg["seed"], cfg["n_init"])
        meta = {
            "features": FEATURES, "log1p": True, "scaler": cfg["scaler"],
            "k": args.k, "seed": cfg["seed"], "snapshot": cfg["snapshot"],
            "lookback_days": cfg["lookback_days"],
            "model_version": f"kmeans_k{args.k}_{tag}",
        }
        ARTIFACT_DIR.mkdir(exist_ok=True)
        save_model(ARTIFACT_DIR / f"model_{tag}.joblib", scaler, km, meta)
        with open(ARTIFACT_DIR / f"schema_{tag}.json", "w") as f:
            json.dump(meta, f, indent=2)
        labeled = rfm.assign(cluster_id=km.labels_)
        labeled.to_pickle(f"data/processed/rfm_labeled_{tag}.pkl")
        print(f"Saved final model k={args.k}; cluster sizes:")
        print(labeled["cluster_id"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()