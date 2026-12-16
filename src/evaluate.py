import itertools

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score


def internal_scores(X, labels):
    # KEY: silhouette = higher is better, Davies-Bouldin = lower is better.
    # Two different "judges", and we trust a k only when they roughly agree.
    sizes = np.bincount(labels)
    return {
        "silhouette": float(silhouette_score(X, labels)),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        # KEY: smallest group's share. A tiny group (<5%) is often just outliers.
        "min_cluster_pct": float(sizes.min() / len(labels) * 100),
    }


def stability_ari(X, k, seed, repeats, frac, n_init):
    # KEY: refit K-means on random 80% slices, then label ALL customers each time.
    # If the groupings keep agreeing (ARI near 1), the clusters are real
    # structure. If they change, they're an accident of which rows we sampled.
    # Analogy: asking 10 different juries to sort the same people.
    rng = np.random.default_rng(seed)
    n = len(X)
    m = int(n * frac)
    all_labels = []
    for r in range(repeats):
        idx = rng.choice(n, size=m, replace=False)
        km = KMeans(n_clusters=k, n_init=n_init, random_state=seed + r + 1)
        km.fit(X[idx])
        all_labels.append(km.predict(X))
    # KEY: ARI ignores label numbers (cluster "0" in one run may be "2" in
    # another). It only checks who is grouped with whom.
    aris = [adjusted_rand_score(a, b) for a, b in itertools.combinations(all_labels, 2)]
    return {"ari_mean": float(np.mean(aris)), "ari_min": float(np.min(aris))}


def suggest_k(df):
    # KEY: exploratory rule, NOT proof. Keep k with no tiny group and good
    # stability, then take the best silhouette. A human makes the final call.
    ok = df[(df["min_cluster_pct"] >= 5) & (df["ari_mean"] >= 0.8)]
    if ok.empty:
        return int(df.loc[df["ari_mean"].idxmax(), "k"])
    return int(ok.loc[ok["silhouette"].idxmax(), "k"])