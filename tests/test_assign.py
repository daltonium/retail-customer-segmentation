import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.assign import assign_segments, validate_input
from src.rfm import FEATURES


def make_world():
    rng = np.random.default_rng(0)
    a = np.column_stack([rng.uniform(1, 15, 60), rng.integers(8, 15, 60), rng.uniform(2500, 4000, 60)])
    b = np.column_stack([rng.uniform(150, 250, 60), np.ones(60), rng.uniform(100, 400, 60)])
    df = pd.DataFrame(np.vstack([a, b]), columns=FEATURES)
    df.insert(0, "customer_id", [f"c{i}" for i in range(len(df))])
    x = np.log1p(df[FEATURES].to_numpy())
    scaler = StandardScaler().fit(x)
    km = KMeans(n_clusters=2, n_init=10, random_state=42).fit(scaler.transform(x))
    bundle = {"scaler": scaler, "kmeans": km, "meta": {"features": FEATURES, "model_version": "test_v1"}}
    return df, bundle, {0: "seg_a", 1: "seg_b"}, {0: 1.0, 1: 1.0}


def test_reload_parity_with_training_labels():
    df, bundle, mapping, p95 = make_world()
    out = assign_segments(df, bundle, mapping, p95)
    assert (out["cluster_id"].to_numpy() == bundle["kmeans"].labels_).all()


def test_unseen_customer_and_pseudonym_and_columns():
    df, bundle, mapping, p95 = make_world()
    new = pd.DataFrame({"customer_id": ["zzz"], "recency_days": [5], "frequency": [10], "monetary_gbp": [3000.0]})
    out = assign_segments(new, bundle, mapping, p95)
    assert out.loc[0, "customer_id"] != "zzz"
    assert list(out.columns) == ["customer_id", "cluster_id", "segment_name", "centroid_distance", "far_from_centroid", "model_version"]
    assert out.loc[0, "model_version"] == "test_v1"


def test_column_order_does_not_matter():
    df, bundle, mapping, p95 = make_world()
    shuffled = df[["monetary_gbp", "customer_id", "frequency", "recency_days"]]
    out = assign_segments(shuffled, bundle, mapping, p95)
    assert (out["cluster_id"].to_numpy() == bundle["kmeans"].labels_).all()


@pytest.mark.parametrize(
    "col,val",
    [("recency_days", -1), ("frequency", 0), ("monetary_gbp", -5), ("monetary_gbp", np.nan), ("frequency", np.inf)],
)
def test_invalid_values_rejected(col, val):
    df = pd.DataFrame({"customer_id": ["a"], "recency_days": [5], "frequency": [2], "monetary_gbp": [100.0]})
    df[col] = val
    with pytest.raises(ValueError):
        validate_input(df)


def test_missing_column_rejected():
    with pytest.raises(ValueError):
        validate_input(pd.DataFrame({"customer_id": ["a"], "recency_days": [1]}))