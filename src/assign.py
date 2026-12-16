import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.interpret import pseudonym
from src.rfm import FEATURES

ARTIFACT_DIR = Path("artifacts")
REQUIRED = ["customer_id", *FEATURES]


def load_artifacts(tag):
    bundle = joblib.load(ARTIFACT_DIR / f"model_{tag}.joblib")  # trusted local only
    with open(ARTIFACT_DIR / f"mapping_{tag}.json") as f:
        mapping = {int(k): v for k, v in json.load(f).items()}
    with open(ARTIFACT_DIR / f"metrics_{tag}.json") as f:
        p95 = {int(k): v for k, v in json.load(f)["centroid_distance_p95"].items()}
    return bundle, mapping, p95


def validate_input(df):
    # KEY: reject bad input BEFORE it reaches the model. log1p of a negative
    # number or NaN would silently produce garbage, which is the bent coin.
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if df.empty:
        raise ValueError("Input has no rows")
    num = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    bad = ~np.isfinite(num.to_numpy(dtype=float)).all(axis=1)
    if bad.any():
        raise ValueError(f"Non-numeric or non-finite values at CSV lines {list(df.index[bad][:5] + 2)}")
    if (num["recency_days"] < 0).any():
        raise ValueError("recency_days must be >= 0")
    if (num["frequency"] < 1).any():
        raise ValueError("frequency must be >= 1")
    if (num["monetary_gbp"] < 0).any():
        raise ValueError("monetary_gbp must be >= 0")
    ids = df["customer_id"].astype("string")
    if ids.isna().any() or (ids.str.strip() == "").any():
        raise ValueError("customer_id must not be empty")
    return df.assign(**{c: num[c] for c in FEATURES})


def assign_segments(df, bundle, mapping, p95):
    df = validate_input(df)
    # KEY: take features in the SAVED order, not the CSV's order. A shuffled
    # CSV can't silently feed monetary into the recency slot.
    feats = bundle["meta"]["features"]
    # KEY: same recipe as training: log1p, then the SAVED scaler (transform
    # only, never fit). The saved scaler is the original measuring cup.
    xs = bundle["scaler"].transform(np.log1p(df[feats].to_numpy(dtype=float)))
    # KEY: distance from each customer to all 4 flags; nearest flag wins.
    d = bundle["kmeans"].transform(xs)
    cid = d.argmin(axis=1)
    dist = d.min(axis=1)
    return pd.DataFrame(
        {
            # KEY: output carries a pseudonym, never the raw customer ID.
            "customer_id": df["customer_id"].astype(str).map(pseudonym).to_numpy(),
            "cluster_id": cid,
            "segment_name": [mapping[int(c)] for c in cid],
            "centroid_distance": dist.round(3),
            # KEY: exploratory flag only. Distance is NOT a calibrated confidence.
            "far_from_centroid": [bool(x > p95[int(c)]) for x, c in zip(dist, cid)],
            "model_version": bundle["meta"]["model_version"],
        }
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tag", default="2011-12-01")
    args = parser.parse_args()

    bundle, mapping, p95 = load_artifacts(args.tag)
    df = pd.read_csv(args.input, dtype={"customer_id": str})
    out = assign_segments(df, bundle, mapping, p95)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(out.to_string(index=False))
    print(f"\nWrote {len(out)} rows to {args.output}")


if __name__ == "__main__":
    main()