import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW_CACHE = Path("data/processed/online_retail_raw.pkl")
REPORT_DIR = Path("reports")
DEFAULT_SNAPSHOT = "2011-12-01"

# KEY: the order of this list is the order of the "waterfall".
# Each row gets the FIRST reason it matches, so counts never double-count.
# Analogy: airport security lanes, where you're stopped at the first check you fail.
REASONS = [
    "outside_lookback",
    "on_or_after_snapshot",
    "missing_customer_id",
    "cancellation",
    "nonpositive_quantity",
    "nonpositive_price",
]


def assign_reasons(df, snapshot, lookback_days=None):
    snapshot = pd.Timestamp(snapshot)
    conditions = {
        "outside_lookback": (
            df["InvoiceDate"] < snapshot - pd.Timedelta(days=lookback_days)
            if lookback_days
            else pd.Series(False, index=df.index)
        ),
        # KEY: ">=" means a purchase made AT the snapshot moment is excluded.
        # This stops "future" data leaking into features. It's like a exam
        # paper being sealed at the bell, with no writing after it rings.
        "on_or_after_snapshot": df["InvoiceDate"] >= snapshot,
        "missing_customer_id": df["CustomerID"].isna(),
        # KEY: invoices starting with "C" are cancellations (returns).
        # They aren't purchases, so they would pollute spend and frequency.
        "cancellation": df["InvoiceNo"].str.startswith("C"),
        "nonpositive_quantity": df["Quantity"] <= 0,
        "nonpositive_price": df["UnitPrice"] <= 0,
    }
    # KEY: np.select picks the first True condition per row. This one line
    # implements the whole waterfall. Rows matching nothing get "kept".
    return pd.Series(
        np.select(
            [conditions[r] for r in REASONS],
            REASONS,
            default="kept",
        ),
        index=df.index,
    )


def audit_returns(df, snapshot):
    # KEY: returns are measured separately, not silently thrown away.
    # You report what you excluded, as a shop would keep a returns register.
    before = df[df["InvoiceDate"] < pd.Timestamp(snapshot)]
    canc = before[before["InvoiceNo"].str.startswith("C")]
    return {
        "cancellation_lines": int(len(canc)),
        "cancellation_value_gbp": round(
            float((canc["Quantity"] * canc["UnitPrice"]).sum()), 2
        ),
    }


def audit_duplicates(clean):
    # KEY: exact duplicate lines can be real (two identical scans at a till),
    # so we MEASURE their impact instead of deleting them blindly.
    dup_mask = clean.duplicated(keep="first")
    value = clean["Quantity"] * clean["UnitPrice"]
    return {
        "duplicate_lines": int(dup_mask.sum()),
        "duplicate_value_gbp": round(float(value[dup_mask].sum()), 2),
        "duplicate_share_of_spend_pct": round(
            float(value[dup_mask].sum() / value.sum() * 100), 3
        ),
    }


def validate_clean(clean, snapshot):
    # KEY: asserts are tripwires. If cleaning is ever wrong, the program
    # stops loudly instead of producing quietly wrong clusters later.
    assert clean["InvoiceDate"].max() < pd.Timestamp(snapshot), "future data!"
    assert clean["CustomerID"].notna().all(), "missing customer ids"
    assert (clean["Quantity"] > 0).all(), "bad quantity"
    assert (clean["UnitPrice"] > 0).all(), "bad price"
    assert not clean["InvoiceNo"].str.startswith("C").any(), "cancellation left"


def build_clean(df, snapshot, lookback_days=None):
    reasons = assign_reasons(df, snapshot, lookback_days)
    clean = df[reasons == "kept"].copy()
    validate_clean(clean, snapshot)
    counts = reasons.value_counts()
    table = pd.DataFrame(
        {"reason": REASONS + ["kept"]}
    )
    table["rows"] = table["reason"].map(counts).fillna(0).astype(int)
    table["pct_of_raw"] = (table["rows"] / len(df) * 100).round(2)
    return clean, table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", default=DEFAULT_SNAPSHOT)
    parser.add_argument("--lookback-days", type=int, default=None)
    args = parser.parse_args()

    df = pd.read_pickle(RAW_CACHE)
    clean, table = build_clean(df, args.snapshot, args.lookback_days)

    tag = args.snapshot + (f"_lb{args.lookback_days}" if args.lookback_days else "")
    clean_path = Path(f"data/processed/clean_purchases_{tag}.pkl")
    REPORT_DIR.mkdir(exist_ok=True)

    audit = {
        "snapshot": args.snapshot,
        "lookback_days": args.lookback_days,
        "raw_rows": int(len(df)),
        "clean_rows": int(len(clean)),
        # KEY: customers = unique IDs, invoices = unique InvoiceNo.
        # Later, frequency = invoices (visits), not rows (items in the basket).
        "eligible_customers": int(clean["CustomerID"].nunique()),
        "distinct_invoices": int(clean["InvoiceNo"].nunique()),
        "first_purchase": str(clean["InvoiceDate"].min()),
        "last_purchase": str(clean["InvoiceDate"].max()),
        "returns": audit_returns(df, args.snapshot),
        "duplicates": audit_duplicates(clean),
        "raw_exact_duplicate_lines": int(df.duplicated().sum()),
        "missing_description_rows": int(df["Description"].isna().sum()),
    }

    clean.to_pickle(clean_path)
    table.to_csv(REPORT_DIR / f"exclusions_{tag}.csv", index=False)
    with open(REPORT_DIR / f"cleaning_audit_{tag}.json", "w") as f:
        json.dump(audit, f, indent=2)

    print(table.to_string(index=False))
    print(json.dumps(audit, indent=2))
    print("Saved", clean_path)


if __name__ == "__main__":
    main()