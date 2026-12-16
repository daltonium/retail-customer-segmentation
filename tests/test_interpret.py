import pandas as pd

from src.interpret import profile_table, pseudonym


def test_pseudonym_stable_and_hidden():
    assert pseudonym("12346") == pseudonym("12346")
    assert pseudonym("12346") != "12346"
    assert len(pseudonym("12346")) == 8


def test_profile_medians_and_shares():
    df = pd.DataFrame(
        {
            "customer_id": ["a", "b", "c", "d"],
            "cluster_id": [0, 0, 1, 1],
            "recency_days": [10, 30, 100, 200],
            "frequency": [5, 7, 1, 1],
            "monetary_gbp": [100.0, 300.0, 50.0, 50.0],
            "aov_gbp": [20.0, 40.0, 50.0, 50.0],
        }
    )
    p = profile_table(df)
    assert p.loc[0, "median_recency_days"] == 20
    assert p.loc[1, "median_monetary_gbp"] == 50
    assert p["pct_customers"].sum() == 100
    assert round(p["pct_spend"].sum()) == 100