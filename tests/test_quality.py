import pandas as pd

from src.quality import assign_reasons, build_clean

SNAP = "2011-12-01"


def toy():
    return pd.DataFrame(
        {
            "InvoiceNo": ["1", "2", "C3", "4", "5", "6", "7"],
            "StockCode": ["a"] * 7,
            "Description": ["x"] * 7,
            "Quantity": [2, 1, -1, 0, 1, 1, 1],
            "InvoiceDate": pd.to_datetime(
                [
                    "2011-01-01",
                    "2011-01-02",
                    "2011-01-03",
                    "2011-01-04",
                    "2011-01-05",
                    "2011-12-01",  # exactly at snapshot -> excluded
                    "2011-02-01",
                ]
            ),
            "UnitPrice": [1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0],
            "CustomerID": ["10", None, "10", "10", "10", "10", "11"],
            "Country": ["UK"] * 7,
        }
    )


def test_each_reason_assigned():
    r = assign_reasons(toy(), SNAP).tolist()
    assert r == [
        "kept",
        "missing_customer_id",
        "cancellation",
        "nonpositive_quantity",
        "nonpositive_price",
        "on_or_after_snapshot",
        "kept",
    ]


def test_build_clean_counts_and_no_future():
    clean, table = build_clean(toy(), SNAP)
    assert len(clean) == 2
    assert table["rows"].sum() == 7
    assert clean["InvoiceDate"].max() < pd.Timestamp(SNAP)