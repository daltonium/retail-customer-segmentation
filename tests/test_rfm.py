import numpy as np
import pandas as pd
import pytest

from src.rfm import FEATURES, build_rfm, make_matrix, validate_rfm

SNAP = "2011-12-01"


def toy_clean():
    return pd.DataFrame(
        {
            "InvoiceNo": ["1", "1", "2", "3"],
            "Quantity": [2, 1, 1, 3],
            "UnitPrice": [3.0, 4.0, 10.0, 2.0],
            "InvoiceDate": pd.to_datetime(
                [
                    "2011-11-20 00:00",
                    "2011-11-20 00:00",
                    "2011-11-25 00:00",
                    "2011-11-30 12:00",
                ],
                format="%Y-%m-%d %H:%M",
            ),
            "CustomerID": ["A", "A", "A", "B"],
        }
    )


def test_known_rfm_values():
    r = build_rfm(toy_clean(), SNAP).set_index("customer_id")
    assert r.loc["A", "recency_days"] == 6
    assert r.loc["A", "frequency"] == 2  # 3 rows but only 2 invoices
    assert r.loc["A", "monetary_gbp"] == 20.0
    assert r.loc["A", "aov_gbp"] == 10.0
    assert r.loc["B", "recency_days"] == 0
    assert r.loc["B", "frequency"] == 1
    assert r.loc["B", "monetary_gbp"] == 6.0


def test_one_row_per_customer_and_valid():
    r = build_rfm(toy_clean(), SNAP)
    assert len(r) == 2
    validate_rfm(r)


def test_validate_catches_bad_data():
    r = build_rfm(toy_clean(), SNAP)
    r.loc[0, "monetary_gbp"] = np.nan
    with pytest.raises(AssertionError):
        validate_rfm(r)


def test_matrix_shape_and_order():
    r = build_rfm(toy_clean(), SNAP)
    x, _ = make_matrix(r, "standard")
    assert x.shape == (2, len(FEATURES))
    assert FEATURES == ["recency_days", "frequency", "monetary_gbp"]