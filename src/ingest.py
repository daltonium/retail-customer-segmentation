import hashlib
from pathlib import Path

import pandas as pd

RAW_PATH = Path("data/raw/Online Retail.xlsx")
CACHE_PATH = Path("data/processed/online_retail_raw.pkl")


def sha256_of_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw(path=RAW_PATH):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_excel(
        path,
        engine="openpyxl",
        dtype={"InvoiceNo": str, "StockCode": str, "CustomerID": str},
    )
    df["CustomerID"] = (
        df["CustomerID"].astype("string").str.replace(r"\.0$", "", regex=True)
    )
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


def main():
    print("Hashing file...")
    print("SHA256:", sha256_of_file(RAW_PATH))
    print("Loading Excel (takes ~30-60s)...")
    df = load_raw()
    print("Shape:", df.shape)
    print(df.dtypes)
    print("Missing values:\n", df.isna().sum())
    print("Date range:", df["InvoiceDate"].min(), "->", df["InvoiceDate"].max())
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(CACHE_PATH)
    print("Cached to", CACHE_PATH)


if __name__ == "__main__":
    main()