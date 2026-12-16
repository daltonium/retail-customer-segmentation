# Retail Customer Segmentation

Unsupervised RFM clustering of the UCI Online Retail dataset (2010-2011).
Segments describe historical purchasing behavior only, not customer worth or causes.

## Pipeline
1. `python -m src.ingest` - load and fingerprint the raw Excel file
2. `python -m src.quality --snapshot 2011-12-01` - clean purchases, exclusion audit
3. `python -m src.rfm --snapshot 2011-12-01` - recency, frequency, monetary features
4. `python -m src.cluster --config configs/base.yaml --k 4` - benchmark and fit final K-means
5. `python -m src.interpret` - profiles, PCA plot, outliers (needs artifacts/mapping_<tag>.json)
6. `python -m src.assign --input examples/rfm.csv --output outputs/segments.csv`

## Setup (Windows PowerShell)
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
Place `Online Retail.xlsx` in `data/raw/` (see DATA.md).

## Assignment input
Columns: `customer_id, recency_days, frequency, monetary_gbp`.
Output: pseudonymous `customer_id, cluster_id, segment_name, centroid_distance, far_from_centroid, model_version`.
`centroid_distance` is not a calibrated confidence; `far_from_centroid` is an exploratory flag.

## Findings (k=4, snapshot 2011-12-01, 4,297 customers)
- Top Loyal Spenders: 14.4% of customers, 61.3% of gross spend.
- Silhouette is only about 0.34 and K-means vs Ward agree poorly at k=4, so segments are
  a useful partition of a continuous cloud, not natural blobs.
- Spend is gross purchase value; cancellations are excluded, not netted.

## Limitations
Single retailer, one year, gross spend, k chosen by multiple criteria, not proven optimal.
Model files are joblib: load trusted local files only.