# Data

## Raw data (not in the repository, about 1.5 GB)

| Source | Kaggle dataset | Version used | Raw rows |
|---|---|---|---|
| Craigslist (USA) | [austinreese/craigslist-carstrucks-data](https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data) | 10 | 426,880 |
| AutoTrader (Toronto, Ontario) | [farhanhossein/used-vehicles-for-sale](https://www.kaggle.com/datasets/farhanhossein/used-vehicles-for-sale) | 1 | 24,198 |
| Cars.com (USA) | [taeefnajib/used-car-price-prediction-dataset](https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset) | 1 | 4,009 |

`python scripts/download_data.py` downloads them into `data/` and checks them against `checksums.sha256` at the repository root. USD prices are converted to CAD at the Bank of Canada annual averages (1.2535 for 2021, 1.3497 for 2023).

## Prepared data (`dc_output/`, in the repository)

Written by `scripts/dc_pipeline.py`. This is what the final notebook reads.

| File | What it is |
|---|---|
| `test.parquet` | Fixed test set: 47,614 vehicles, one row each, split before any cleaning. Never cleaned or re-split |
| `train_raw.parquet` | 375,218 training rows with minimal processing (the baseline's training data) |
| `train_dc.parquet` | 189,569 cleaned training rows |
| `dc_log.csv`, `dc_summary.md` | Rows left after each cleaning step, per source, and why each step was taken |
| `sample/` | The three files at 10,000 rows each, for quick tests |
