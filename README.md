# COMP 333 Project: Used Car Price Prediction

Regression task: predict the price of a used car, using three datasets taken from Kaggle
(Autotrader Ontario, Cars.com USA, Craigslist USA). Phase 1 is delivered as a PDF report. This repository contains the data pipeline and tests used to support those results.

## Team members
| **Name** | **Student ID**|
| :-- | :-- |
| Yasmeen Adi  | 40223656 |
| Wafa Shahid	 | 40177773 |
| Malcolm Laliberté | 26334792 |
| Tarek Barake	| 40214800 |
| Romain Corbel | 40257534 |
| Prakhar Dixit | 40327655 |

## Colab link

https://colab.research.google.com/drive/1zY6uf8ir7SfEaRKibrvmJzzhbtWw8ceB#scrollTo=d87c9f4b

## LLMs used

1. Integration
* ChatGPT (GPT-6.2)
* Claude (Sonnet 5.5)

## Setup

### Get the data:

   ```
    pip install kagglehub
    python scripts\download_data.py
   ```

Downloads the datasets into data\
  
Build the database:

   ```
    pip install pandas
    python scripts\load_db.py
   ```

Creates db\cars.sqlite with one table per dataset.

### Integrate the data:

   ```
    python scripts/integrate_data.py
   ```

Combines the three raw tables into one table, combined_cars, in db/cars.sqlite. The raw tables are not changed.

### Explore the data:

Run SQL queries with `scripts/sql.py` (read-only by default):

   ```
    python scripts/sql.py --tables
    python scripts/sql.py "SELECT source, currency, COUNT(*) AS rows FROM combined_cars GROUP BY source, currency"
    python scripts/sql.py --limit 10 "SELECT * FROM combined_cars ORDER BY RANDOM() LIMIT 10"
   ```

Optional: export the combined table to a CSV file to open in a spreadsheet:

   ```
    sqlite3 -header -csv db/cars.sqlite "SELECT * FROM combined_cars" > combined_cars.csv
   ```

## Phase II (`phaseII/`)

Data cleaning and the fixed test set, built from the **same files as the Phase 1 report**:
Craigslist = Kaggle `austinreese/craigslist-carstrucks-data` **version 10** (426,880 rows, 26 columns);
USD to CAD at the Bank of Canada annual averages (1.2535 for 2021, 1.3497 for 2023).

| File | What it is |
|---|---|
| `section_d_analysis.py` | Phase 1 Section 4 (Data Preparation) analysis: every figure in that section |
| `dc_pipeline.py` | Phase 2 data cleaning. Imports the Phase 1 functions from `section_d_analysis.py`, so keep both files together |
| `dc_output/test.parquet` | Fixed test set: 47,614 vehicles, one row each. Never clean it or re-split it |
| `dc_output/train_raw.parquet` | 375,218 uncleaned training rows (baseline) |
| `dc_output/train_dc.parquet` | 189,575 cleaned training rows |
| `dc_output/dc_log.csv`, `dc_summary.md` | Rows removed per cleaning step, and why |
| `partA_baseline.ipynb` | Part A (Colab): checks the split, `score()` function, baseline and cleaned scores |

Rebuild the cleaning outputs (the first command downloads the pinned versions into the kagglehub cache):

   ```
    pip install kagglehub pandas numpy scikit-learn pyarrow
    python -c "import kagglehub as k; [k.dataset_download(s) for s in ['austinreese/craigslist-carstrucks-data/versions/10', 'farhanhossein/used-vehicles-for-sale/versions/1', 'taeefnajib/used-car-price-prediction-dataset/versions/1']]"
    python phaseII/dc_pipeline.py
   ```
