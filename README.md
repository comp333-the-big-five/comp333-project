# COMP 333 Project: Used Car Price Prediction (Phase 1)

Regression task: predict the price of a used car, using three datasets taken from Kaggle
(Autotrader Ontario, Cars.com USA, Craigslist USA). Phase 1 is delivered as a PDF report. This repository contains the data pipeline and tests used to support those results.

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