# COMP 333 Project: Used Car Price Prediction (Phase 1)

Regression task: predict the price of a used car, using three datasets taken from Kaggle
(Autotrader Ontario, Cars.com USA, Craigslist USA). Phase 1 is delivered as a PDF report. This repository contains the data pipeline and tests used to support those results.

## Open the project

Go to the project folder:

   ```
    git clone <repo URL>
    cd <repo folder name>
    code .
   ```

Get the data:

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