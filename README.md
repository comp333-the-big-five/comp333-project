# COMP 333 Project: Used Car Price Prediction

**Topic.** Predict the asking price of a used car (in CAD) from three Kaggle datasets: Craigslist (USA), AutoTrader (Toronto, Ontario) and Cars.com (USA). It is a regression task scored by RMSE on one fixed test set of 47,614 vehicles. We compare our trained pipeline with direct price predictions from two LLMs.

## Team members
| **Name** | **Student ID**|
| :-- | :-- |
| Yasmeen Adi  | 40223656 |
| Wafa Shahid	 | 40177773 |
| Malcolm Laliberté | 26334792 |
| Tarek Barake	| 40214800 |
| Romain Corbel | 40257534 |
| Prakhar Dixit | 40327655 |

## LLMs used

The same two LLMs were used for every stage: **ChatGPT (GPT 6.2)** and **Claude (Sonnet 5.5)**. The exports of the modeling chats do not show the model version.

## Colab link

https://colab.research.google.com/drive/1EYgRwbjgUHHXLRfNgo9chGiNJKondm1H?usp=sharing

## Slides
https://docs.google.com/presentation/d/11ChwZCFkKTJyzj9KOTkJO-y8T0DeI-NFNrS8liDYZgc/edit?usp=sharing

### `prompts/`

Each stage folder has a `ChatGPT/` and a `Claude/` folder with that LLM's conversation, and a `notes.md`: what we asked, how we checked the answers, where the LLMs agreed and differed, what we changed and the measured effect.

| Stage | Folder |
|---|---|
| 0. Verification (dataset awareness, row completion) | `prompts/0_verification/` |
| 1. Data integration | `prompts/1_integration/` |
| 2a–2b. Data cleaning and transformation | `prompts/2_datapreparation_cleaning_transformation/` |
| 2c. Feature selection | `prompts/2c_feature_selection/` |
| 3. Modeling (and final testing) | `prompts/3_modeling_and_testing/` |
| 4. Testing: direct LLM prediction | `prompts/4_testing_direct_prediction/` (the 150-car sample and each LLM's predictions are in `samples/`) |

### `results/`

All three files are written by the final notebook.

| File | What it is |
|---|---|
| `improvement_table.csv` | Test metrics after each step, with the change from the previous step and from the baseline |
| `direct_llm_comparison.csv` | ChatGPT, Claude, our final model and the median price on the same 150 test cars |
| `direct_llm_comparison_by_source.csv` | The same comparison, RMSE by data source |

## Results

Test RMSE (CAD) on the fixed test set of 47,614 vehicles (`results/improvement_table.csv`):

| Step | Training rows | Test RMSE | Change vs previous | Change vs baseline |
|---|---|---|---|---|
| Median price (reference) | 375,218 | 17,948.52 | | |
| Baseline: raw training data | 375,218 | 2,505,207.10 | | |
| 2a. Data cleaning | 189,569 | 7,914.71 | −2,497,292.39 | −2,497,292.39 |
| 2b. Data transformation (log price, bias correction) | 189,569 | 8,017.97 | +103.26 | −2,497,189.13 |
| 2c. Feature selection (+ `model`) | 189,569 | 7,553.54 | −464.43 | −2,497,653.56 |
| 3–4. Final model: HGB, tuned, original price | 189,569 | **7,130.03** | −423.51 | −2,498,077.07 |

Direct LLM prediction on 150 test cars (`results/direct_llm_comparison.csv`):

| | RMSE | MAE | Source-weighted RMSE |
|---|---|---|---|
| ChatGPT | 7,624 | 5,311 | 7,086 |
| Claude | 8,016 | 5,663 | 8,354 |
| Our final model | 9,864 | 5,140 | 6,925 |
| Median price | 21,604 | 15,055 | 16,977 |

Both LLMs have a lower plain RMSE, mostly because of our large error on the 15 Cars.com cars. Our model has the lowest MAE and the lowest RMSE once each source is weighted to its share of the test set. See `prompts/4_testing_direct_prediction/notes.md`.

## Run the final pipeline

Open `notebooks/comp333_pipeline.ipynb` in Colab (or Jupyter from the repository root) and run all cells: about 3 minutes on a laptop, about 5 on Colab's free CPU. It reads `data/dc_output/` from a clone of the repository, or downloads it from GitHub, so nothing needs to be uploaded. The figures in this README were produced with scikit-learn 1.6.1 and pandas 2.2.3 (Colab's versions); newer scikit-learn versions give slightly different gradient boosting results.

The notebook has one section per stage (Stage 0 data discovery, Stage 1 integration, Stage 2 preparation with 2a–2c, Stage 3 modeling, Stage 4 testing), plus verification, the two-LLM comparison and the results. Each stage opens with what the LLMs recommended, how we checked it and what we decided, and the checks behind each decision run in the notebook. For the live demo, run section 2c (feature selection): it prints the new test RMSE and the change from 2b.

`python scripts/score_direct.py` rescores the direct LLM comparison from the files in `prompts/4_testing_direct_prediction/samples/` and writes the same two `results/` files as the notebook.

## Setup

### Get the data:

   ```
    pip install kagglehub
    python scripts/download_data.py
   ```

Downloads the datasets into `data/`.

Build the database:

   ```
    pip install pandas
    python scripts/load_db.py
   ```

Creates `db/cars.sqlite` with one table per dataset.

### Integrate the data:

   ```
    python scripts/integrate_data.py
   ```

Combines the three raw tables into one table, combined_cars, in `db/cars.sqlite`. The raw tables are not changed.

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

## Data cleaning and the fixed test set

Built from the **same files as the Phase 1 report** (dataset versions in `data/README.md`).

| File | What it is |
|---|---|
| `scripts/section_d_analysis.py` | Phase 1 Section 4 (Data Preparation) analysis: every figure in that section |
| `scripts/dc_pipeline.py` | Integration (`harmonize()`), the test split and data cleaning. Imports the Phase 1 functions from `section_d_analysis.py`, so keep both files together |
| `scripts/make_llm_samples.py`, `scripts/score_direct.py` | Build the 150-car sample for direct LLM prediction, and score it |

Rebuild `data/dc_output/` (the first command downloads the pinned versions into the kagglehub cache):

   ```
    pip install kagglehub pandas numpy scikit-learn pyarrow
    python -c "import kagglehub as k; [k.dataset_download(s) for s in ['austinreese/craigslist-carstrucks-data/versions/10', 'farhanhossein/used-vehicles-for-sale/versions/1', 'taeefnajib/used-car-price-prediction-dataset/versions/1']]"
    python scripts/dc_pipeline.py
   ```
