# Stage 2b: Data transformation

Figures from the final pipeline (`notebooks/comp333_pipeline.ipynb`, section 2b). All runs use the same default histogram gradient boosting (HGB) model, random seed 42, the 189,569 cleaned training rows in `train_dc.parquet` and the fixed test set of 47,614 vehicles.

## What the transformation does

- **Log price.** The model is trained on `log1p(price_cad)`, which compresses the long tail of expensive cars. Predictions are converted back to CAD with `expm1`.
- **Bias correction.** Converting back from the log scale underestimates prices on average, so predictions are multiplied by one factor `c` = 1.0529, fitted on 3-fold out-of-fold predictions of the training rows. The test set is never used to fit it.
- **Vehicle age** (listing year − model year) was tried in place of model year and made RMSE worse, so model year is kept. See `prompts/2_datapreparation_cleaning_transformation/notes.md`.

## Results on the test set

| Step | RMSE | Change vs previous | MAE | Median AE | R² |
|---|---|---|---|---|---|
| 2a. Data cleaning | 7,914.71 | | 5,025.26 | 3,112.89 | 0.798 |
| 2b. Data transformation | 8,017.97 | +103.26 | 4,919.58 | 2,882.32 | 0.792 |

The log target lowers MAE and median error but raises RMSE slightly. It improves cheap cars and underprices expensive ones, and RMSE weights those large errors more. The modeling stage re-tested the choice with tuned models, and the final model trains on the original price (test RMSE 7,130.03, see `results/improvement_table.csv`).

## Reproduce

Run `notebooks/comp333_pipeline.ipynb` (scikit-learn 1.6.1). It writes `results/improvement_table.csv`, which has every stage.
