# Phase II Part B2 — Data transformation

This experiment evaluates how a log-transformed price target and vehicle age affect used-car price prediction after Phase I cleaning rules have been applied.

## Data and evaluation

All runs train on the 189,575 listings in `dc_output/train_dc.parquet` and evaluate on the same 47,614 vehicles in `dc_output/test.parquet`. They use the same histogram gradient boosting settings and fit their categorical encoder on the training data. The encoder assigns numeric codes to vehicle makes and other categorical predictors. The model handles those codes as categories.

## Transformations

- **Log price.** Train the model on `log1p(price_cad)` to compress the range of training prices. Apply `expm1` to convert predictions back to CAD before calculating error.
- **Vehicle age.** Replace model year with listing year minus model year. Floor negative values at zero for vehicles listed ahead of their model year.

## Experiment results

- **B1 — Cleaning only.** The repository records an MAE of CAD $5,089.70, an RMSE of CAD $8,003.96, and an R² of 0.793. The pipeline reruns B1 alongside the other experiments to calculate comparable changes in MAE.
- **Log price only.** Uses model year and trains on the log-price target. Results pending a pipeline run.
- **Vehicle age only.** Uses vehicle age and trains on price in CAD. Results pending a pipeline run.
- **B2 — Log price and vehicle age.** Applies both transformations. Results pending a pipeline run.

A negative change in MAE relative to B1 indicates lower average absolute error. The source and price-range breakdowns show whether the direction of change is consistent across groups. Mean signed error is predicted price minus listed price. Negative values indicate underprediction on average.

## Reproduce the results

From the repository root, run:

```bash
python phaseII/dt/dt_pipeline.py
```

The pipeline writes the measured results to `phaseII/results/dt_summary.md` and adds or updates the B2 row in `phaseII/results/scores.csv`.
