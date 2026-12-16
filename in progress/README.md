# In progress (not part of the final submission)

Earlier notebooks, stage experiments and superseded results, kept for the record. The final pipeline is `notebooks/comp333_pipeline.ipynb`, and its results are in `results/`. Figures in these files can differ from the final ones: they were run with other random seeds, settings or an older version of the cleaned data.

| Path | What it is |
|---|---|
| `notebooks/COMP_333_final_v8.ipynb` | Full record of the modeling experiments: every tuning run, extra features and rejected option. The final notebook keeps only the chosen settings |
| `notebooks/partA_baseline.ipynb` | Phase II Part A: test split checks, scoring function, baseline and cleaning scores (189,575 cleaned rows, before the stage 1 fixes) |
| `notebooks/phaseII_transformation.ipynb` | Phase II Part B2: log price and vehicle age experiment (189,575 cleaned rows) |
| `notebooks/UsedCarPricePrediction_Final.ipynb` | Draft of a final notebook, never run |
| `scripts/fs_pipeline.py` | Stage 2c feature-subset comparison (5-fold cross-validation on `train_dc` only). Run from the repository root: `python "in progress/scripts/fs_pipeline.py"` |
| `scripts/dt_pipeline.py` | Stage 2b transformation script. Written for the old `phaseII/` layout, so its paths no longer resolve |
| `scripts/find_fds.py` | Phase 1: functional dependencies in the raw tables (needs `db/cars.sqlite` from `scripts/load_db.py`) |
| `results/dt_summary.md` | Stage 2b summary |
| `results/scores_before_fix.csv` | Stage scores before the stage 1 integration fixes |
