from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder

DATA = Path(__file__).resolve().parent.parent / "data" / "dc_output"

NUM = ["year", "km"]
CAT = ["make", "fuel", "transmission", "condition", "drive", "type", "title_status", "cylinders", "source"]
X = CAT + NUM


def hgb():
    """Shared model from the notebook. Unseen or missing labels -> NaN, handled natively."""
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                         encoded_missing_value=np.nan)
    pre = ColumnTransformer([("cat", enc, CAT)], remainder="passthrough")   # output: CAT columns, then NUM
    return make_pipeline(pre, HistGradientBoostingRegressor(random_state=0,
                                                            categorical_features=list(range(len(CAT)))))


# Combine make and model so models from different makes stay apart
def make_model_key(rows):
    return (rows["make"].fillna("unknown").astype(str)
            + "::" + rows["model"].fillna("unknown").astype(str))


# Learn the 254 most frequent categories from training rows only
def fit_top_models(rows):
    return set(make_model_key(rows).value_counts().head(254).index)


# Build the model inputs; rare or unseen models become "other"
def fs_inputs(rows, features, top_models=None):
    data = rows[features].copy()
    if "model" in features:
        key = make_model_key(rows)
        data["model"] = key.where(key.isin(top_models), "other")
    return data


# Reuse hgb() with the categorical columns of each subset
def hgb_fs(features):
    cats = [f for f in features if f in CAT or f == "model"]
    pipeline = hgb()
    pre = pipeline.steps[0][1]
    estimator = pipeline.steps[-1][1]
    enc = pre.transformers[0][1]                      # same OrdinalEncoder settings
    pre.set_params(transformers=[("cat", enc, cats)])
    estimator.set_params(categorical_features=list(range(len(cats))))  # categoricals come first
    return pipeline


def main():
    train_dc = pd.read_parquet(DATA / "train_dc.parquet")
    test = pd.read_parquet(DATA / "test.parquet")
    assert (len(train_dc), len(test)) == (189_569, 47_614), "not the agreed dc_output files"
    assert train_dc.group_id.is_unique, "train_dc must hold one row per vehicle"
    assert not set(test.group_id) & set(train_dc.group_id), "leak: a vehicle is in both train and test"

    # Attribute subset selection: additions and removals
    feature_sets = {
        "Baseline (11 features)": X.copy(),
        "+ model": X + ["model"],
        "+ model - cylinders": [f for f in X if f != "cylinders"] + ["model"],
        "+ listing_year": X + ["listing_year"],
        "+ km_imputed": X + ["km_imputed"],
        "- condition": [f for f in X if f != "condition"],
        "- transmission": [f for f in X if f != "transmission"],
        "- title_status": [f for f in X if f != "title_status"],
    }

    # Identifiers and the target must never be predictors
    for features in feature_sets.values():
        assert "group_id" not in features
        assert "price_cad" not in features

    # Same folds and target transformation as in 2b
    fs_folds = list(KFold(n_splits=5, shuffle=True, random_state=0).split(train_dc))
    fs_y = train_dc.price_cad.to_numpy()

    def evaluate_subset(features):
        fs_oof = np.full(len(train_dc), np.nan)
        for fit_idx, hold_idx in fs_folds:
            fit_rows = train_dc.iloc[fit_idx]
            hold_rows = train_dc.iloc[hold_idx]
            # Learn the top 254 models from this fold's training rows only
            top = fit_top_models(fit_rows) if "model" in features else None
            model = hgb_fs(features)
            model.fit(fs_inputs(fit_rows, features, top), np.log1p(fit_rows.price_cad))
            fs_oof[hold_idx] = np.expm1(model.predict(fs_inputs(hold_rows, features, top)))
        assert np.isfinite(fs_oof).all()

        # One correction factor per subset, exactly as in 2b
        fs_c = (fs_y * fs_oof).sum() / (fs_oof ** 2).sum()
        rmse_raw = np.sqrt(np.mean((fs_oof - fs_y) ** 2))
        rmse_corrected = np.sqrt(np.mean((fs_c * fs_oof - fs_y) ** 2))
        return fs_c, rmse_raw, rmse_corrected

    # Compare feature subsets using train_dc only
    fs_records = []
    for name, features in feature_sets.items():
        fs_c, rmse_raw, rmse_corrected = evaluate_subset(features)
        fs_records.append({"feature_set": name, "n_features": len(features), "c": fs_c,
                           "RMSE_uncorrected": rmse_raw, "RMSE_corrected": rmse_corrected})
        print(f"{name}: {rmse_corrected:,.2f} CAD", flush=True)

    fs_cv = pd.DataFrame(fs_records).set_index("feature_set")
    fs_cv["RMSE change vs baseline"] = (fs_cv["RMSE_corrected"]
                                        - fs_cv.loc["Baseline (11 features)", "RMSE_corrected"])
    print()
    print(fs_cv.sort_values("RMSE_corrected").round(2).to_string())

    # Select the winner using corrected OOF RMSE only
    fs_winner = fs_cv["RMSE_corrected"].idxmin()
    fs_features = feature_sets[fs_winner]
    fs_best_c = fs_cv.loc[fs_winner, "c"]

    # Relearn the top 254 models on all training rows, if needed, and fit on all of train_dc
    fs_top = fit_top_models(train_dc) if "model" in fs_features else None
    fs_model = hgb_fs(fs_features).fit(fs_inputs(train_dc, fs_features, fs_top),
                                       np.log1p(train_dc.price_cad))
    print()
    print("Selected subset:", fs_winner)
    print("Selected features:", fs_features)
    print(f"Correction factor: {fs_best_c:.4f}")

    # Evaluate the selected subset once on the fixed test set
    fs_pred = fs_best_c * np.expm1(fs_model.predict(fs_inputs(test, fs_features, fs_top)))
    test_rmse = mean_squared_error(test.price_cad, fs_pred) ** 0.5
    print(f"2c test RMSE: {test_rmse:,.2f} CAD")


if __name__ == "__main__":
    main()
