#!/usr/bin/env python3
"""Train and score Part B2 using the Phase II cleaning outputs.

Run from the repository root: python phaseII/dt/dt_pipeline.py
Requires numpy, pandas, scikit-learn and pyarrow.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder

SCRIPT_DIR = Path(__file__).resolve().parent
PHASE = SCRIPT_DIR.parent if SCRIPT_DIR.name == "dt" else SCRIPT_DIR
B2_NAME = "B2. + data transformation (log price, vehicle age)"

NUM = ["year", "km"]
CAT = ["make", "fuel", "transmission", "condition", "drive", "type", "title_status", "cylinders", "source"]
X = CAT + NUM


def hgb():
    """Gradient boosting with native categorical support. Unseen or missing labels -> NaN (handled natively)."""
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                         encoded_missing_value=np.nan)
    pre = ColumnTransformer([("cat", enc, CAT)], remainder="passthrough")   # output: CAT columns, then NUM
    return make_pipeline(pre, HistGradientBoostingRegressor(random_state=0,
                                                            categorical_features=list(range(len(CAT)))))


def with_vehicle_age(rows):
    features = rows[X].drop(columns="year").copy()
    age = rows["listing_year"] - rows["year"]
    features["age"] = age.clip(lower=0)
    return features[CAT + ["age", "km"]]


SOURCES = ["craigslist", "toronto", "carscom"]


def score(test, name, pred_cad, n_train):
    """Scores predictions, in CAD, against the fixed test set (row order = test.parquet)."""
    y = test.price_cad.to_numpy()
    p = np.asarray(pred_cad, dtype=float)
    assert p.shape == y.shape and np.isfinite(p).all(), "one finite CAD prediction per test row"
    row = {"model": name, "train_rows": n_train,
           "MAE": mean_absolute_error(y, p), "MedAE": median_absolute_error(y, p),
           "RMSE": mean_squared_error(y, p) ** 0.5, "R2": r2_score(y, p)}
    for s in SOURCES:
        m = (test.source == s).to_numpy()
        row[f"MAE_{s}"] = mean_absolute_error(y[m], p[m])
    return row


def error_breakdown(test, baseline_predictions, transformed_predictions, groups):
    """Summarize absolute and signed errors by a supplied test-set grouping."""
    errors = pd.DataFrame({
        "B1 error": baseline_predictions - test.price_cad,
        "B2 error": transformed_predictions - test.price_cad,
    })
    errors["B1 absolute error"] = errors["B1 error"].abs()
    errors["B2 absolute error"] = errors["B2 error"].abs()

    summary = errors.groupby(groups, observed=True).agg(
        vehicles=("B1 error", "size"),
        b1_mae=("B1 absolute error", "mean"),
        b2_mae=("B2 absolute error", "mean"),
        b1_bias=("B1 error", "mean"),
        b2_bias=("B2 error", "mean"),
    )
    summary["mae_change"] = summary["b2_mae"] - summary["b1_mae"]
    return summary


def append_breakdown(lines, title, summary):
    lines.extend(["", f"## {title}", ""])
    for label, row in summary.iterrows():
        lines.append(
            f"- **{label}** ({int(row.vehicles):,} vehicles) — "
            f"B1 MAE CAD ${row.b1_mae:,.2f}, B2 MAE CAD ${row.b2_mae:,.2f}, "
            f"MAE change {row.mae_change:+,.2f} CAD. "
            f"Mean signed error moved from {row.b1_bias:+,.2f} to "
            f"{row.b2_bias:+,.2f} CAD."
        )


def write_summary(results, train, test, predictions):
    baseline_mae = results[0]["MAE"]
    lines = [
        "# Part B2 data transformation",
        "",
        f"Each run uses {results[0]['train_rows']:,} cleaned training rows and "
        f"the same {len(test):,} fixed test vehicles.",
        "",
        "- Vehicle age replaces model year with listing year minus model year, "
        "floored at zero.",
        "- The log-price runs train on `log1p(price_cad)` and use `expm1` to "
        "return predictions to CAD before scoring.",
        "- Every run uses Part A's training-fitted categorical encoder and gradient "
        "boosting settings. Unseen categories are handled as missing by the model.",
        "",
        "## Held-out scores",
        "",
    ]
    for row in results:
        delta = row["MAE"] - baseline_mae
        lines.append(
            f"- **{row['model']}** — MAE CAD ${row['MAE']:,.2f}, "
            f"MAE change from B1 {delta:+,.2f} CAD, "
            f"RMSE CAD ${row['RMSE']:,.2f}, R² {row['R2']:.4f}."
        )
    lines.extend([
        "",
        "A negative MAE change means lower error. B2 was defined before running "
        "the comparison. The individual runs describe its components on this fixed test set.",
        "",
    ])
    b1_predictions = predictions[results[0]["model"]]
    b2_predictions = predictions[B2_NAME]
    price_bands = pd.cut(
        test.price_cad,
        bins=[0, 10_000, 25_000, 50_000, np.inf],
        labels=["Under CAD $10k", "CAD $10k to under $25k",
                "CAD $25k to under $50k", "CAD $50k and up"],
        right=False,
    )
    append_breakdown(
        lines, "Errors by source",
        error_breakdown(test, b1_predictions, b2_predictions, test.source),
    )
    append_breakdown(
        lines, "Errors by listed price",
        error_breakdown(test, b1_predictions, b2_predictions, price_bands),
    )
    unseen_make = ~test.make.isin(train.make.dropna()) & test.make.notna()
    lines.extend([
        "",
        "Mean signed error is predicted price minus listed price. Negative values "
        "indicate underprediction on average.",
        "",
        "## Transformation checks",
        "",
        f"- Distinct makes in training data: {train.make.nunique():,}.",
        f"- Test rows with a make unseen during training: {unseen_make.sum():,}.",
        f"- Training rows with listing year before model year: "
        f"{(train.listing_year < train.year).sum():,}. These receive age zero.",
        f"- Cleaned price range in CAD: ${train.price_cad.min():,.2f} to "
        f"${train.price_cad.max():,.2f}.",
        "",
    ])
    (PHASE / "results" / "dt_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    data = PHASE / "dc_output"
    train = pd.read_parquet(data / "train_dc.parquet")
    test = pd.read_parquet(data / "test.parquet")
    if (len(train), len(test)) != (189_575, 47_614):
        raise ValueError("Use the full Phase II cleaned training set and fixed test set.")
    if not test.group_id.is_unique or not set(train.group_id).isdisjoint(test.group_id):
        raise ValueError("Expected distinct test vehicles with no overlap with training.")
    required = set(X) | {"listing_year", "price_cad"}
    for label, frame in (("cleaned training set", train), ("fixed test set", test)):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"The {label} is missing columns: {sorted(missing)}")

    if not np.isfinite(train.price_cad).all() or not (train.price_cad > 0).all():
        raise ValueError("Cleaned training prices must be finite and positive.")

    experiments = [
        ("B1. Cleaning only (rerun)", False, False),
        ("Log price only", False, True),
        ("Vehicle age only", True, False),
        (B2_NAME, True, True),
    ]
    results = []
    predictions_by_model = {}
    for name, use_age, use_log_price in experiments:
        train_features = with_vehicle_age(train) if use_age else train[X]
        test_features = with_vehicle_age(test) if use_age else test[X]
        target = np.log1p(train.price_cad) if use_log_price else train.price_cad
        predictions = hgb().fit(train_features, target).predict(test_features)
        if use_log_price:
            predictions = np.expm1(predictions)
        predictions_by_model[name] = predictions
        results.append(score(test, name, predictions, len(train)))
        print(f"{name}: MAE CAD ${results[-1]['MAE']:,.2f}", flush=True)

    result = results[-1]
    write_summary(results, train, test, predictions_by_model)
    path = PHASE / "results" / "scores.csv"
    scores = pd.read_csv(path)
    scores = pd.concat(
        [scores.loc[scores["model"].ne(B2_NAME)], pd.DataFrame([result])],
        ignore_index=True,
    )
    scores.to_csv(path, index=False)
    print(scores.tail(1).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
