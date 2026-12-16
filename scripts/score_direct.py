import pandas as pd, numpy as np
from pathlib import Path

S = Path("prompts/4_testing_direct_prediction/samples")
df = pd.read_csv(S / "test_answers.csv").merge(
    pd.read_csv(S / "test_sample.csv")[["row_id", "source"]], on="row_id")
train = pd.read_csv(S / "train_sample.csv")

# our_predictions.csv holds the final model's test predictions, written by notebooks/comp333_pipeline.ipynb
files = {"ChatGPT": "chatgpt_predictions.csv",
         "Claude": "claude_predictions.csv",
         "Our pipeline (final model)": "our_predictions.csv"}
for name, f in files.items():
    p = pd.read_csv(S / f)
    p = p[p.row_id.isin(df.row_id)].rename(columns={"predicted_price_cad": name})
    assert len(p) == 150 and p.row_id.is_unique, f"{name}: wrong rows"
    df = df.merge(p[["row_id", name]], on="row_id")
df["Median price"] = train["price_cad"].median()

# Re-weight each source to its share of the full test set (the sample over-represents Toronto and Cars.com)
share = pd.read_parquet("data/dc_output/test.parquet")["source"].value_counts(normalize=True)
w = df["source"].map(share / df["source"].value_counts(normalize=True))

cols = ["ChatGPT", "Claude", "Our pipeline (final model)", "Median price"]
rows = []
for c in cols:
    e = df[c] - df["price_cad"]
    rows.append({"who": c, "RMSE": np.sqrt((e ** 2).mean()),
                 "MAE": e.abs().mean(), "mean signed error": e.mean(),
                 "source-weighted RMSE": np.sqrt(np.average(e ** 2, weights=w))})
res = pd.DataFrame(rows).round(0)
print(res.to_string(index=False))

print("\nRMSE by source")
by = {s: {c: np.sqrt(((g[c] - g["price_cad"]) ** 2).mean()) for c in cols}
      for s, g in df.groupby("source")}
by = pd.DataFrame(by)[["craigslist", "toronto", "carscom"]].round(0).rename_axis("who")
print(by)

# Same files as notebooks/comp333_pipeline.ipynb writes
Path("results").mkdir(exist_ok=True)
res.to_csv("results/direct_llm_comparison.csv", index=False)
by.to_csv("results/direct_llm_comparison_by_source.csv")