import pandas as pd
from pathlib import Path

SRC = "source"   # name of the column that says craigslist / toronto / carscom
OUT = Path("prompts/4_testing_direct_prediction/samples")
OUT.mkdir(parents=True, exist_ok=True)

train = pd.read_parquet("data/dc_output/train_dc.parquet")
test = pd.read_parquet("data/dc_output/test.parquet").reset_index(drop=True)
print(list(test.columns))
print(test[SRC].value_counts())

# 3,000 training rows, with price
train.sample(3000, random_state=333).drop(columns=["group_id"], errors="ignore") \
     .to_csv(OUT / "train_sample.csv", index=False)

# 150 test rows, spread across the three sources
want = {"craigslist": 100, "toronto": 35, "carscom": 15}
test["row_id"] = test.index   # position in the test set, so we can match our model's predictions
pick = pd.concat([test[test[SRC] == s].sample(n, random_state=333) for s, n in want.items()])
pick = pick.sample(frac=1, random_state=333).sort_values("row_id")

pick.drop(columns=["price_cad", "group_id"], errors="ignore").to_csv(OUT / "test_sample.csv", index=False)
pick[["row_id", "price_cad"]].to_csv(OUT / "test_answers.csv", index=False)
print("done:", len(pick), "test rows")