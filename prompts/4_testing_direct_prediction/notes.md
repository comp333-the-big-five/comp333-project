# Direct LLM prediction

Chats were temporary, so there are no share links. The full conversations are in the PDFs.

ChatGPT (model: GPT 6.2)
Claude (model: Sonnet 5.5)

## What we asked

We gave each LLM two files from samples/: train_sample.csv (3,000 cleaned training cars with price_cad) and test_sample.csv (150 test cars with the price removed). We asked for a predicted price_cad for every row, a one-line description of its method, and a CSV with row_id and predicted_price_cad. The prompt was identical for both. The test rows were drawn from our held-out test set (100 Craigslist, 35 Toronto, 15 Cars.com, seed 333). The real prices were kept in test_answers.csv and never shared.

## How they answered

ChatGPT said it combined CatBoost and ridge regression models with three-fold cross-validation and rounded to the nearest dollar. That is its own description and we could not see what it ran. Claude had no code access in its chat and estimated each price by hand from comparable training cars, and it ignored an implausible odometer value (1,110,506 km on a 2012 Fit). Both returned exactly 150 rows.

## Results

Scored on the same 150 rows by the final notebook (`notebooks/comp333_pipeline.ipynb`, section 4) and by `scripts/score_direct.py`, which write the same `results/direct_llm_comparison.csv` and `results/direct_llm_comparison_by_source.csv`. Our pipeline here is the final model (tuned HGB, original price; test RMSE 7,130.03 on all 47,614 test cars).

| | RMSE | MAE | Source-weighted RMSE |
|---|---|---|---|
| ChatGPT | 7,624 | 5,311 | 7,086 |
| Claude | 8,016 | 5,663 | 8,354 |
| Our pipeline (final model) | 9,864 | 5,140 | 6,925 |
| Median price | 21,604 | 15,055 | 16,977 |

Our sample over-represents Toronto and Cars.com (Cars.com is 10% of the sample and 1.6% of the test set). The last column weights each source to its share of the full test set: there our model is lowest. By source, we beat ChatGPT on Craigslist (6,159 vs 6,931) and Toronto (7,179 vs 7,957); Claude is best on Toronto (6,161). Our large Cars.com error (24,493, from 15 rows) accounts for most of the plain gap. Our model also has the lowest MAE.

## Why they differ

- The LLMs and our final model all use the `model` column. ChatGPT acted as a data scientist and trained its own model on the 3,000 sample rows; ours trains on all 189,569 cleaned rows. Claude relied on judgment. Neither LLM guessed from memory of the dataset.
- Our weakest area is Cars.com, which has the fewest training rows (3,183 in train_dc).

## Caveats

150 rows is small, so these RMSE values are noisy, and the Cars.com result rests on 15 rows. The source weights come from the full test set; they are our own choice, not part of the task.