# Direct LLM prediction

Chats were temporary, so there are no share links. The full conversations are in the PDFs.

ChatGPT (model: GPT 6.2)
Claude (model: Sonnet 5.5)

## What we asked

We gave each LLM two files from samples/: train_sample.csv (3,000 cleaned training cars with price_cad) and test_sample.csv (150 test cars with the price removed). We asked for a predicted price_cad for every row, a one-line description of its method, and a CSV with row_id and predicted_price_cad. The prompt was identical for both. The test rows were drawn from our held-out test set (100 Craigslist, 35 Toronto, 15 Cars.com, seed 333). The real prices were kept in test_answers.csv and never shared.

## How they answered

ChatGPT said it combined CatBoost and ridge regression models with three-fold cross-validation and rounded to the nearest dollar. That is its own description and we could not see what it ran. Claude had no code access in its chat and estimated each price by hand from comparable training cars, and it ignored an implausible odometer value (1,110,506 km on a 2012 Fit). Both returned exactly 150 rows.

## Results

Scored with scripts/score_direct.py on the same 150 rows (results/direct_prediction.csv). Our pipeline here is the 2b model (log price, bias-corrected).

| | RMSE | MAE |
|---|---|---|
| ChatGPT | 7,624 | 5,311 |
| Claude | 8,016 | 5,663 |
| Our pipeline (2b) | 9,940 | 5,854 |
| Median price | 21,604 | 15,055 |

Our sample over-represents Toronto and Cars.com (Cars.com is 10% of the sample and 1.6% of the test set). Weighted to the real test mix, the RMSE is about 7,087 for ChatGPT, 7,613 for our pipeline and 8,355 for Claude. By source, we are level with ChatGPT on Craigslist (7,041 vs 6,931) and Toronto (7,925 vs 7,957). Our large Cars.com error (22,607, from 15 rows) accounts for most of the plain gap.

## Why they differ

- The LLMs were given the cleaned training data and the model column. Our 2b model does not use model yet, which is likely part of why ChatGPT does better. We have not tested this.
- ChatGPT acted as a data scientist and trained its own model on 3,000 rows. Claude relied on judgment. Neither one guessed from memory of the dataset.
- Our weakest area is Cars.com, which has the fewest training rows (3,183 in train_dc).

## Caveats

150 rows is small, so these RMSE values are noisy, and the Cars.com result rests on 15 rows. The reweighted figures are our own arithmetic from the per-source table. Numbers will be updated when the final model replaces 2b.