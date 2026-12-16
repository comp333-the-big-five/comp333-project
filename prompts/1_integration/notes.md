# Stage 1: Data integration

ChatGPT (model: GPT 6.2): https://chatgpt.com/share/6b1b677b-4198-83ea-be2b-529edaf72eb2

Claude (model: Sonnet 5.5): https://claude.ai/share/1e50e9da-df6f-4e26-97a4-057dbafb4a52

## What we asked
* How to integrate the three datasets, given the real headers and 3 sample rows of each file, plus the lecture slides and the project requirements.
* Review of our two integration versions, `scripts/integrate_data.py` (Phase 1) and `harmonize()` in `scripts/dc_pipeline.py`.
* What we changed and the effect, asking them to check the fix.

## How we checked
* We compared both answers against the problems we already knew were in the data from Phase 1. Both caught most of them. ChatGPT missed the repeated model names ("RX 350 RX 350"), Claude missed the different transmission formats.
* Slide citations checked against the PDFs: Claude's all correct, ChatGPT's mostly correct ("slides 47–48 union vs merge" is only half right). Both noticed that the printed slide numbers in Data Prep 2 are the PDF page + 1.
* ChatGPT's sample unit conversions in its code review recomputed by hand were all correct.
* Not followed: ChatGPT says not to merge AWD into 4WD. We kept the merge because Toronto labels mix the two. Claude also suggested matching model names across sources. This was not done since it would change every later stage.

## What we changed
Both LLMs independently found two bugs.
1. Toronto Body Type was never mapped, so every Toronto row had type "unknown". Fixed, and Claude pointed out that Toronto labels must match Craigslist's, so we added a label map (minivan → mini-van, crew cab → pickup, ...). ChatGPT did not raise this.
2. Cars.com listing_year used the newest model year, while the exchange rate used 2023. Set to 2023.

## Measured effect
- test (47,614) and train_raw (375,218): same rows. train_dc: 189,575 → 189,569 (6 fewer Cars.com rows, removed by the 80,000 km/year rule because the cars are now younger).
- 2a Cleaning RMSE: 8,003.96 → 8,182.70 (+178.74, worse). Toronto MAE: 7,531 → 8,761.
- Likely reason: "unknown" type acted as a Toronto flag. Now Toronto SUVs share a label with cheaper US Craigslist SUVs.

## In the final pipeline
The figures above come from the stage notebook (gradient boosting with seed 0) and are only comparable with each other. The final pipeline (`notebooks/comp333_pipeline.ipynb`) uses the fixed data (189,569 cleaned rows) and seed 42 for every stage: data cleaning scores a test RMSE of 7,914.71 there.
