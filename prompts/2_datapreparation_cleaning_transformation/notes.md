# Stage 2: Data preparation (cleaning and transformation)

Chats were temporary, so there are no share links. The full conversations are in the PDFs.

ChatGPT (model: GPT 6.2)
Claude (model: Sonnet 5.5)

## What we asked
We gave both LLMs the cleaning script (`scripts/dc_pipeline.py`) and the notebook with its results and asked what they would change. We also asked what effect each change should have on test RMSE and how to check it.

## How we checked
* We recomputed the numbers Claude quoted from our own tables (for example the average error of +867 after cleaning and −787 after transformation). They were right.
* ChatGPT said log price alone beats log price plus vehicle age by 55.73 RMSE. That matches our table.
* Both said missing cylinders are filled differently in training (make and model mode) and test ("unknown"). We confirmed it in `dc_pipeline.py`.
* We ran the suggested changes, then sent the notebook with its results back to ChatGPT to check Claude's code. It found no leakage from the test set and the formula was correct but it also spotted that our scores.csv export was missing the two new RMSE change columns.

## Where they agreed and differed
Both said to use a validation set, to correct the bias when converting log prices back to dollars and that scaling does nothing for tree models. Claude found that our cleaning removes training rows the test set still contains, which could explain why Toronto is overpriced. ChatGPT didn't connect those. ChatGPT gave a much longer list of ideas and took longer to reply. Claude gave seven in priority order.

## What we changed
* Switched the transformation to log price only. Vehicle age stays in the notebook as a comparison.
* Tried the bias correction suggested by both LLMs: one multiplier fitted on out-of-fold predictions of the training data, never on test.
* The Results table now shows the RMSE change against the baseline and against the previous step.

## Measured effect
* Log price alone: RMSE 8,182.70 to 7,977.10 (−205.60).
* Adding vehicle age to log price made it worse by 55.73.
* The bias correction (factor 1.0516) fixed the average error on the training data but raised test RMSE by 24.07 to 8,001.16. Both LLMs expected it to help; it didn't. The gap is small enough that it could be noise, and test is cleaned differently from training, which may explain it (not tested).
* Decision: kept the correction in the final pipeline. We chose it before seeing the results and it is still within noise of the uncorrected model so we did not change it after looking at test scores.

## Not done
Rebuilding the validation set, measuring each cleaning step on its own, and filling test cylinders from the training mode. These would change the cleaning pipeline and everything after it.

## In the final pipeline
The figures above come from the stage notebook (gradient boosting with seed 0) and are only comparable with each other. The final pipeline (`notebooks/comp333_pipeline.ipynb`) reruns every stage with seed 42 and a 3-fold correction. There, log price with the correction (factor 1.0529) raises test RMSE from 7,914.71 to 8,017.97 (+103.26) and lowers MAE from 5,025.26 to 4,919.58. The two runs differ only in the random seed and the number of folds, so the RMSE effect of the log target on its own is small and not stable. The modeling stage re-tested the target with tuned models and chose the original price, which needs no correction (`prompts/3_modeling_and_testing/notes.md`).
