# Stage 3: Modeling (and final testing)

ChatGPT wrote and ran the modeling code over two chats (`ChatGPT/conversation_1.pdf`, `ChatGPT/conversation_2.pdf`). Claude, in Claude Code, reviewed ChatGPT's code and results (`Claude/conversation.pdf`). `LLM_interactions_and_human_judgment.pdf` sums up what we decided and why. The exported chats do not show the model versions.

The full experiment record is `in progress/notebooks/COMP_333_final_v8.ipynb`. The final notebook (`notebooks/comp333_pipeline.ipynb`, Stage 3) re-runs a condensed version of these experiments: first runs, tuning, engineered features, target choice, the model choice, a re-check of the close calls on the final model and the gap check. Stage 4 tests the final model.

## What we asked
* ChatGPT: plan and code the modeling and testing stages from the project requirements, the lecture slides and our pipeline notebook. It had to compare at least three models, use two CPU workers and keep the runtime short, because our first attempt took more than four hours.
* Claude: critique ChatGPT's code and analysis against the executed notebook, without writing code, so we could compare the two before changing anything.

## How we checked
* Every change was run as an experiment on a validation split of `train_dc` (80 % fitting, 10 % calibration, 10 % validation, split by vehicle). The test set was used once, on the final model.
* Changes went in one at a time, so each one's effect could be measured.
* We gave ChatGPT the executed notebook and had it read the numbers itself instead of relying on our summary.
* We sent Claude's second review back to ChatGPT to check. It found three mistakes: a negative mean residual read as underpricing (residual is actual minus predicted, so negative means overpricing), the RMSE rise after transformation blamed on clipping (the change was the log target and correction), and Cars.com data put forward as the cause of the generalization gap without a test.

## Where they agreed and differed
* Claude said the notebook needed a raw-data baseline and the change after each stage. Added (Stage 2 and Results of the final notebook).
* Claude flagged that HGB categorical columns were found by position. ChatGPT changed this to column names.
* Claude pointed out that the final model left out the 10 % calibration rows. We switched to out-of-fold calibration, so the final model trains on all of `train_dc`.
* Claude said 50 trees were too few for a random forest. Going from 50 to 100 trees at depth 25 made validation RMSE slightly worse and doubled the training time. Our own change, depth 18 → 25, lowered validation RMSE by 0.66 %. (In the final notebook's re-run, 100 trees is 0.3 % better. Either way the difference is negligible next to the 1,000 CAD gap to HGB.)
* Claude said the 500-iteration limit may have held back learning rate 0.05. We tested 0.05 with 800 iterations and 0.025 with 1,600. Neither beat learning rate 0.1.
* Claude warned that choosing many settings on the same validation set biases it. We accept this as a limitation.

## What we changed
* ChatGPT chose original-price HGB on validation RMSE alone. We noticed its training–validation gap rose from 4.00 % to 17.27 % for a 1.72 % RMSE gain, which neither LLM had raised. We ran regularized versions (L2 10 and 50, 31 leaves, leaf size 40, 200 and 300 iterations, all combined). Each one lowered the gap, but none reached the winner's validation RMSE, so the winner was kept.
* We proposed mileage per year (`km / age`). It helped the untuned HGB slightly, hurt Ridge and the random forest, and did not help the tuned HGB, so it was dropped. Vehicle age and log km did not help either.
* We had the 150 direct-prediction rows stratified by source (100 Craigslist, 35 Toronto, 15 Cars.com) instead of drawn at random.
* We had ChatGPT run targeted searches and reuse finished experiments rather than full grids.

## Measured effect
Validation RMSE in the experiment notebook, from the first default run of each model to its final version:

| Model | First run | Final version | Final settings |
|---|---|---|---|
| Ridge | 10,301.91 | 10,296.70 | alpha 0.01, log price + out-of-fold correction |
| Random forest | 8,501.30 | 8,088.11 | 50 trees, depth 25, original price |
| HGB | 7,638.75 | 7,071.38 | 400 iterations, 63 leaves, L2 1.0, original price |

* Selected model: HGB on the original price. **Test RMSE 7,130.03**, down 423.51 from feature selection (7,553.54) and 784.68 from cleaning (7,914.71). MAE 4,335.05, R² 0.836.
* The final notebook's validation RMSEs for the three final versions (HGB 7,048, random forest 8,075, Ridge 10,302) differ slightly from the table above because the experiment notebook's validation split could not be recreated in a fresh run. The ranking, the chosen model and every test-set figure are the same.
* Its condensed re-run of the tuning (Stage 3, on the log target, as in the experiment notebook) does not reproduce every close call: on the new split, leaf size 10 and learning rate 0.025 beat L2 1.0 by under 2 %, and vehicle age and km per year help slightly. Re-run on the final original-price HGB (section 3f), none of these beats the chosen settings: 127 leaves is level (+4 CAD), everything else is 60 to 175 CAD worse. So the chosen settings stand. Close calls within 1–2 % move with the validation split, which is why we did not re-tune after seeing them.
