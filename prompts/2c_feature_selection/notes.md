## What we asked
- We gave both LLMs the project requirements, the data preperation slides along with the previous notebook with the results, dc.summary.md anda  sample of train.dc. We asked which of the 11 current features to keep to dropp, whether to add model, and what effects each change would have on RMSE and how to check it. 
- We started with chat gpt first, so we got the code cells from chat and then gave them to claude to cross reference. 
- We asked chat for a simplified plan as its answers were too complicated. 

## How we checked
- Both LLMs checked the against the class PDFs. Both cited the right slides. 
- Both said HGB accepts at most 255 categories per column so model cannot be added as is. This is why model was left out of the earlier stages. 
- Feature sets were compared with 5 fold cross validaton on train_dc only. The 11 baseline reproduces the 2b out of fold RMSE and correction factor exaclty. 
- The test set was not used for any 2c decision. It was scored once on the chosen set. 
- Claude verified ChatGPTs code: according to it, it fits the notebook and there is no leakage. Claude worried that rest.parquet might not have a km_imputed column. It does, and the value is false for all 47 614 test cars. 

## Where they agreed and differed
- Both said: add model, grouped into its most frequent values, listing_year is redundant with source, km_imputed wont help because every test car has real mileage. All three were confirmed by the results. 
- ChatGPT suggested cyliners might become redundant once model is added, and that condition and transmission could be removed. Claude said to keep cylinders, the results agreed with claude

## What we changed 
- Simplified chatgpts plan to an 8 feature sets. 
- Did not use target encoding
- Kept all 11 current features, aagainst the LLMs suggestions to remove cylinders, because removing each made RMSE worse

## Measured effect
- Test RMSE with `model` added: 7,553.54, down 464.43 from 2b (8,017.97). MAE 4,919.58 → 4,541.22.
- These are the final pipeline's figures (`notebooks/comp333_pipeline.ipynb`, section 2c), which reruns every stage with the same seed (42) and a 3-fold bias correction. The stage's own run (`in progress/scripts/fs_pipeline.py`, seed 0, 5-fold correction) gave 7,528.37; the decision is the same either way.
- The final notebook repeats ChatGPT's suggested removals with `model` included (3-fold cross-validation on train_dc): dropping cylinders costs 895 CAD and condition 111, dropping transmission makes no real difference (−9 CAD). Keeping transmission, as decided in the stage run, changes nothing.
