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
- RMSE tested: 7528.37 
- Therefore, it is lower than 2b section.
