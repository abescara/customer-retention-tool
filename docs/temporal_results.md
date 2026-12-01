# Verified historical evaluation

Run on 16 November 2026 with the [UCI Online Retail II workbook](https://archive.ics.uci.edu/dataset/502/online+retail+ii), downloaded directly from UCI. The local, unmodified `online_retail_II.xlsx` file had SHA-256 `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980`. Raw data remains outside Git.

Command: `python temporal_validation.py` from the repository root, after installing `requirements.txt` and placing the workbook in `data/raw/`.

| Test cutoff | Eligible customers | Nonreturn share | Recency ROC AUC | Model ROC AUC | Recency AP | Model AP | Recency top 20% | Model top 20% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2010-09-01 | 2,831 | 38.1% | 0.637 | 0.712 | 0.499 | 0.565 | 56.1% | 61.2% |
| 2010-12-01 | 3,479 | 62.1% | 0.662 | 0.749 | 0.751 | 0.798 | 80.6% | 83.6% |
| 2011-03-01 | 3,349 | 57.7% | 0.690 | 0.750 | 0.714 | 0.766 | 74.9% | 81.2% |
| 2011-06-01 | 2,659 | 49.9% | 0.659 | 0.747 | 0.639 | 0.698 | 69.5% | 75.6% |
| 2011-09-01 | 2,772 | 39.3% | 0.658 | 0.727 | 0.545 | 0.582 | 61.8% | 61.8% |

The model has higher ROC AUC and average precision at all five cutoffs. Its top-20% list has a higher observed nonreturn share at four cutoffs and ties recency in September. This variation matters to a team with fixed review capacity: a higher overall ranking score does not guarantee a better shortlist at every date.

## Do the probabilities hold across time?

The same full-workbook run also measured the average raw model probability and Brier score at each test cutoff. The reference Brier score uses a constant probability equal to the prior training snapshots' nonreturn share. Lower Brier is better.

| Test cutoff | Observed nonreturn share | Mean model probability | Model Brier | Training-rate reference Brier |
| --- | ---: | ---: | ---: | ---: |
| 2010-09-01 | 38.1% | 50.2% | 0.223 | 0.250 |
| 2010-12-01 | 62.1% | 41.7% | 0.233 | 0.268 |
| 2011-03-01 | 57.7% | 50.8% | 0.200 | 0.249 |
| 2011-06-01 | 49.9% | 54.2% | 0.204 | 0.251 |
| 2011-09-01 | 39.3% | 53.0% | 0.222 | 0.255 |

The model's Brier score beats this simple historical-rate reference at all five cutoffs, but its **average probability is not consistently aligned with the observed rate**. It overestimates in September 2010 and September 2011, underestimates in December 2010 and March 2011, and slightly overestimates in June 2011. The September [score-band audit](september_score_audit.md) gives a more detailed view. These checks support using the model as a ranking aid while avoiding claims that its raw scores are calibrated individual probabilities.

## Customers absent from eligible training snapshots

This subgroup check was run on 2 December 2026 with the same local UCI workbook and purchase rules.

At the September 2011 cutoff, 317 of 2,772 eligible customers did not appear in any earlier snapshot whose outcome was available for training. Their observed nonreturn share was 48.3%.

| Method | ROC AUC | Average precision | Highest-risk 20% nonreturn share |
| --- | ---: | ---: | ---: |
| Recency only | 0.632 | 0.628 | 70.3% |
| Trained model | 0.653 | 0.607 | 67.2% |

This is a **mixed result**: the model has a slightly higher ROC AUC, while recency has higher average precision and a better 20% shortlist. The subgroup is small and may include customers with older purchases outside the training snapshots. It should not be described as a test on first-time buyers.

## September feature ablation

Run on 2 December 2026 using the same earlier training snapshots and unchanged September test cohort. Each row retrains the logistic model after removing one input.

| Removed input | ROC AUC | Change from full model |
| --- | ---: | ---: |
| None (full model) | 0.727180 | 0 |
| Days since last order | 0.724780 | −0.002400 |
| Order count in 180 days | 0.727200 | +0.000020 |
| Spend in 180 days | 0.727161 | −0.000019 |
| Average order value | 0.727130 | −0.000050 |

Recency removal produces the largest decline, though even that decline is small. The near-zero changes for the other inputs mean this specific model's test ranking barely moves when each is removed individually. Correlated purchase measures can substitute for one another, so this is neither proof that those inputs are useless nor a causal feature-importance claim.

For every test cutoff, the model trains only on earlier snapshots whose complete 90-day outcome window has ended. The same customers can appear in multiple snapshots, so these rows are correlated and do not constitute five independent tests. The analysis concerns prediction of *nonreturn*, not whether contacting a customer changes that outcome. See the [evaluation guide](evaluation_guide.md) for metric definitions and limits.
