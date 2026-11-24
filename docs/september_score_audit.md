# September 2011 score audit

Reproduced on 24 November 2026 from the UCI Online Retail II workbook documented in [the temporal results](temporal_results.md). The September 1 cutoff contains 2,772 eligible customers. The model trains only on earlier cutoffs whose 90-day outcomes ended by September 1.

## Probability check

| Model score band | Customers | Average model score | Observed nonreturn share |
| --- | ---: | ---: | ---: |
| 0–20% | 259 | 10.7% | 5.0% |
| 20–40% | 479 | 30.6% | 16.1% |
| 40–60% | 721 | 50.9% | 35.9% |
| 60–80% | 1,281 | 70.5% | 56.3% |
| 80–100% | 32 | 82.7% | 59.4% |

The model overestimates absolute nonreturn risk in all five bands. The final band has only 32 customers, so its observed rate is especially uncertain. Use the score to order a review list, not as a calibrated probability for an individual customer. Calibrating probabilities would need a separate, earlier calibration period and a later untouched test; this project does not claim that step.

## Ranking uncertainty

A paired bootstrap with 400 seeded customer resamples of the September test cohort gave these 95% percentile intervals for **model minus recency**:

| Measure | Interval |
| --- | ---: |
| ROC AUC difference | +0.051 to +0.087 |
| Highest-risk 20% nonreturn-share difference | −0.049 to +0.034 |

The overall ranking advantage is clear within this resampling exercise. The interval for the 20% review list includes zero, consistent with the observed tie. These intervals describe sampling variation in this historical cohort, not model stability across future periods or the effect of contacting a customer. See [the evaluation guide](evaluation_guide.md) for the test design.
