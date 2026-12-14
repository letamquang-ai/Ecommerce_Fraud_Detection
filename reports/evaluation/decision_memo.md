# Payment fraud decision memo

## Risk policy recommendations

For the demo and shadow pilot, use XGBoost trained with random undersampling at one fraud per 50 legitimate payments. Apply these bands only to TRANSFER and CASH_OUT. In shadow mode, record the proposed action without affecting payments.

| Risk score | Proposed action |
|---|---|
| Below the review threshold | Approve automatically |
| At or above the review threshold and below the block threshold | Send to manual review |
| At or above the block threshold | Block automatically |

The review and block thresholds are approximately 0.313369 and 0.697825, respectively. Use the full values in [policy.json](policy.json) for comparisons. These scores rank risk and substantially overstate actual fraud probabilities.

## Why this policy

Of [20 validation candidates](validation.csv), weighted LightGBM ranked fraud best by average precision (0.22280 versus 0.22119 without weighting). The undersampled XGBoost model had lower AP (0.20675) but the lowest estimated cost under the review and false-decline constraints. Its cost of 157.53 million source units was only 0.02% below oversampled XGBoost. This is a practical tie in a single-seed experiment. Undersampling trains on 146,880 rows compared with 1,551,260 for oversampling.

The [three-band policy](thresholds.csv) reduced validation cost by 25.0% compared with blocking at 0.5 on the same model. With assumed fraud loss varied by ±40%, retaining the original thresholds cost at most 0.94% more than reoptimizing in each [scenario](sensitivity.csv). The [cost and capacity assumptions](#threshold-selection-and-cost-assumptions) are illustrative. They require confirmation before enabling automated declines.

## Frozen test results

Among 831,123 later payments, the policy sent 6,118 to review (0.736%) and blocked 1,563, including 635 legitimate payments (0.077% of legitimate volume). Both rates were within the assumed limits. Of 4,647 frauds, 1,446 were flagged and 3,201 passed through. Alerts covered 31.12% of fraud cases and 74.68% of fraudulent value before review. Alert precision was 18.83% and F1 was 0.2346. Estimated savings versus approving everything were 2.60 billion PaySim units under the assumed review performance and costs.

At a fixed top 1% depth, the [test ranking](capacity.csv) captured 31.91% of frauds, about 31.9 times random targeting. This diagnostic uses a different cutoff from the operational policy.

## Risks and follow-up

- [Test AP](test.csv) was 0.27014 and fell to 0.24462 after excluding simulator cap and zero transactions. TRANSFER AP was 0.07167 versus 0.44506 for CASH_OUT. Track these separately.
- Fraud prevalence rose from 0.1651% to 0.5591%. LightGBM with SMOTENC had lower realized test cost than the validation winner. Keep the original choice for this evaluation and compare again on fresh time windows. The original modeling pipeline refitted on train plus validation, so its test AP is not a matched comparison.
- Monitor review workload and confirmed false declines against 1% and 0.5% respectively. Validate the assumed 90% analyst detection rate and unit costs with actual outcomes. If limits are exceeded, pause automated expansion and review the policy on new labeled data.

## Experiment design

We fit preprocessing on the original training partition and use a fixed seed to compare five variants within each model family. Logistic regression, LightGBM and XGBoost use the best unweighted hyperparameters. Random Forest uses the smaller default (100 trees, depth 10) across all variants for CPU cost. Differences from the initial modeling stage include fixed iteration counts without early stopping and training only on the first 55% even for final scoring. This keeps the deployed model identical to the model used to set thresholds.

- Natural uses all training records. Weighted uses balanced weights for logistic regression and forest, or positive weight 20 for boosting.
- Random undersampling, random oversampling and SMOTENC target roughly one fraud per 50 legitimate records. Validation and test retain their original prevalence.
- SMOTENC operates separately by transaction type. It interpolates standardized log amounts, account and device ages and payee history among complete fraud examples. The categorical profile groups channel, OS, browser and device sharing. A fraud donor matching that profile supplies the remaining context. The transformer recomputes interactions. This approximation can weaken correlations with donor fields. Generated rows never enter the history store.

## Threshold selection and cost assumptions

We rank candidates by minimum validation cost, breaking ties by average precision. For each distinct review cutoff, the [threshold search](../../eval_code/policy.py) uses a sliding minimum to find the cheapest feasible higher block cutoff. Score ties stay together. Validation limits are 1% sent to review and 0.5% of legitimate transactions blocked. These are assumptions, not guarantees for future batches.

| Action | Expected cost in source units |
|---|---|
| Approve | Half the amount for fraud, zero for legitimate payments |
| Review | 0.5% of the median legitimate training amount per review, plus 10% of the missed loss for reviewed fraud |
| Block | 10% of that median on legitimate payments, zero for fraud |

Assume reviews catch 90% of fraud and release all legitimate payments. Net savings use approval of all transactions as the reference. Sensitivity varies missed loss by ±40%. Neither the monetary assumptions nor queue capacity have been validated by an operator.

Alert precision, recall and F1 treat both review and block as positive. AP measures ranking. Scores after resampling should not be interpreted as calibrated probabilities.
