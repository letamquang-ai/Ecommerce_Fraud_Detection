# Payment fraud decision memo

**Recommendation for the demo and shadow pilot** — Use the XGBoost pipeline trained with random undersampling at 1 fraud per 50 legitimate payments. For TRANSFER and CASH_OUT, approve scores below 0.313369, review scores up to 0.697825 and block from 0.697825. Use the exact inclusive cutoffs in [policy.json](policy.json). These scores rank risk and substantially overstate actual fraud probabilities.

## Why this policy

Of [20 validation candidates](validation.csv), weighted LightGBM ranked fraud best by average precision (0.22280 versus 0.22119 without weighting). The undersampled XGBoost model had lower AP (0.20675) but the lowest estimated cost under the review and false-decline constraints. Its cost of 157.53 million source units was only 0.02% below oversampled XGBoost. This is a practical tie in a single-seed experiment. Undersampling trains on 146,880 rows compared with 1,551,260 for oversampling.

The [three-band policy](thresholds.csv) reduced validation cost by 25.0% compared with blocking at 0.5 on the same model. With assumed fraud loss varied by ±40%, retaining the original thresholds cost at most 0.94% more than reoptimizing in each [scenario](sensitivity.csv). The assumptions in the [README](../../README.md) are illustrative. They require confirmation before enabling automated declines.

## Frozen test results

Among 831,123 later payments, the policy sent 6,118 to review (0.736%) and blocked 1,563, including 635 legitimate payments (0.077% of legitimate volume). Both rates were within the assumed limits. Of 4,647 frauds, 1,446 were flagged and 3,201 passed through. Alerts covered 31.12% of fraud cases and 74.68% of fraudulent value before review. Alert precision was 18.83% and F1 was 0.2346. Estimated savings versus approving everything were 2.60 billion PaySim units under the assumed review performance and costs.

At a fixed top 1% depth, the [test ranking](capacity.csv) captured 31.91% of frauds, about 31.9 times random targeting. This diagnostic uses a different cutoff from the operational policy.

## Risks and follow-up

- [Test AP](test.csv) was 0.27014 and fell to 0.24462 after excluding simulator cap and zero transactions. TRANSFER AP was 0.07167 versus 0.44506 for CASH_OUT. Track these separately.
- Fraud prevalence rose from 0.1651% to 0.5591%. LightGBM with SMOTENC had lower realized test cost than the validation winner. Keep the original choice for this evaluation and compare again on fresh time windows. The original modeling pipeline refitted on train plus validation, so its test AP is not a matched comparison.
- Monitor review workload and confirmed false declines against 1% and 0.5% respectively. Validate the assumed 90% analyst detection rate and unit costs with actual outcomes. If limits are exceeded, pause automated expansion and review the policy on new labeled data.
