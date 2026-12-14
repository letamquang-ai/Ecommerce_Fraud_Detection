# Guide to Reading and Using the Fraud Evaluation Results

The system assigns a risk score to each `TRANSFER` or `CASH_OUT` transaction. The higher the score, the more the transaction warrants checking. The team uses two thresholds to decide whether to approve it immediately, send it to a staff member or block it.

| What are you doing? | Open these first |
|---|---|
| Writing the report or making slides | [Executed notebook](../evaluation.ipynb) and [business conclusions](../reports/evaluation/decision_memo.md) |
| Checking the input data | [Data dictionary](data_dictionary.md) and [transaction counts per split](../reports/modeling/split_summary.json) |
| Comparing models | [20 configurations on validation](../reports/evaluation/validation.csv) and [PR and ROC charts](../reports/evaluation/comparison.png) |
| Building the API and review queue | [Selected policy](../reports/evaluation/policy.json) and the integration section below |

## Reading the results for slides

In the [test set results](../reports/evaluation/test.csv), select the row with `candidate = xgboost_under` and `scope = all`. This row covers 831,123 transactions of the two types above. The per-type rows and the rows excluding outlier values are subsets, so do not add them to the total.

| Question | Test result |
|---|---|
| How many transactions did the system flag? | 7,681, made up of 6,118 sent to review and 1,563 automatically blocked |
| How many alerts were correct (precision)? | 1,446 / 7,681 = 18.83% |
| How many fraud cases were flagged (recall)? | 1,446 / 4,647 = 31.12%. The other 3,201 were approved |
| How much of the fraud amount did the alerts cover? | 74.68% of total fraud value, before staff review |
| How many legitimate transactions were blocked? | 635 / 826,476 = 0.077% |

**Make this clear when presenting:** 74.68% measures the value of flagged transactions. The amount actually recovered also depends on how they are handled. PaySim does not specify the currency unit, so keep the source units when reporting costs.

## Why choose XGBoost when LightGBM has a higher AP?

1. **Train (first 55%):** The team tried four models with five training methods each. Weighting and resampling were applied to train only. For the selected XGBoost, the team kept 2,880 fraud transactions and randomly sampled 144,000 legitimate ones.
2. **Validation (next 15%):** AP measures ranking quality across thresholds. Weighted LightGBM had the highest AP (0.22280). XGBoost with undersampling had an AP of 0.20675 but the lowest estimated cost when review volume was capped at 1% and the false-block rate at 0.5% of legitimate transactions.
3. **Test (final 30%):** The model and thresholds were kept unchanged to evaluate them on future data. LightGBM with SMOTENC had a lower test cost. The team kept the validation choice and needs to check it again on a new period before real deployment.

The simulation assumes that missed fraud loses 50% of the transaction value and that staff detect 90% of the fraud sent to review. The review fee and the false-block fee equal 0.5% and 10%, respectively, of the median legitimate transaction amount in train. See the [threshold comparison](../reports/evaluation/thresholds.csv) and [sensitivity analysis](../reports/evaluation/sensitivity.csv). The cost reduction of about 25% is relative to blocking at a 0.5 threshold with the same model on **validation**.

## API integration

Take `models/evaluation/pipeline.joblib` and `models/evaluation/policy.json` together from the same run. Both files are kept outside Git. The [copy of the policy in the reports](../reports/evaluation/policy.json) helps you verify the thresholds. Do not pair these thresholds with a model retrained on train + validation.

Run from the root directory. Load the model once when the API starts. The function below takes one transaction following the [input schema](../model_code/config.py), plus history computed from before the transaction time.

```python
import json
from pathlib import Path
from model_code.inference import FraudModelScorer

folder = Path("models/evaluation")
policy = json.loads((folder / "policy.json").read_text(encoding="utf-8"))
scorer = FraudModelScorer.from_path(folder / "pipeline.joblib")

def score_payment(record, history):
    return scorer.score_transaction(
        record, precomputed_history=history, thresholds=policy["thresholds"]
    )
```

Use the `decision_band` returned by the API, because `fraud_probability` is rounded and should only be displayed as a risk score. Check `in_fraud_scope` before interpreting the score. For out-of-scope types, the API returns a score of 0 by data convention.

| Example score | `decision_band` | Interface action |
|---|---|---|
| 0.15 | `auto_approve` | Approve immediately |
| 0.45 | `manual_review` | Add to the queue |
| 0.80 | `auto_block` | Block the transaction |

A score equal to the review threshold goes to the queue. A score equal to the block threshold is blocked. Monitor the review rate and false-block rate separately for each transaction type, because test AP for TRANSFER (0.07167) is lower than for CASH_OUT (0.44506).

## Rerunning when needed

To read the report, just open the notebook with its saved outputs. To recreate the model, install the libraries and complete the [data generation and cleaning](../README.md#data-generation) step, then run from the root directory.

```bash
python -m eval_code.experiment
python -m unittest eval_code.test_evaluation
```

The first command retrains all 20 configurations and rewrites the local results. [experiment.py](../eval_code/experiment.py) handles resampling and training, [policy.py](../eval_code/policy.py) calculates costs and finds thresholds, and [report.py](../eval_code/report.py) exports the tables, charts and model. If the model or history data is missing, the integration test may be skipped.
